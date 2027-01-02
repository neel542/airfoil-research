"""Step 1 of 3: let an optimizer cut NeuralFoil's drag on 28 airfoils drawn at random, and save each design.

Rules and prediction: plan/session-2027-01-01.md, entry 4. Kept as it was run on 1 January 2027; only the paths and the layout of the code are changed.
Run from this folder: opt.py, then xf.py, then an.py. Writes data/session_optimizer_designs.json.
"""

import os, json, time, warnings

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

np.seterr(all="ignore")
import aerosandbox as asb, neuralfoil as nf
from multiprocessing import Pool
from math import comb

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BETA = (1 + 0.5 * np.log(1 + np.exp(-4))) ** 0.5
X = np.linspace(0.01, 0.99, 99)
B = np.array([X**0.5 * (1 - X) * comb(7, i) * X**i * (1 - X) ** (7 - i) for i in range(8)])  # 8 x nx
# thickness = (wu-wl)@B ; the leading-edge term is the same on both sides and cancels
LEV = [0.02, 0.05, 0.10, 0.20, 0.30]


def ev(P, te, al, Re):
    "P: 17 x N"
    a = nf.get_aero_from_kulfan_parameters(
        dict(
            upper_weights=list(P[:8]),
            lower_weights=list(P[8:16]),
            leading_edge_weight=P[16],
            TE_thickness=np.full(P.shape[1], te),
        ),
        alpha=np.broadcast_to(np.asarray(al, float), (P.shape[1],)).copy(),
        Re=Re,
        n_crit=9.0,
        model_size="large",
    )
    return np.ravel(a["CL"]) / BETA, np.log(np.ravel(a["CD"])), np.ravel(a["analysis_confidence"])


def solve(p, te, al, Re, CL):
    for _ in range(12):
        cl, cd, cf = ev(np.stack([p, p], 1), te, [al, al + 0.05], Re)
        s = (cl[1] - cl[0]) / 0.05
        if abs(cl[0] - CL) < 1e-5:
            return al, cd[0], cf[0], s
        if s < 0.02:
            return None
        al += np.clip((CL - cl[0]) / s, -1.5, 1.5)
    return None


def kf(p, te):
    return asb.KulfanAirfoil(
        name="d",
        upper_weights=p[:8].copy(),
        lower_weights=p[8:16].copy(),
        leading_edge_weight=float(p[16]),
        TE_thickness=te,
    )


def cross(p, pn, al, z, li, out, f0, te, Re, CL, fix, ok):
    while li < 5 and 1 - np.exp(z[1] - f0) >= LEV[li]:
        a, b = 0.0, 1.0
        best = (pn, z)
        for _ in range(12):
            m = (a + b) / 2
            pm = fix(p + m * (pn - p))
            zm = solve(pm, te, al, Re, CL)
            if zm and ok(pm) and 1 - np.exp(zm[1] - f0) >= LEV[li]:
                b = m
                best = (pm, zm)
            else:
                a = m
        out.append(dict(level=LEV[li], p=best[0], al=best[1][0], lncd=best[1][1], conf=best[1][2]))
        li += 1
    return li


def slsqp(p, al, te, Re, CL, p0, th0, T0):
    from scipy.optimize import minimize

    h = 1e-3
    cache = {}

    def E(x):
        k = x.tobytes()
        if k not in cache:
            P = np.repeat(x[:17, None], 19, 1)
            P[np.arange(17), np.arange(17)] += h
            A = np.full(19, x[17] * 10)
            A[17] += 0.05
            cl, cd, _ = ev(P, te, A, Re)
            cache.clear()
            cache[k] = (
                cd[18],
                np.r_[(cd[:17] - cd[18]) / h, (cd[17] - cd[18]) / 0.005],
                cl[18] - CL,
                np.r_[(cl[:17] - cl[18]) / h, (cl[17] - cl[18]) / 0.005],
            )
        return cache[k]

    BB = np.hstack([B.T, -B.T, np.zeros((99, 2))])
    Bs = BB[::3]
    K = 1500

    def tm(x):
        t = BB @ x
        m = t.max()
        return m + np.log(np.exp(K * (t - m)).sum()) / K - np.log(3) / K - 0.951 * T0

    def tmj(x):
        t = BB @ x
        w = np.exp(K * (t - t.max()))
        w /= w.sum()
        return w @ BB

    it = []
    cons = [
        dict(type="eq", fun=lambda x: E(x)[2] * 10, jac=lambda x: E(x)[3] * 10),
        dict(type="ineq", fun=lambda x: 10 * tm(x), jac=lambda x: 10 * tmj(x)),
        dict(type="ineq", fun=lambda x: 10 * (Bs @ x - 0.25 * th0[::3]), jac=lambda x: 10 * Bs),
    ]
    bd = [(q - 0.3, q + 0.3) for q in p0] + [(-0.5, 1.2)]
    try:
        minimize(
            lambda x: E(x)[0],
            np.r_[p, al / 10],
            jac=lambda x: E(x)[1],
            method="SLSQP",
            bounds=bd,
            constraints=cons,
            callback=lambda x: it.append(x.copy()),
            options=dict(maxiter=300, ftol=1e-6),
        )
    except Exception:
        pass
    return [(x[:17], x[17] * 10) for x in it]


def run(job):
    name, Re, CL = job
    k = asb.Airfoil(name).to_kulfan_airfoil()
    te = float(k.TE_thickness)
    p0 = np.r_[k.upper_weights, k.lower_weights, float(k.leading_edge_weight)].astype(float)
    s = solve(p0, te, 3.0, Re, CL)
    if s is None:
        return name, Re, CL, [], 0, 0
    al0, f0, c0, _ = s
    th0 = (p0[:8] - p0[8:16]) @ B
    T0 = th0.max()

    def fix(p):
        for _ in range(6):
            th = (p[:8] - p[8:16]) @ B
            v = np.where(th < 0.25 * th0, 0.25 * th0 - th, 0)
            i = v.argmax() if v.max() > 0 else th.argmax()
            d = v.max() if v.max() > 0 else 0.9501 * T0 - th.max()
            if d <= 1e-9:
                break
            g = np.r_[B[:, i], -B[:, i], 0]
            p = p + g * d / (g @ g)
        return p

    def ok(p):
        th = (p[:8] - p[8:16]) @ B
        return th.max() >= 0.95 * T0 and (th >= 0.249 * th0).all()

    out = [dict(level=0, p=p0, al=al0, lncd=f0, conf=c0)]
    p, al, f = p0, al0, f0
    step = 0.01
    li = 0
    t = time.time()
    h = 1e-3
    for it in range(400):
        P = np.repeat(p[:, None], 19, 1)
        P[np.arange(17), np.arange(17)] += h
        A = np.full(19, al)
        A[17] += 0.05
        cl, cd, cf = ev(P, te, A, Re)
        gc = (cl[:17] - cl[18]) / h
        gd = (cd[:17] - cd[18]) / h
        sa = (cl[17] - cl[18]) / 0.05
        da = (cd[17] - cd[18]) / 0.05
        g = gd - da / sa * gc
        th = (p[:8] - p[8:16]) @ B
        act = []
        if th.max() <= 0.951 * T0:
            act.append(th.argmax())
        r = th / th0
        act += [i for i in range(0, 99, 7) if r[i] < 0.255]
        d = -g
        if act:
            N = np.array([np.r_[B[:, i], -B[:, i], 0] for i in act]).T
            for _ in range(20):
                for j in range(N.shape[1]):
                    q = N[:, j]
                    v = q @ d
                    if v < 0:
                        d = d - q * v / (q @ q)
        d = d / (np.linalg.norm(d) + 1e-12)
        good = False
        for _ in range(9):
            pn = fix(p + step * d)
            z = solve(pn, te, al, Re, CL) if ok(pn) else None
            if z and z[1] < f - 1e-6:
                good = True
                break
            step *= 0.4
        if not good:
            break
        li = cross(p, pn, al, z, li, out, f0, te, Re, CL, fix, ok)
        p, al, f = pn, z[0], z[1]
        step = min(step * 1.5, 0.03)
        if li == 5 or time.time() - t > 45:
            break
    best = (f, p, al, c0)
    q, aq = p, al
    for pn, an in slsqp(p, al, te, Re, CL, p0, th0, T0):
        pn = fix(pn)
        z = solve(pn, te, an, Re, CL) if ok(pn) else None
        if z is None:
            continue
        if li < 5:
            li = cross(q, pn, aq, z, li, out, f0, te, Re, CL, fix, ok)
        q, aq = pn, z[0]
        if z[1] < best[0]:
            best = (z[1], pn, z[0], z[2])
    f = best[0]
    out.append(dict(level=9, p=best[1], al=best[2], lncd=best[0], conf=best[3]))
    for o in out:
        a = kf(o["p"], te).get_aero_from_neuralfoil(alpha=o["al"], Re=Re, model_size="large", n_crit=9.0)
        o.update(
            CL_asb=float(a["CL"][0]),
            CD=float(a["CD"][0]),
            conf=float(a["analysis_confidence"][0]),
            te=te,
            tmax=float(((o["p"][:8] - o["p"][8:16]) @ B).max()),
            p=list(map(float, o["p"])),
        )
    return name, Re, CL, out, it, 1 - np.exp(f - f0)


def pick(n=28):
    d = pd.read_csv(R + "/data/xfoil_decomposition.csv", usecols=["airfoil"])
    rng = np.random.default_rng(20270101)
    J = []
    rej = []
    for nme in rng.permutation(sorted(d.airfoil.unique())):
        try:
            k = asb.Airfoil(nme).to_kulfan_airfoil()
        except Exception:
            rej.append(nme)
            continue
        p = np.r_[k.upper_weights, k.lower_weights, float(k.leading_edge_weight)].astype(float)
        c = None
        for CL in (0.6, 0.5, 0.7):
            z = [solve(p, float(k.TE_thickness), 3.0, Re, CL) for Re in (1e5, 3e5)]
            if all(q and -3 <= q[0] <= 8 for q in z):
                c = CL
                break
        if c is None:
            rej.append(nme)
            continue
        J += [(nme, 1e5, c), (nme, 3e5, c)]
        if len(J) == 2 * n:
            break
    print("rejected", rej)
    return J


if __name__ == "__main__":
    t = time.time()
    J = pick()
    print(len(J), time.time() - t, flush=True)
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(run, J):
            res.append(r)
            print(
                r[0],
                r[1],
                r[2],
                [o["level"] for o in r[3]],
                [round(o["conf"], 2) for o in r[3]],
                r[4],
                round(r[5], 3),
                round(time.time() - t),
                flush=True,
            )
            json.dump(res, open(R + "/data/session_optimizer_designs.json", "w"))
