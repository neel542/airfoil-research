from common import *
import aerosandbox as asb

X = (1 - np.cos(np.linspace(0, np.pi, 101))) / 2


def base(n):
    k = asb.Airfoil(n).normalize().to_kulfan_airfoil()
    u = k.upper_coordinates(X)[:, 1]
    l = k.lower_coordinates(X)[:, 1]
    if u[0] != u[0] or abs(k.upper_coordinates(X)[0, 0]) > abs(k.upper_coordinates(X)[-1, 0]):
        raise ValueError("order")
    return (u + l) / 2, (u - l) / 2


def coords(c, t):
    return np.c_[np.r_[X[::-1], X[1:]], np.r_[(c + t)[::-1], (c - t)[1:]]]


def nums(c, t):
    xy = coords(c, t)
    return dict(
        nose=m.nose_height(xy[:, 0], xy[:, 1]),
        thick=200 * t.max(),
        camber=100 * np.abs(c).max(),
        xt=X[t.argmax()],
        pos=bool((t[1:-1] > 0).all()),
        mono=bool((np.diff(t[: t.argmax() + 1]) >= -1e-6).all()),
    )


def renose(c, t, target):
    """only half-thickness ahead of 20% chord changes: add a*sqrt(x)*(1-x/0.2)^p, smooth where it ends; first p that passes"""
    T0 = 200 * t.max()
    best = None
    for p in (3, 4, 5, 6, 8):
        b = np.where(X < 0.2, np.sqrt(X) * np.clip(1 - X / 0.2, 0, None) ** p, 0.0)
        lo, hi = -1.0, 1.0
        for _ in range(50):
            a = (lo + hi) / 2
            if nums(c, t + a * b)["nose"] < target:
                lo = a
            else:
                hi = a
        n = nums(c, t + a * b)
        n["p"] = p
        ok = abs(n["nose"] - target) < 0.05 and abs(n["thick"] - T0) < 0.1 and n["pos"] and n["mono"]
        if ok:
            return t + a * b, n, True
        best = best or (t + a * b, n)
    return best[0], best[1], False


BASES = [
    "e387",
    "sd2030",
    "e374",
    "rg15",
    "clarky",
    "sd7037",
    "sd7032",
    "s2091",
    "naca2415",
    "sd7062",
    "fx63137",
    "s1223",
]


def build():
    out = {}
    for n in BASES:
        try:
            c, t = base(n)
        except Exception as e:
            print("no shape", n, repr(e)[:80])
            continue
        b = nums(c, t)
        out[n, "base", 0.0] = (c, t, b, True)
        for h in (1.2, 1.6, 2.0, 2.5, 3.0):
            out[n, "nose", h] = (c, *renose(c, t, h))
        for h in (8.0, 10.0, 12.0, 14.0, 16.0):
            out[n, "thick", h] = (c, *renose(c, t * h / b["thick"], b["nose"]))
    return out


if __name__ == "__main__":
    o = build()
    q = pd.DataFrame(
        [
            dict(
                base=k[0],
                series=k[1],
                target=k[2],
                ok=v[3],
                **v[2],
                aft_change=100 * np.abs(v[1] - o[k[0], "base", 0.0][1])[X >= 0.2].max(),
            )
            for k, v in o.items()
        ]
    )
    q.to_csv(D + "/shapes_check.csv", index=False)
    print(q.round(3).to_string())
