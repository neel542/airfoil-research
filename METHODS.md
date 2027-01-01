# Methods

A reproducible methodology for **robust, multi-objective airfoil design at low
Reynolds number** using differentiable surrogate aerodynamics. Written to be
lifted into a technical report or paper methods section.

## 1. Problem setting

Small UAVs, distributed wind turbines, and similar low-Reynolds-number lifting
surfaces operate over a *wide, uncontrolled* range of conditions
(Re ∈ [50k, 500k], angle of attack α ∈ [0°, 8°]) and are frequently built with
non-trivial manufacturing error. Designing for a single operating point yields
sections that are fragile off-design. We instead optimize for robust,
multi-criteria performance across the whole envelope.

## 2. Geometry parameterization

Airfoils use the **Kulfan / Class-Shape-Transformation (CST)** parameterization
(AeroSandbox `KulfanAirfoil`): 8 upper-surface weights, 8 lower-surface weights,
a leading-edge modification weight, and a fixed trailing-edge thickness (0.25%
chord). This basis is smooth, low-dimensional (17 design variables),
manufacturable, and analytically differentiable - essential for gradient-based
optimization.

## 3. Aerodynamic model

Aerodynamic coefficients come from **NeuralFoil** (`large` model), a neural
surrogate trained to emulate XFoil. It returns CL, CD, CM, a self-reported
`analysis_confidence`, and boundary-layer state (momentum thickness θ and shape
factor H along each surface). Its key property is **differentiability**: exact
∂(CL, CD)/∂(shape) gradients make optimization over a 25-point operating grid
tractable in seconds. The same fidelity is used for optimization and evaluation
so results are self-consistent.

## 4. Optimization

All problems are solved with **AeroSandbox `Opti`** (an IPOPT interior-point NLP
with automatic differentiation). Geometry constraints: local thickness > 0.4%
chord at 20 stations (no self-intersection) and a max-thickness band.

**Robust efficiency (max-min).** The worst-case L/D over the envelope is made
smooth with an *epigraph* reformulation: introduce a scalar g, constrain
g ≤ L/D(Re_i, α_j) for every grid point, and maximize g. The Re grid is
log-spaced (it spans a decade).

**Non-convexity.** The problem is non-convex, so each design is solved from
multiple NACA seeds (multi-start) and the best objective is kept. Families of
designs are traced by *continuation* - warm-starting each case from the
previous solution.

**Confidence-aware objective.** For the uncertainty-aware sweep the objective
is g / S_LD + w_conf · mean(analysis_confidence) over the optimization grid,
with the same grid, seeds and continuation as the base problem (thickness band
8-16% rather than 9-13%), so w_conf = 0 reproduces the robust design to within
that difference (worst-case L/D 38.5 vs 38.2).

## 5. Multi-objective formulation

Four physically grounded, differentiable objectives, combined as a weighted sum
of metrics normalized by reference scales (so weights are unit-free):

| Objective | Metric | Rationale |
|-----------|--------|-----------|
| Efficiency | worst-case L/D (g) | range / endurance across the envelope |
| Safety | CL at α = 12°, Re = 50k | lift retained near stall ⇒ later, gentler stall |
| Structure | max thickness | spar depth; bending stiffness ∝ t³ |
| Noise | TE displacement thickness δ\* = θ·H | Brooks-Pope-Marcolini TE self-noise ∝ δ\*_TE |

Sweeping the weights traces a design "dial" from pure efficiency to
community-friendly (quiet, gentle-stall, structurally deep).

## 6. Manufacturing-tolerance robustness

Build error is modeled as independently truncated Gaussian perturbations of the
Kulfan weights (hard bound ±2.5σ; realized mean 0.565% chord RMS surface
error). A draw belongs to the declared validation population only when both
compared designs retain at least 0.4% chord local thickness on a 60-point
chordwise grid. Rejection is recorded before aerodynamic evaluation: 40 paired
valid draws required 145 attempts, and no accepted draw is dropped. Using **sample-based robust
optimization**, a fixed ensemble of error realizations is drawn once; the
epigraph worst-case is taken over both the operating grid and the ensemble, so
the inner problem stays deterministic and differentiable. Designs are then
validated **out-of-sample** against a fresh, larger ensemble of perturbations the
optimizer never saw.

## 7. Validation

**Parent-solver consistency check.** Finalists are re-analyzed in **XFoil 6.99**
(a headless binary built from source; see `THIRD_PARTY_XFOIL.md`). NeuralFoil
emulates XFoil, so this is not independent physical ground truth. It agrees
with XFoil to ~3-8% of L/D across most of the envelope. A *trust map* over
(Re, α) localizes where the surrogate is reliable and where XFoil itself fails to
converge (separated flow), flagging where finalists need higher-fidelity CFD or
wind-tunnel testing. NeuralFoil's `analysis_confidence` is reported throughout
and tracks these weak spots.

**Experimental benchmark against wind-tunnel data.** XFoil is not ground truth;
it is itself a model. We therefore benchmark NeuralFoil against *measured*
low-Re polars from the UIUC Low-Speed Airfoil Tests archive (Selig et al. 1995,
1996; Lyon et al. 1998; Selig & McGranahan 2004), using the archive's official
plain-text tables rather than the report PDFs. Every airfoil in Vols 1-4
with drag data and design geometry in the AeroSandbox database is included in its plain
configuration: 57 airfoils, 5,441 drag-run and 21,462 lift-run points,
Re = 30k-500k, with clean and boundary-layer-tripped runs kept separate and
files that mix several trip heights excluded (`benchmark/uiuc_lsat_parse.py`). This
addresses a real gap: the NeuralFoil paper (Sharpe & Hansman 2025) validates
against experiment only at Re = 1.8×10⁶. Each airfoil is refit in the
17-parameter Kulfan basis; the two whose fit error exceeds the 0.5%-chord
manufacturing sigma (A18, BE50) are excluded from the statistics. Clean runs
are compared with free-transition NeuralFoil (n_crit = 9); tripped runs with
transition forced at the header trip locations (`xtr_upper`, `xtr_lower`) and,
for contrast, free. The E387 is also run in headless XFoil at the same
conditions.

*Result (55 airfoils, 4,428 clean drag-run points, NeuralFoil `large`):* mean
absolute lift error 0.072 (0.066 below 5% camber, 0.113 above); drag error 12%
mean, 8% median, degrading to 22% / 15% at Re = 60k where drag is
over-predicted by ~13%; L/D typically 15% off and over-predicted by 15% on
average. With transition forced at the trip, the drag under-prediction on 643
points tripped on both surfaces near the leading edge (13 airfoils) falls from
23% to 6% (19% to 2% on the precisely documented 2004 runs). On 242 points with
a single upper-surface trip at 25-68% chord, forcing transition moves the drag
bias from +6% to −6% and does not lower the error. `analysis_confidence` is a calibrated indicator of **drag** error (32%
below 0.5, 9% above 0.95; r = −0.43, same sign in every Re band; airfoil-level
rank correlation −0.65) and carries no information about lift error (r = 0.00).
For the E387 alone, lift is within ~5% from Re = 200k up (11% at 100k) and
drag within ~12% (22% at 100k, the laminar-bubble regime that XFoil also
misses). On the 298 clean lift sweeps that pass through stall, CLmax is
over-predicted by 0.06 (~5%) and the stall angle placed within ~1.5°;
post-stall CL error nearly doubles while confidence falls from 0.89 to 0.52
(`benchmark/uiuc_stall_validation.py`). Scripts: `benchmark/uiuc_neuralfoil_validation.py`,
`benchmark/e387_neuralfoil_validation.py`; data `data/uiuc_*.csv`; `figures/12-17, 21-25`.

**Replication in a second tunnel.** The same benchmark is run on the Princeton
*Airfoils at Low Speeds* data set (Selig, Donovan & Fraser 1989; SoarTech 8):
54 airfoils / 68 models, 4,702 clean and 1,744 tripped drag-polar points at
Re = 60k-300k, parsed from the archive's `Stec8.zip` (`benchmark/soartech8_parse.py`;
the flat plate's 35 clean points have no coordinates, flap and mixed-setup blocks
are dropped; the 135 lift files run from Re = 19k to 302k).
That set also publishes profiler-measured coordinates of the actual models, so
NeuralFoil is run on both the design and the as-built shape (Kulfan refit of
each; all 68 fit to < 0.07% chord). The tunnel's printed turbulence (*Airfoils at
Low Speeds*, p. 6) rises as it slows and does not give one n_crit, so n_crit is swept over 5-11 (9 is best: 11.1% vs 11.3 / 13.0 /
20.8%). *Results:* drag error 11% mean / 8% median, L/D 15% typical and +15%
biased, lift 0.086 with the same +0.04-0.05 bias, i.e. the UIUC numbers
replicate. On the 15 airfoils common to both archives, each Princeton polar is
paired with one deterministic nearest-Re UIUC polar (87 pairs, 1,241 unique
matched points). The archives differ by 10.9% in drag (95% airfoil-cluster
interval 9.1-12.9%; UIUC 4.8% higher) and 0.044 in CL, while NeuralFoil differs
from them by 10.5% / 9.7% and 0.069 / 0.080. This is cross-archive disagreement,
not pure tunnel repeatability: model construction, geometry records, dates and
data reduction differ. As-built deviations are 0.22% chord RMS typically (max
0.68%); using the measured shape lowers drag error 12.8% → 11.1% and lift error
0.091 → 0.081, and the shape change alone moves NeuralFoil's drag by 5%. The
point-level confidence result replicates at the extremes (30% → 10%) but the
airfoil-level rank correlation does not (−0.08 over the 68 models, n.s.).
CLmax is over-predicted by 0.11 on 115 lift sweeps at Re 55k and up. Script `benchmark/soartech8_neuralfoil_validation.py`; data
`data/soartech8_*.csv`, `data/cross_tunnel_*.csv`; `figures/26-28`.

**Decomposition against XFoil.** NeuralFoil emulates XFoil, so its error
against a tunnel is XFoil's error plus the network's emulation error. Headless
XFoil 6.99 is run at all 9,130 clean conditions of both tunnels on the same
Kulfan geometry NeuralFoil saw (viscous, n_crit = 9, free transition, polars
swept outward from 0° in 0.5° steps with the measured angles inserted so each
point warm-starts from its neighbour; `benchmark/xfoil_decomposition.py`, 8 processes,
about 25 min). XFoil converges at 8,814 points (96.5%); failures cluster at
low confidence (56% convergence below 0.5 vs 99% above 0.95). NeuralFoil needs
no solver run, so its error against the tunnels is reported on all 9,130
points, 11.7%, matching the clustered statistics. *Results on the 8,814
converged points, the only basis on which the three can be compared:* mean
|ΔCD/CD| NeuralFoil-vs-tunnel 11.2%, XFoil-vs-tunnel
12.1%, NeuralFoil-vs-XFoil 2.8% (median 1.7%); the signed NeuralFoil and XFoil
errors correlate at r = 0.95; the explicitly computed centered simple-regression
R² is 0.895. The network's contribution is < 4% in every Re band of both
tunnels; NeuralFoil is closer to the tunnel than XFoil on 55% of points and
has the lower mean error in every band. Lift: 0.079 / 0.082 / 0.011. The
confidence score correlates with |XFoil − tunnel| (r = −0.40 on attached-flow
points) and with |NeuralFoil − XFoil| (−0.33); the two cannot be told apart,
and by rank it follows the second more closely (−0.41 against −0.21,
`benchmark/session_review_checks.py`). It flags where XFoil's solution is
ill-conditioned, which is also
where XFoil's physics is wrong. Data `data/xfoil_decomposition*.csv`;
`figures/29`.

**Clustered statistics.** Points within a polar are an α sweep on one model
at one Re and are not independent; the independent unit is the airfoil (55
UIUC, 54 Princeton, 94 distinct; 667 clean polars). Every headline statistic
is given a 95% interval from a cluster bootstrap that resamples airfoils with
all their points (B = 2,000, seed 0), alongside the naive point bootstrap
(`benchmark/clustered_statistics.py`). Clustered intervals are 1.3-5× wider; all headline
results survive (e.g. mean drag error 12.3% [11.3, 13.4] UIUC, 11.1% [10.3,
12.0] Princeton; L/D bias +15% [12, 18] in both; r(conf, |ΔCD/CD|) −0.43
[−0.50, −0.35] and −0.26 [−0.33, −0.20]; r(conf, |ΔCL|) includes zero in
both), except the airfoil-level rank correlation (−0.65 [−0.80, −0.46] UIUC;
−0.10 [−0.34, 0.14] Princeton). Decomposing the confidence-drag correlation
into between-airfoil, within-airfoil and within-polar parts shows why: in
the UIUC set 26% of the confidence variance is between airfoils and the
between-airfoil r is −0.69; in the Princeton set only 7% is, the
between-airfoil r is −0.07, and the correlation lives within polars (−0.31).
Data `data/clustered_statistics.csv`,
`data/confidence_correlation_decomposition.csv`; `figures/30`.

**Fitted error model.** Expected |ΔCD/CD| is modelled as a Gamma GLM with log
link (IRLS in numpy; `benchmark/fit_error_model.py`) on log10(1.001 − confidence),
log10(Re/1e5), α, α², max camber and max thickness (% chord), over the 8,211
attached-flow clean points of both tunnels. Coefficients (log scale): +0.625,
−0.842, −0.043, +0.0092, +0.0345, ≈0; dispersion 0.72. Evaluation is
out-of-sample only: 10-fold CV with whole airfoils held out (MAE 0.074 vs
0.087 constant vs 0.079 six-bin table; Spearman 0.39; 80th/95th percentile
Gamma bands cover 80%/95% of held-out points) and cross-tunnel transfer
(UIUC→Princeton 0.071 vs 0.083 constant; Princeton→UIUC 0.078 vs 0.088; training
drops the 15 airfoils the test tunnel also measured).
Held-out calibration by decile runs from predicted 5.7% / actual 6.9% to
predicted 29.2% / actual 28.7%. Coefficients and worked examples in
`data/error_model_fit.json`; `data/error_model.json` points to it;
`figures/31`.

**Same-model repeatability.** Two Princeton models were mounted and run a
second time in the same tunnel by the same builder (E387A, SD7003;
`benchmark/repeatability.py`). Runs are matched at the same nominal Re (within 6%), the
second run interpolated onto the first run's angles over the overlapping
range. Over 95 matched points the repeats disagree by **3.7%** in drag and
0.009 in lift, against 10.9% between the two archives and 11.7% for NeuralFoil.
The floor is Re-dependent: 1.5–2.0% at Re = 300k, 4.7–8.3% at Re = 100k. That
3.7% mixes genuine run-to-run flow unsteadiness with measurement scatter, and
neither archive is time-resolved, so they cannot be separated here. It is not
instrument noise: Jewel Barlow (Glenn L. Martin Wind Tunnel) puts
within-facility repeatability on a rigid model at a fraction of 1 percent, so
3.7% is the reproducibility of a remount at low Re rather than the precision
of the balance. In absolute terms the repeats differ by 8.3 drag counts on
average, on a CD of 0.013 to 0.027, with a pooled bias of -0.1%, so the
disagreement is scatter and not an offset between the runs. Data
`data/repeatability_same_model.csv`.

**Propagation into a rotor and an aircraft.** `rotor/rotor_uncertainty.py` carries the
measured drag error through a blade-element momentum rotor in hover and then
through a weight-closure loop. Section lift and drag come from NeuralFoil on a
fixed (α, Re) table (141 × 45, linear interpolation), so the nominal and
perturbed runs differ only by the perturbation. Each annulus solves
blade-element thrust against momentum thrust 4πρv<sub>i</sub>²Fr dr with
Prandtl tip and root loss, by Brent root-find on the inflow angle φ; collective is
then trimmed to a target thrust. Induced and profile power are separated by
splitting the in-plane force into its C<sub>L</sub> sin φ and C<sub>D</sub> cos φ
parts. Design point: 4 rotors, R = 0.50 m, 2 blades, chord 99→71 mm, linear
washout 15°/(r/R) about 0.75R, 1,910 rpm (V<sub>tip</sub> = 100 m/s, M = 0.29),
E387 section, 38.51 N per rotor, 15.71 kg all-up; every one of 24 stations
inside Re = 60k–500k (117.5k root, 405.7k at 0.75R, 475.5k tip); induced share
63.1%, FM 0.574. A 48-configuration sizing sweep
(`data/rotor_sizing_sweep.csv`) shows why: Re at a station scales with chord
while blade loading scales inversely, so Reynolds position and figure of merit
trade against each other. Errors are drawn from the fitted Gamma model at each
station's own confidence, Re and α, 1,000 draws in each of four cases
(correlated or independent along the blade × signed from the measured Re-wise
bias or symmetric), re-trimming to constant thrust every draw. The weight loop
iterates payload + structure fraction + battery to a fixed point (2.5 kg
payload, 0.40 structure fraction, 45 min hover, 180 Wh/kg pack, 85% usable,
85% drivetrain). Across the 28 in-envelope sweep configurations the propagated power error is
0.93 x (profile share) x (section drag error), SD 0.009, while the propagated
error itself ranges 1.5-5.8% for a fixed 11.7% section error.

**Solver validation.** `rotor/validate_bemt.py` runs the same blade-element solver
against static thrust and power measured on 14 propellers from Volume 2 of the
UIUC Propeller Database (`data/uiuc_propdb/`), chosen because Deters designed
and 3D-printed them so their airfoil section is known exactly: SDA1075 over
the whole blade, coordinates from Table 4 of Deters, Ananda and Selig (2014),
Kulfan fit RMS 0.13% chord. DA4002 (c/R 0.18, four pitches) and DA4022
(c/R 0.23, two, three and four blades), each at 5 and 9 in diameter, 242
measured points (261 rows in the CSV: the DA4002 9x6.75 is run twice, on its
built and drawn geometry). Each propeller is built from its PropellerScanner-measured
chord and pitch distribution from r/R = 0.30 outward (the printed hub sits
inboard), on 24 elements, with the section looked up in NeuralFoil on a
197 × 45 (α, Re) table spanning −10° to 32° and Re 6k–300k, run at collective
zero at every measured RPM, and reduced to propeller-convention
C<sub>T</sub> = T/(ρn²D⁴) and C<sub>P</sub> = P/(ρn³D⁵). Nothing is tuned.
Errors are reported inside a window Re<sub>0.75</sub> ≥ 40k, below which
NeuralFoil's SDA1075 polar stalls early (C<sub>L,max</sub> 0.80 at Re 40k
against 1.26 at 60k) in a regime the benchmark does not cover. Inside the
window, over 87 points on the seven 9 in propellers: thrust bias +0.5%, mean
absolute error 8.7%; power bias +3.8%, mean absolute error 12.7%; the two
families miss in opposite directions (DA4002 +1 to −20% thrust, DA4022 +5 to
+12%), the drawn and built DA4002 9x6.75 geometries differ by 4% in thrust, and the
solver over-predicts the thrust gain from an added blade by 3-4% (measured
×1.35 and ×1.21 for 2→3→4 blades at 4,900 rpm, predicted ×1.41 and ×1.25). No
propeller reaches the design rotor's Re 118k–475k, and these propellers are
54–89% induced at the top of their sweeps (six of seven above 77%) against
the rotor's 63%. The run
also exposed a defect in the solver's inflow root-finder, which bracketed
v<sub>i</sub> below 0.25Ωr and fell back silently to zero inflow above it. The
solver now solves each annulus for the inflow angle φ, with v<sub>i</sub> = Ωr tan φ,
bracketed between φ → 0 and the angle that puts the section 10° below zero
incidence (widened in 5° steps if needed, a RuntimeError if no balance exists),
so there is no velocity cap and no fallback. Where a stall dip in the section
polar gives more than one balance, it scans the bracket on 181 points and takes
the lowest-inflow root, the first-bracket convention of CCBlade (Ning, 2014);
that happens on 45 elements across 27 of the 261 points, all on 9 in
propellers of 6.75 in pitch and steeper, and is reported per point as
`n_multiroot`. The design rotor is unchanged to 10⁻⁸ W, and a regression test
drives a 38° root through the solver. `rotor/validate_bemt.py --xfoil` repeats the whole test with the section table
filled by XFoil (n_crit 9, free transition) on the same Kulfan geometry, 69
angles from −10° to 24° × 36 Reynolds rows from 15k to 300k, rows with under
40% convergence dropped. Inside the window the 9 in results shift by 0.1–0.9
points (thrust bias +0.5→+0.4%, power bias +3.8→+4.7%, mean absolute 8.7→9.0
and 12.7→13.7%), and point by point the two section models differ on thrust
by a median 1.2%, so the residual is not the network's emulation of XFoil.
The XFoil table is bumpier near stall than NeuralFoil's, so the solver chooses
between inflow balances more often with it: 232 elements on 108 of the 261
points, 62 of those elements inside the window. Before the inflow-angle solver,
14 elements on two 5 in propellers below Re 13,600 fell back to zero inflow
with this table; none do now. Outputs:
`data/bemt_validation.csv`, `data/bemt_validation_summary.csv`,
`data/bemt_validation_blades.csv`, `figures/36_bemt_validation.png`, and the
same three CSVs with an `_xfoil` suffix.

`rotor/profile_power_check.py` asks whether the static data can check profile power,
along the two routes Govindarajan suggested, on the 87 in-window 9 in points.
Coefficients are converted to rotor convention (C<sub>T</sub> × 4/π³,
C<sub>P</sub> × 4/π⁴), and profile power for a uniform C<sub>d0</sub> with the
inflow neglected is taken as C<sub>d0</sub> · N<sub>b</sub>/(2π) ∫ (c/R) x³ dx
over the measured chord from r/R = 0.30, which reduces to σC<sub>d0</sub>/8 for
a constant chord from hub to tip; σ counted over the blade alone understates it
by 23–25%. Route one reads C<sub>d0</sub> off each point as if all power were
profile, then again with the ideal induced power C<sub>T</sub><sup>1.5</sup>/√2
removed, which is a model-free upper bound because induced power cannot fall
below it. Route two takes the SDA1075 zero-lift drag at each point's
Re<sub>0.75</sub>, from NeuralFoil and from XFoil (n_crit 9, same Kulfan
geometry), and reports the induced-power factor κ that the remaining measured
power implies. The same script splits the validation error into per-propeller
offsets and within-sweep scatter, and measures how far each measured point sits
from a quadratic in log RPM through its own sweep, as an upper bound on balance
noise and unsteadiness together. Outputs: `data/bemt_error_split.csv`,
`data/rpm_sweep_change.csv`, `data/profile_power_points.csv`,
`data/profile_power_summary.csv`.

**Forward flight.** The same rotor in level flight, trimmed at each speed
against an airframe flat-plate area of 0.05 m2, blade elements integrated over
36 azimuth stations as well as span, uniform inflow from Glauert
(lambda = mu_z + lambda_i, lambda_i = C_T/(2*sqrt(mu^2+lambda^2)), fixed
point), Prandtl effective radius B = 1 - sqrt(2*C_T)/N_b, and the reverse-flow
disk (U_T < 0) given zero lift and C_D = 0.10. The forward tilt
tau = atan(D/W) turns V sin(tau) into inflow, so the blade-element torque
already carries the propulsive power and it is not added again. Profile share
rises 40.7% (hover) to 67.8% (14 m/s); a fixed 11.7% section error costs 4.47%
of shaft power in hover and 7.64% at 14 m/s, a factor of 1.71. Shaft power
minimum 216 W at 12 m/s. Stopped at mu = 0.2: no cyclic, no flapping, and the
derived induced term turns negative beyond it. At V = 0 this solver gives
291 W and a 40.7% profile share against the hover solver's 300 W and 36.9%, so
forward-flight results are quoted only as ratios within it. Data
`data/rotor_forward_flight.csv`; `figures/35`.

Results in section 3.5 of PAPER.md; data
`data/rotor_design.csv`, `data/rotor_propagation.csv`,
`data/rotor_propagation_summary.csv`, `data/rotor_weight_closure.csv`,
`data/rotor_forward_flight.csv`;
`figures/33-34`.

## 8. Reproducibility

Pinned dependencies in `requirements.txt`; fixed RNG seeds for all perturbation
ensembles and bootstraps; every study writes its data to CSV before plotting;
`tests/test_claims.py` checks the headline numbers in PAPER.md and README.md
against the data files. The config-driven
tool (`design/airfoil_designer.py` + `configs/*.yaml`) reproduces any mission design
from a single spec.

## 9. Correction test bench

`benchmark/testbench.py` fixes the points (the 9,130 matched points of
`data/xfoil_decomposition.csv`), the three splits (UIUC to Princeton, Princeton
to UIUC, 10-fold by airfoil with seed 0 and shared airfoils in one fold; every split is
airfoil-disjoint, so the cross-tunnel splits train only on airfoils the test tunnel
did not measure, a fix made on 16 Nov 2026, plan entry 6) and the
score (mean |CD_pred - CD_tunnel| / CD_tunnel, 95% interval from 2,000 resamples
of whole airfoils, improvement over NeuralFoil scored on the same resamples). A
candidate is a function of (train, test) and sees only the training part. The
baseline is asserted against `data/clustered_statistics.csv` on every run.

Corrections multiply NeuralFoil's drag by exp(f), with f a ridge regression
(penalty 1.0 on standardized inputs, fixed in advance) of log(CD_tunnel /
CD_NeuralFoil) on features known at prediction time: log10(Re / 1e5), the
NeuralFoil lift, its square and their product (A); plus camber and thickness
(B); plus confidence (C); A plus lift cubed, log Re squared and two cross
terms (E); and A plus NeuralFoil's own boundary-layer state (F, G). That state comes from
re-running NeuralFoil (large, n_crit 9, free transition) at the validation
geometries and checking that the drag reproduces the stored value to 1e-6:
transition location on each surface, the trailing-edge shape factor and
log momentum thickness, and |d x_tr / d alpha| from a +/- 0.5 degree stencil,
with the suction side chosen by the sign of NeuralFoil's own lift.

Each experiment is a dated entry in `plan/improve-neuralfoil.md`, committed with
its predictions and failure rule before the script that scores it was run. The
entry 5 error-bar models are the Gamma regressions of `benchmark/fit_error_model.py`
with the boundary-layer inputs added, scored by held-out Gamma deviance with the
same splits.

## Key limitations

- Absolute L/D values are surrogate estimates with an empirically measured error
  band (§7: 15% typical, 21% mean, over-predicted by 15% on average across 55
  airfoils); the *relative* (A-vs-B, robust-vs-nominal) conclusions are the
  more reliable outputs. Very high quoted L/D (e.g. airfoil A's ~233, at
  confidence ≈ 0) should be read as an optimistic surrogate ceiling, not a
  measured value.
- Aggressive high-lift sections sit near NeuralFoil's training-distribution edge
  and near XFoil's convergence limit - treat their absolute numbers with caution.
- 2-D sectional analysis only: no 3-D, rotational, or unsteady effects.
- XFoil is the parent low-order solver NeuralFoil emulates (steady panel method
  plus integral boundary layer), so agreement is a consistency check, not
  independent ground truth or flight test.
