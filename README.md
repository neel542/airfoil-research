# How far can NeuralFoil be trusted below Re = 500,000?

[![tests](https://github.com/neel542/airfoil-research/actions/workflows/tests.yml/badge.svg)](https://github.com/neel542/airfoil-research/actions/workflows/tests.yml)

**NeuralFoil** is a neural network that copies the airfoil solver XFoil and
answers in a fraction of a second. People use it to design slow-flying wings.
Nobody had checked it against a real wind tunnel at those speeds.

So this repo checks it. 9,130 wind-tunnel measurements, 94 airfoils, two
separate tunnels (UIUC and Princeton), Re 60k-500k. XFoil itself gets run at
every one of those points too, which splits the error into XFoil's share and
the network's share. Fifteen airfoils appear in both tunnels, so the tunnels
can be checked against each other. Every number gets an error bar built by
resampling whole airfoils, and a fitted model turns any prediction into an
expected drag error. Then the measured error is carried through a hovering
rotor and a weight-closure loop, so the benchmark says what it costs a design
and not just what it is.

The other half is the design pipeline this was built for: robust,
multi-objective, build-tolerant airfoil optimization with **AeroSandbox**
(`Opti`/IPOPT).

**What came out.** NeuralFoil's drag is off by 11-12% on average and 8% in a
typical case, and its lift by 0.07-0.09. Both tunnels agree. At Re = 60k the
drag error grows to 17-22%. But almost none of that is the network's fault.
Over all points XFoil misses by 12%, and the network differs from XFoil by
only 2.8%. It even lands closer to the tunnel than XFoil does, on 55% of
points. A one-to-one nearest-polar comparison between the two archives differs
by 10.9% in drag, but that includes model-build and data-reduction differences
and is not a tunnel-reproducibility ceiling.
The confidence score warns about drag, and about XFoil's physics, but not
about lift. Carried into a rotor, the error arrives cut to about two fifths,
because 63% of hover power is induced and untouchable. Close the design loop
and the power error more than doubles again, but take-off weight still moves
only about two thirds of a percent per percent of section drag.

Full paper: `PAPER.md` or `PAPER.html`. Short version: `SUMMARY.md`. Methods:
`METHODS.md`.

## Start here: what is where

| Folder | What it answers | Status |
|---|---|---|
| `benchmark/` | How wrong is NeuralFoil against real wind tunnels, and why? | The core of the project |
| `rotor/` | What does that error cost a rotor and an aircraft? | Finished side study |
| `design/` | Can we design better low-speed airfoils with it? | Earlier work; the manufacturing result is withdrawn |
| `tools/` | Rebuild figures 1-32, and the HTML paper | Support |
| `plan/` | What was tried to fix the error, written down before each run | `plan/improve-neuralfoil.md`, five dated entries, and two session logs |
| `data/`, `figures/` | Every result the paper quotes | Checked by `tests/` |

The benchmark, in the order the scripts run:

1. **Read the tunnel files:** `benchmark/uiuc_lsat_parse.py` (UIUC),
   `benchmark/soartech8_parse.py` (Princeton), `benchmark/langley_ltpt_parse.py` (NASA Langley).
2. **Compare NeuralFoil with each tunnel:** `benchmark/uiuc_neuralfoil_validation.py`,
   `benchmark/soartech8_neuralfoil_validation.py`, `benchmark/ltpt_neuralfoil_validation.py`,
   `benchmark/e387_neuralfoil_validation.py`, `benchmark/uiuc_stall_validation.py`.
3. **Split the error into XFoil's share and the network's:** `benchmark/xfoil_decomposition.py`,
   plus `benchmark/xfoil_validate_envelope.py` (NeuralFoil against XFoil across the whole operating range).
4. **Honest error bars and the noise floor:** `benchmark/clustered_statistics.py`, `benchmark/repeatability.py`.
5. **Predict the error of any new prediction:** `benchmark/fit_error_model.py`.
6. **Ideas that were tested and did not explain the error:** `benchmark/laminar_run.py`.
7. **Try to fix the error, with the rules written first:** `benchmark/testbench.py` (the fixed
   bench), `benchmark/drag_correction.py`, `benchmark/residual_scatter.py`,
   `benchmark/nf_boundary_layer.py` then `benchmark/bl_state_experiment.py`,
   `benchmark/bl_error_bar_experiment.py`, and `benchmark/drag_correction_figure.py`. The
correction kept (A) takes 11.7 to 10.5 percent mean drag error with whole airfoils held out, but on airfoil-disjoint
   cross-tunnel splits it carries from UIUC to Princeton and not reliably back, so it fails its written
   rule. All of them are in the plan file with their failures.

Run any script from the repo root, for example `python benchmark/fit_error_model.py`.
`pytest tests/` checks the paper's headline numbers against the data files.

## New in January 2027

Three questions, each with the pass rules written down first. The first two were tested on airfoils I had not used for
them, the third on other runs of mostly the same airfoils. Claude, an AI assistant, wrote the rules and the scripts and
ran them at my request. The rules and every result, misses included, are in `plan/session-2027-01-01.md`.

- **How big must a promised drag saving be before you believe it?** When NeuralFoil promises under 5 percent less drag,
  the wind tunnel agrees about 60 percent of the time. At 10 to 20 percent it agrees about 90 percent of the time, and
  83 percent on 13 newer wings (`benchmark/session_who_wins.py`, `benchmark/session_drag_vol5.py`). Part of the doubt is
  in the measurements. On the 15 airfoils both tunnels tested, one tunnel named the other's lower-drag airfoil no more
  often than NeuralFoil did. That was checked afterwards (`benchmark/session_review_followup.py`).
- **Which airfoils stay stuck in stall?** In this data sharp noses almost never do, and blunt ones often do. The rule
  passed on two new sets of airfoils, but the second pass rests on only three stuck runs
  (`benchmark/session_stuck_in_stall.py`, `benchmark/session_stuck_vol5.py`). Published tests from other tunnels did not
  confirm it (`benchmark/session_other_tunnels.py`), and two of four steps in my explanation of the cause failed
  (`benchmark/session_stall_cause.py`).
- **Does a sudden loss of lift past the peak warn of it?** In the test, 17 of 23 sudden stalls stuck, against 3 of 109
  gentle ones. But most of the 17 are on one airfoil, S1223, and most of the stuck runs in that test had been counted
  before (`benchmark/session_sudden_drop.py`, `benchmark/session_stall_followup.py`).

The 13 newer wings come from UIUC Volume 5, which states no licence, so its files are not in this copy. The 83 percent,
the Volume 5 stall result and the sudden-loss test therefore cannot be rebuilt from this copy alone, though their results
are in `data/`. Seven scripts need the files: `session_stuck_vol5.py`, `session_drag_vol5.py`, `session_stall_explore.py`,
`session_xfoil_loops.py`, `session_stall_cause.py`, `session_sudden_drop.py` and `session_stall_followup.py`. To run them,
put the lift and drag files from https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/ in `data/uiuc_lsat_vol5/`. Then type the
shapes on pages 317 to 337 of the Volume 5 report into `data/uiuc_vol5_coords.csv`, with the columns `shape,kind,x,y` and
`design` or `measured` as the kind.

## What it produces

| Airfoil | Objective | Peak L/D | Worst-case L/D | Mean L/D | Max thickness |
|---------|-----------|---------:|---------------:|---------:|--------------:|
| **A** single-point | max L/D at Re=200k, AoA=4° | **232.9** † | 7.1 | 86.6 | 13% |
| **B** robust       | max **worst-case** L/D over the envelope | 105.1 | **38.2** | 64.2 | 9% |

† Every L/D here is a model estimate, not a measurement. Against the 9,130
wind-tunnel points below, NeuralFoil's L/D is typically **15% off** and **15%
too high on average**, so the real value is at or under what's shown. Airfoil
A's peak is worse than that. It sits where NeuralFoil reports **confidence
near 0**, outside the range where its drag was ever checked, so 232.9 is an
*optimistic ceiling, not a number*. See the
[wind-tunnel benchmark](#wind-tunnel-benchmark-55-airfoils), the XFoil split,
and figures `18_LD_vs_AoA_uncertainty.png` and
`19_tradeoff_uncertainty.png`.

Operating envelope for the robust design: **Re ∈ [50k, 500k]**, **AoA ∈ [0°, 8°]**.

**The short version:** B gives up about 55% of A's peak and gets back a
**5.4× higher worst case**. A is a spike that collapses at the corners of the
envelope. B is a flat plateau that works nearly everywhere.

## Design choices

1. **Shape: Kulfan/CST**, 8 numbers per surface plus one for the leading
   edge. It's smooth, it uses few numbers, it always gives something you
   could build, and it works with calculus. That last part is what feeds
   clean gradients to the optimizer.
2. **Aerodynamics: NeuralFoil (`large`).** A differentiable XFoil stand-in.
   Because the exact effect of each shape number on lift and drag comes free,
   optimizing over a 25-point envelope takes seconds. The same model does
   both the optimizing and the scoring, so the numbers stay consistent.
3. **Optimizer: AeroSandbox `Opti` into IPOPT.** Gradient-based, with exact
   derivatives.
4. **Worst case, made smooth.** Add one number `g`, force `g ≤ L/D` at every
   grid point, then push `g` up. Since `g` can't rise above the worst point,
   pushing it lifts the worst case with it. A jagged objective becomes a
   smooth one.
5. **The Re grid is log-spaced**, because it spans a full decade. The
   optimizer uses a coarse 5×5 grid. Scoring uses a finer 11×9 grid, to see
   whether the design holds at conditions it was never tuned on.
6. **Thickness stays between 9 and 13%** so both airfoils are buildable and
   comparable. A ran to the 13% ceiling and B to the 9% floor. Peak wants
   thick, robust wants thin.
7. **Many starts, then continuation.** The problem has more than one hilltop.
   Each design is solved from several NACA starting shapes. The tradeoff
   family warm-starts each λ from the previous answer, which keeps the front
   clean and stops the peak design getting stuck somewhere weak.
8. **The tradeoff family** blends the two goals: `λ·(L/D at design point) +
   (1−λ)·g`. λ=1 gives A, λ=0 gives B, and everything between traces the
   curve from peak to robust.

## Caveat

NeuralFoil reports low confidence for these aggressive slow-speed sections:
0.00 for A and about 0.16 for B. Both sit outside the range where it was
checked. The benchmark below shows confidence is a reliable warning about
**drag** error, 9% when it's above 0.95 and 32% when it's below 0.5, but it
says nothing about lift. So read the absolute L/D numbers, especially A's
233, as optimistic ceilings. The **A-against-B comparison** is the part to
trust.

## Wind-tunnel benchmark: 55 airfoils

(`benchmark/uiuc_lsat_parse.py`, `benchmark/uiuc_neuralfoil_validation.py`, `benchmark/uiuc_stall_validation.py`, `benchmark/e387_neuralfoil_validation.py`)

The whole pipeline rests on NeuralFoil. But NeuralFoil had only ever been
checked against an experiment once, at Re = 1.8×10⁶, in its own paper. So
this benchmark checks it against the UIUC Low-Speed Airfoil Tests archive
(Selig et al. 1995, 1996; Lyon et al. 1998; Selig & McGranahan 2004), which
publishes its tables as plain text.

Every airfoil in Volumes 1-4 with drag data and a shape in the AeroSandbox
database is included, in its plain form with no flaps or gurney flaps. That's **57
airfoils, 94 files, 5,441 drag points and 21,462 lift points, Re 30k-500k**.
Clean runs and trip-strip runs stay separate.

Two airfoils, A18 and BE50, are dropped from the statistics because the
17-number Kulfan shape can't reproduce them to within 0.5% of chord. The
other 55 fit to 0.01-0.2%, with the E387 at 0.15%. Even 0.15% matters. Run
XFoil on the true E387 and on its Kulfan fit and you get ~3% difference in
CL and 3-5% in CD (`benchmark/e387_fit_check.py`), which is about half the E387 lift error and a third of the
drag error. So the numbers below are pipeline errors, meaning shape fit plus
network, and an upper bound on the network by itself.

**Clean runs, NeuralFoil `large`, 55 airfoils, 4,428 points:**

| Re | n | mean ΔCL | drag error, mean / median | drag bias | confidence |
|---:|---:|---:|---:|---:|---:|
| 60k | 565 | 0.084 | 22% / 15% | +13% | 0.92 |
| 100k | 1,105 | 0.085 | 14% / 10% | +2% | 0.90 |
| 200k | 1,183 | 0.071 | 10% / 7% | 0% | 0.91 |
| 300-400k | 1,187 | 0.061 | 10% / 7% | −4% | 0.91 |
| 400-500k | 388 | 0.049 | 9% / 7% | −7% | 0.95 |
| **all** | **4,428** | **0.072** | **12% / 8%** | **0%** | **0.91** |

- **Drag** is good from Re = 100k up (median 7-10%) and degrades below it
  (over-predicted by ~13% at 60k). `xxlarge` is no better than `large`.
- **Lift** error is concentrated in high-camber shapes: 0.066 for the 45
  airfoils under 5% camber, 0.113 for the ten above (S1223, S1210, FX 63-137,
  NACA 6409, E423, GOE 417a, BW3, LRN1007, SG6043, USNPS4).
- **L/D** (CL > 0.2, 3,151 points): typically 15% off, 21% on average, and
  **over-predicted by 15%** (20% at Re ≈ 100k). This is the band drawn on every
  L/D figure (`data/error_model.json`).
- **Trip strips.** Against 643 tripped points on 13 airfoils (trip on both
  surfaces, 2% upper and 5% lower chord in all but one 13-point tape file),
  NeuralFoil with free transition under-predicts drag by 23%; with transition
  forced at the trip location (`xtr_upper`, `xtr_lower`) the bias is 6% (on the
  precisely documented 2004 runs: 19% → 2%) and lift error falls by a third.
  The transition inputs work, which had not been checked against experiment
  before. Six more files (242 points, S7075 and SD8020) have one upper-surface
  trip at 25-68% chord: there free transition over-predicts drag by 6%, and
  forcing it moves the bias to −6% without lowering the error (13% → 15%).
- **Through stall** (`benchmark/uiuc_stall_validation.py`, 298 clean lift sweeps past
  CLmax, Re 30k-500k): CLmax over-predicted by 0.06 (~5%); stall angle within
  ~1.5° (NeuralFoil ~1° early); past stall the CL error nearly doubles while
  confidence drops 0.89 → 0.52; CM off by 0.013 (~20% of typical) on the 145
  runs with a measured CM (the Vol 1-2 lift files hold one constant CM per run,
  so their 152 runs are left out). Measured
  hysteresis is 0.05 typical but >0.4 in the worst tenth. Figures `24`-`25`;
  data `data/uiuc_stall_validation.csv`.
- **What `analysis_confidence` tracks: drag, not lift.** Drag error falls
  monotonically from 32% (confidence < 0.5) to 9% (> 0.95); r = −0.43, same
  sign in every Re band, and rank correlation −0.65 at the airfoil level. Lift
  error is flat across confidence (r = 0.00). An earlier version of this
  project reported r ≈ −0.48 between confidence and *relative* lift error on
  the E387 alone; that was driven by near-zero-lift points and does not hold in
  absolute terms or on the wider benchmark.
- **E387 in detail** (`benchmark/e387_neuralfoil_validation.py`, with headless XFoil at
  the same conditions): lift within ~5% from Re = 200k up and 11% at 100k;
  drag ~12% from 200k up and 22% at 100k, where both NeuralFoil and XFoil miss
  the laminar-separation-bubble drag (figure 13).

Figures: `12`-`17`, `21`-`25`; data in `data/uiuc_experimental.csv`,
`data/uiuc_experimental_lift.csv`, `data/uiuc_neuralfoil_validation.csv`,
`data/uiuc_stall_validation.csv` and the `data/uiuc_validation_*.csv`
summaries; raw source files in `data/uiuc_lsat/`.

## Second tunnel: the Princeton "Airfoils at Low Speeds" data set

(`benchmark/soartech8_parse.py`, `benchmark/soartech8_neuralfoil_validation.py`)

The whole benchmark then runs again on a separate, older data set: SoarTech
8, *Airfoils at Low Speeds* (Selig, Donovan & Fraser 1989). Those runs
happened in the Princeton 3×4 ft smoke tunnel between 1986 and 1989, and the
same archive shares them (`Stec8.zip`, unpacked in `data/soartech8/`).

That gives **127 airfoil and setup blocks with 7,762 drag points** on 54
airfoils (68 models) and a flat plate, Re 57k-314k, and **135 lift files with
15,565 lift points** on 36 of those airfoils and the flat plate, Re 19k-302k
(1,480 lift points below 55k). It also gives something UIUC doesn't: somebody
measured **the actual models with a profiler** and published those shapes next
to the design ones. Clean and trip-strip blocks are kept: 6,481 drag points
(4,737 clean, 1,744 tripped), of which 6,446 have coordinates (the flat
plate's 35 do not). Flaps and gurney flaps (563 points) and blowing, clay
leading edges, high turbulence and mixed setups (718 points) are dropped. All
68 models fit the Kulfan shape to under 0.07% of chord.

**Clean runs, NeuralFoil `large` on the measured model shape, 4,702 points:**

| Re | n | mean ΔCL | drag error, mean / median | drag bias | confidence |
|---:|---:|---:|---:|---:|---:|
| 60k | 759 | 0.101 | 17% / 13% | +12% | 0.96 |
| 100k | 1,018 | 0.092 | 12% / 8% | +3% | 0.95 |
| 150k | 810 | 0.082 | 10% / 7% | +1% | 0.95 |
| 200k | 1,157 | 0.081 | 9% / 6% | −2% | 0.95 |
| 300k | 958 | 0.077 | 9% / 7% | −4% | 0.96 |
| **all** | **4,702** | **0.086** | **11% / 8%** | **+1%** | **0.96** |

- **It replicates.** Drag 11% / 8% (UIUC 12% / 8%), the same Re trend and the
  same sign change of the bias; L/D typically 15% off, 21% mean, over-predicted
  by 15% (UIUC: identical). Lift slightly worse (0.086 vs 0.072), same +0.04 to
  +0.05 bias in both tunnels. `xxlarge` again no better. An `n_crit` sweep
  (5, 7, 9, 11) on this tunnel gives 13.0 / 11.3 / **11.1** / 20.8% drag error:
  the default 9 is the best setting (figure `26`).
- **Cross-archive comparison.** Each Princeton polar on the 15 shared
  airfoils is paired with exactly one nearest-Re UIUC polar, giving 87 polar
  pairs and 1,241 unique matched (Re, α) points. The archives differ by
  **10.9% in drag** (95% airfoil-cluster interval 9.1-12.9%; UIUC 4.8%
  higher) and 0.044 in CL. NeuralFoil differs from UIUC by 10.5% and from
  Princeton by 9.7% on the same points. This is cross-archive disagreement,
  not a pure tunnel-reproducibility ceiling: the model builds, coordinate
  provenance, dates and reduction procedures also differ. Figure `27`;
  `data/cross_tunnel_*.csv`.
- **Measured vs design geometry.** The 56 models with both coordinate sets
  deviate from their design by 0.22% chord RMS typically (max 0.68%, E387B),
  so the 0.5% build-error scale assumed in the manufacturing study is a
harsh case: 3 of the 56 models exceed it. Running NeuralFoil on the measured shape lowers drag error from
  12.8% to 11.1% and lift error from 0.091 to 0.081 (46 of 56 models improve);
  the shape change alone moves NeuralFoil's drag by 5% and lift by 0.03.
  Figure `28`; `data/soartech8_geometry_effect.csv`.
- **Trips** (34 runs, 18 models, 1,744 points, mostly a single upper-surface
  strip at 20-70% chord): no free-transition bias here, because a mid-chord
  strip sits near natural transition; forcing transition still cuts drag error
  13.5% → 11.8% and lift error 0.084 → 0.071.
- **Stall** (115 clean lift sweeps past CLmax at Re ≥ 55k, 36 airfoils): CLmax
  over-predicted by 0.11 (UIUC 0.06), stall angle within ~1.3°. At Re 19-40k
  (MB253515) NeuralFoil finds no stall before 20°.
- **Confidence.** Point level replicates at the extremes (30% drag error below
  0.5, 10% above 0.95; lift r = −0.03) but is weaker in between (r = −0.26 vs
  −0.43, flat middle bins) and the **airfoil-level rank correlation does not
  replicate** (−0.08 over the 68 models, n.s., vs −0.65): 89% of Princeton points sit above 0.95.
  The score separates trusted from untrusted drag; it is not a fine-grained
  error estimate.

Data: `data/soartech8_experimental*.csv`, `data/soartech8_*_coords.csv`,
`data/soartech8_neuralfoil_validation.csv` and `data/soartech8_*.csv`
summaries; raw files in `data/soartech8/`.

## XFoil decomposition, honest statistics, fitted error model

(`benchmark/xfoil_decomposition.py`, `benchmark/clustered_statistics.py`, `benchmark/fit_error_model.py`)

- **Where the error comes from.** Headless XFoil at all 9,130 clean conditions
  of both tunnels on the same Kulfan geometry NeuralFoil saw (converged at
  8,814, 96.5%). NeuralFoil-vs-tunnel on all 9,130 points is **11.7%**, the
  same figure the clustered statistics report. On the 8,814 points where XFoil
  also ran, so that the three can be compared like for like, mean |ΔCD/CD| is
  **NeuralFoil-vs-tunnel 11.2%, XFoil-vs-tunnel 12.1%, NeuralFoil-vs-XFoil
  2.8%** (median 1.7%). Signed errors correlate at
  r = 0.95; a centered simple regression gives R² = 0.895; the
  network's own part is < 4% in every Re band of both tunnels, including 60k.
  NeuralFoil is *closer* to experiment than XFoil on 55% of points and has the
  lower mean error in every band (it smooths XFoil's scatter). Lift: 0.079 /
  0.082 / 0.011. The confidence score follows both parts on attached-flow
  points: |XFoil − tunnel| (r = −0.40) and |NeuralFoil − XFoil| (−0.33). Those
  two cannot be told apart, and by rank it follows the second more closely
  (−0.41 against −0.21). It flags where XFoil's solution is ill-conditioned,
  which is also where XFoil's physics is wrong. XFoil converges at only 56% of
  conditions with confidence
  < 0.5 vs 99% above 0.95. Figure `29`; `data/xfoil_decomposition*.csv`.
- **Clustered intervals.** Points within a polar are one α sweep and are not
  independent; the independent unit is the airfoil. An airfoil-cluster
  bootstrap (B = 2,000) gives 95% intervals **1.3-5× wider** than the naive
point bootstrap. Everything survives: drag error 12.3% [11.3, 13.4] UIUC, 11.1%
  [10.3, 12.0] Princeton; L/D bias +15% [12, 18] in both; r(conf, |ΔCD/CD|)
  −0.43 [−0.50, −0.35] and −0.26 [−0.33, −0.20]; lift r includes zero in both.
  The one non-replicating statistic is the airfoil-level rank correlation
  (−0.65 [−0.80, −0.46] vs −0.10 [−0.34, 0.14]), and the correlation anatomy
  shows why: 26% of the confidence variance is between airfoils in the UIUC
  set vs 7% in Princeton, so there the correlation lives entirely along the α
  sweep. Figure `30`; `data/clustered_statistics.csv`,
  `data/confidence_correlation_decomposition.csv`.
- **Fitted error model.** Gamma GLM (log link) of expected |ΔCD/CD| on
  log10(1.001 − confidence), log10(Re/1e5), α, α², camber, thickness; 8,211
  attached-flow points. Effects: ×1.87 per decade of (1 − confidence), ×0.43
  per decade of Re, ×1.035 per % camber, no thickness effect. Held-out-airfoil
  MAE 0.074 vs 0.087 constant vs 0.079 six-bin table; Spearman 0.39; 80th/95th
  percentile bands cover 80%/95%; transfers UIUC→Princeton (0.071 vs 0.083)
  and back (0.078 vs 0.088), training only on airfoils the test tunnel did not measure. Coefficients + worked examples in
  `data/error_model_fit.json`. Figure `31`.

## What the error costs a design (`rotor/rotor_uncertainty.py`, `rotor/validate_bemt.py`, `benchmark/repeatability.py`)

- **The noise floor.** Two Princeton models were mounted and run a second time
  in the same tunnel by the same builder. Over 95 matched points they disagree
  with themselves by **3.7%** in drag and 0.009 in lift, against 10.9% between
  the two archives and 11.7% for NeuralFoil. So the model error is three times
  the repeatability of the experiment, and about the same size as the broader
  cross-archive gap. The floor is not flat: 1.5-2.0% at Re = 300k,
  4.7-8.3% at Re = 100k.
- **Into a rotor.** A four-rotor lift configuration, R = 0.50 m, two blades,
  E387 section, 1,910 rpm, 38.5 N per rotor, 15.7 kg all-up. Every one of 24
  blade stations sits inside the benchmark's Re = 60k-500k (117.5k at the root
  cut, 405.7k at 75% span, 475.5k at the tip). Hover power splits **63.1%
  induced / 36.9% profile**, which matches the ~60% a rotorcraft reviewer
  quoted and is the check that the rotor is representative at all.
- **The solver, checked.** Before trusting any of that, the blade-element
  solver was run against 242 measured static points on 14 UIUC propellers
  whose airfoil is known exactly (Deters' 3D-printed DA4002 and DA4022,
  SDA1075 section). Inside Re = 40k-98k at 75% span it lands within **1%** of
  measured thrust on average and **4% high** on power, with 9% and 13%
  scatter; the two blade families miss in opposite directions, and it
  over-rewards an added blade by about 3%. Below Re 40k NeuralFoil's section
  polar stalls early and the solver under-predicts thrust by 14-37%. Nothing
  in that database reaches this rotor's Re 118k-475k. Doing this also found
  and fixed a silent inflow-bracket failure in the solver. Rerunning the whole
  test with **XFoil** filling the section table instead of NeuralFoil moves the
  answer by 0.1-0.9 points, and the two disagree on thrust by a median 1.2%
point-by-point inside that window, so the residual is the blade-element model or the geometry,
  not the network's emulation of XFoil.
- **Correlated or independent decides the answer.** 1,000 Monte Carlo draws
  per case, error drawn from the fitted Gamma model at each station's own
  conditions, re-trimmed to constant thrust every draw. Correlated along the
  blade (the honest case: it is one airfoil) gives a power-error spread of
  **3.3%**; independent gives **1.0%**. A factor of 3.4 rides on an assumption
  most studies leave unstated.
- **The rule that generalises.** Across all 28 in-envelope rotors in the
  48-rotor sizing sweep, the propagated hover-power error is
  **0.93 x (profile share of hover power) x (section drag error)**, with a
  standard deviation of 0.009 on that coefficient. The profile share runs from
  14% to 52% across those rotors, so the propagated error runs from 1.5% to
  5.8% for the same 11.7% section error. The number belongs to the rotor as
  much as to the surrogate; the mechanism belongs to everyone.
- **Diluted, then compounded, then diluted.** At fixed weight a 7.4% section
  drag error (what the model expects on *this* blade, not the 11.7% pooled)
  arrives as a **2.9%** hover-power error, because 63% of hover power is
induced. Close the design loop, letting battery mass feed back into weight,
  and the power error more than **doubles (2.3-2.5x)**. Take-off weight still
  moves less than the drag error: the **amplification factor is 0.63-0.74**,
  steady across the distribution. In grams, the 90% interval of the measured
  error is worth about **3.5 kg on a 15.7 kg aircraft**.
- **Hover is the mild case.** The same rotor in level forward flight: shaft
  power falls from 291 W to a minimum of 216 W at 12 m/s (the power bucket),
  while the profile share climbs from **41% in hover to 68% at 14 m/s**. The
  same 11.7% drag error costs 7.6% of shaft power there against 4.5% in hover,
  so forward flight is **1.7x worse**. The rule holds throughout, coefficient
  0.938 to 0.963. And an unhappy coincidence: least-power speed (12 m/s) sits
  within 2 m/s of worst-error speed (14 m/s), so an endurance mission is sized
  exactly where the uncertainty bites hardest.
- BEMT is a model with its own unquantified error and the Gamma model was
  fitted to non-rotating two-dimensional residuals. Forward flight is coarser
  still: uniform inflow, no cyclic, no flapping, stopped at mu = 0.2, and 3%
  off the hover solver at zero speed, so its numbers are only quoted as ratios
  within itself. The study propagates uncertainty; it does not predict a rotor.

## Uncertainty-aware optimizer (`design/uncertainty_aware_design.py`)

The benchmark above showed that NeuralFoil's confidence is a reliable warning
about its drag error. This module feeds that back into the optimizer: alongside
worst-case L/D, it rewards designs that live where NeuralFoil is confident (one
dial, `w_conf`), on the same 5×5 grid, seeds and continuation as the pipeline.

| `w_conf` | worst-case L/D | mean confidence | drag error expected at that confidence |
|---:|---:|---:|---:|
| 0 (blind) | 38.5 | 0.16 | ~32% |
| 0.5 | 37.7 | 0.96 | ~9% |
| 1 | 37.7 | 0.96 | ~9% |
| 2 | 37.5 | 0.96 | ~9% |
| 4 | 36.7 | 0.97 | ~9% |
| 8 | 35.2 | 0.98 | ~9% |

With the dial off the optimizer lands, like airfoil B, at confidence 0.16: a
predicted 38.5 that the surrogate's own drag record says is wrong by a third on
average. There is a family of near-equal designs inside and outside the
validated region and nothing breaks the tie. `w_conf = 0.5` breaks it: the
design moves to confidence 0.96 for a 2% drop in predicted worst-case L/D.
(An earlier version of this sweep, on a coarser 3×3 grid, found a poorer
baseline at 32 and made the confidence term look like a free performance gain;
it is not, it costs ~2%.) No prior airfoil-optimization work appears to feed a
surrogate's own measured reliability back into the design loop this way.
Figure: `20_trust_vs_performance.png`; data in `data/uncertainty_aware_sweep.csv`.

## Multi-objective extension (`design/multiobjective.py`)

L/D alone is a thin objective for an aircraft that flies over people, gets built
in the field, and must not stall. This module designs across **four physically
grounded, differentiable objectives** and traces the dial from pure efficiency
to "community-friendly" (quiet + gentle-stall):

| Objective | Metric | Direction |
|-----------|--------|-----------|
| Efficiency | worst-case L/D over the envelope | maximize |
| Safety | CLmax / stall AoA at Re=50k (lift retained at 12°) | maximize |
| Structure | max thickness = spar depth (stiffness ∝ t³) | maximize |
| Noise | trailing-edge δ*=θ·H (Brooks-Pope-Marcolini self-noise) | minimize |

Results (three weight profiles):

| Profile | Worst-case L/D | Stall AoA | Max thickness | TE noise δ* |
|---------|---------------:|----------:|--------------:|------------:|
| efficiency | **38.5** | 9.0° | 8.0% | 15.1e-3 |
| balanced | 33.9 | 10.0° | 10.4% | 11.9e-3 |
| community | 17.8 | **11.5°** | **13.7%** | **11.1e-3** |

**Finding:** structure and low-Re efficiency are in strong tension - forcing a
13.7% spar costs ~54% of worst-case L/D. The "community" design buys a 3.5°
stall margin (vs 1° for efficiency) and ~27% quieter TE for that price. The
noise proxy uses NeuralFoil's boundary-layer output directly, so it is a real
acoustic signal, not a hand-wave. New figures: `5_multiobj_shapes.png`,
`6_multiobj_radar.png`, `7_multiobj_stall.png`; metrics in
`data/multiobjective_metrics.csv`.

## Manufacturing robustness + validation (`design/manufacturing_robust.py`, `design/xfoil_validate.py`)

A field-built or 3D-printed wing never matches the CAD shape. This stage makes
the design robust to *build error* as well as operating conditions, then
validates it two ways.

**Manufacturing-robust optimization.** Build error is modeled as bounded random
perturbations of the Kulfan weights (truncated Gaussian, mean 0.565% chord RMS
surface error). Samples are explicitly conditioned on a 0.4%-chord minimum
local thickness for both designs; 40 accepted paired draws required 145
attempts (27.6% acceptance), and every accepted shape is retained. `B_mfg`
maximizes worst-case L/D over both the operating envelope *and* a fixed
8-member error ensemble. `B_nominal` is robust to operating conditions only.

**Out-of-sample validation** against 40 *fresh* build-error realizations the
optimizer never saw:

| Design | As-designed worst-case L/D | Built: mean | Built: 5th-pct | Built: min |
|--------|---------------------------:|------------:|---------------:|-----------:|
| B_nominal | 38.0 | 19.4 | **9.7** | **8.4** |
| B_mfg | 30.5 | 19.2 | 8.7 | 7.4 |

**Finding:** the corrected physical-geometry experiment is a null/negative
result for this small training ensemble. `B_mfg` gives up substantial
as-designed performance and does not improve the held-out mean, 5th
percentile or minimum. The earlier 2× claim came from scoring self-crossing
airfoils and is withdrawn.

**Parent-solver consistency check against XFoil.** A headless XFoil 6.99 binary
(compiled from source with a no-op X11 stub; see `THIRD_PARTY_XFOIL.md`) gives
a reference from the low-order solver NeuralFoil emulates, not independent
physical truth. At Re=200k both corrected designs converge at 10/10 angles;
mean L/D gaps are 4% (`B_nominal`) and 3% (`B_mfg`). Across the full envelope,
the gap reaches 15% at Re=50k for `B_mfg`. This check cannot rescue or prove a
manufacturing conclusion; higher-fidelity CFD or experiments are still needed.
Figures: `8_manufacturing_robustness.png`,
`9_fidelity_check.png`; data in `data/manufacturing_validation.csv`,
`data/xfoil_validation.csv`, `data/fidelity_check.csv`.

## Envelope-wide XFoil trust map (`benchmark/xfoil_validate_envelope.py`)

The 200k check was one slice. This sweeps the parent XFoil solver across the full Re envelope
(50k-500k) and maps the NeuralFoil-vs-XFoil L/D error over every (Re, AoA) cell.

Two findings worth their own line:

1. **Both corrected designs are numerically tractable.** `B_mfg` converges in
   XFoil at all 45 (Re, AoA) points; `B_nominal` converges at 43/45, missing
   one point each at 50k and 100k. This no longer supports the old claim that
   manufacturing robustness implies attached, numerically robust flow.
2. **The parent-solver gap depends on Re and design.** Mean absolute L/D error
   for `B_nominal` ranges from 3.2% to 7.8%. For `B_mfg` it is 1.6-6.5% from
   100k upward but reaches 15.2% at 50k. Mean confidence is 0.86 and 0.91,
   respectively. Agreement with XFoil checks emulation consistency; it does
   not validate either design against physical flow.

Practical upshot: trust the surrogate for cruise/climb design points; re-check
low-Re conditions, and any finalist as aggressive as
`B_nominal`, in XFoil or wind tunnel. Figures: `10_trust_map.png`,
`11_envelope_polars.png`; data in `data/xfoil_validation_envelope.csv`.

## The reusable tool (`design/airfoil_designer.py`)

Everything above is wrapped into one config-driven tool so a new vehicle/mission
is a **YAML change, not a code change** - the "useful to others" direction. A
student or NGO engineer points it at their own envelope and gets a robust,
multi-objective, XFoil-validated section.

```bash
python design/airfoil_designer.py configs/delivery_drone.yaml
python design/airfoil_designer.py configs/small_turbine.yaml
```

The config exposes every knob: operating envelope + grid density, design point,
objective weights (efficiency / safety / structure / noise), manufacturing-
tolerance robustness (on/off, error magnitude, ensemble size), geometry
constraints, NeuralFoil fidelity, and multi-start seeds. The tool optimizes
(multi-start), evaluates on a fine grid, writes CSV + figures, and runs an
optional best-effort XFoil validation - all into `runs/<name>/`.

Two example missions show the dial producing genuinely different airfoils:

| Mission | Objectives (priority) | Mfg-robust | Result |
|---------|-----------------------|:----------:|--------|
| `delivery_drone` | efficiency + **safety + quiet** (overflies people) | yes (~0.5% chord) | 9.5% thick, CLmax 1.91, worst-case L/D 41.5; **XFoil 9/9, gap 1.2 L/D** |
| `small_turbine` | efficiency + **structure** (thick blade) | no (molded) | **18.0% thick** (the upper bound), worst-case L/D 50; XFoil 7/9 at Re 350k (no convergence at 1° and 4°), gap 1.5 L/D |

Same code, opposite designs: the drone is thin/quiet/forgiving, the turbine is
thick/efficient. The structure weight visibly drives section depth (9.5% vs 18%).
The table is from the 16 November 2026 run. The build-error copies are now drawn from
the same truncated normal as `design/manufacturing_robust.py`, and every copy must keep
0.4% chord local thickness. Before that, one of the eight drone copies had crossed
surfaces (minimum thickness -0.23% chord). The drone moved from 10.3% thick, CLmax
1.98 and XFoil gap 1.6 to the numbers above. The turbine has no build-error copies;
its old row (13.9%, L/D 59) was out of date before this change.
The tool also reports XFoil validation *coverage*, so an aggressive design that
real viscous flow can't sustain is flagged rather than trusted blindly.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Easiest start: the guided notebook
jupyter notebook tutorial.ipynb

# Or design from a mission config
python design/airfoil_designer.py configs/delivery_drone.yaml

# Or reproduce the research studies
python design/airfoil_pipeline.py          # single-point vs robust + tradeoff
python design/multiobjective.py            # efficiency / safety / structure / noise
python design/manufacturing_robust.py      # build-tolerance robustness
python benchmark/xfoil_validate_envelope.py   # surrogate consistency map vs parent XFoil
python benchmark/uiuc_lsat_parse.py           # official UIUC wind-tunnel files -> one table
python benchmark/uiuc_neuralfoil_validation.py  # 55-airfoil benchmark of NeuralFoil
python benchmark/uiuc_stall_validation.py     # lift through stall: CLmax, stall angle, CM
python benchmark/soartech8_parse.py           # Princeton "Airfoils at Low Speeds" files -> tables
python benchmark/soartech8_neuralfoil_validation.py  # second tunnel, tunnel-vs-tunnel, measured geometry
python benchmark/e387_neuralfoil_validation.py  # E387 in detail, with XFoil
python benchmark/xfoil_decomposition.py       # XFoil at all 9,130 clean points: physics vs network error (~25 min, 8 procs)
python benchmark/clustered_statistics.py      # airfoil-cluster bootstrap intervals + correlation anatomy
python benchmark/fit_error_model.py           # cross-validated Gamma GLM error model -> data/error_model_fit.json
python benchmark/repeatability.py             # same model, same tunnel, twice: the 3.7% noise floor
python benchmark/testbench.py                # the fixed test bench and NeuralFoil's baseline on it
python benchmark/drag_correction.py           # correction A, B, C, the Re gate; the locked LTPT look
python benchmark/residual_scatter.py          # what the error left after correction A is made of
python benchmark/nf_boundary_layer.py         # NeuralFoil's boundary-layer state at all 9,130 points (~2 min)
python benchmark/bl_state_experiment.py       # does that state help the correction? (no, see the plan)
python benchmark/bl_error_bar_experiment.py   # does it help the error model? (no, see the plan)
python benchmark/drag_correction_figure.py    # figure 39
python rotor/rotor_uncertainty.py         # the drag error through a hover rotor and a weight loop (~17 min)
python rotor/rotor_uncertainty.py --explore     # just the rotor sizing sweep
python rotor/rotor_uncertainty.py --from-cache  # redo the closure and figures, reuse the Monte Carlo
python rotor/validate_bemt.py             # the solver against 14 measured UIUC propellers (~2 min); --xfoil for the XFoil split
python rotor/hover_lowre_validation.py    # the solver against 327 measured hover points on 15 rotors (Harris 2020), zero thrust, and a swirl estimate (~2 min)
python benchmark/langley_ltpt_parse.py       # NASA Langley LTPT E387 table (TM-4062 Table B1) read off the scanned pages
                                              # needs poppler (pdftotext, pdfimages): brew install poppler, or apt install poppler-utils
python benchmark/ltpt_neuralfoil_validation.py # NeuralFoil against the E387 in a third tunnel
python rotor/zero_thrust_physics.py      # induced power, hub torque and transition as explanations for the zero-thrust gap (~10 s)
python design/uncertainty_aware_design.py  # confidence-aware optimizer sweep
python tools/rebuild_all_figures.py       # figures 1-32, from the saved CSVs
# figures 33-39 come from their own scripts above: 33-35 rotor/rotor_uncertainty.py,
# 36 rotor/validate_bemt.py, 37 rotor/printed_rotor.py, 38 rotor/hover_lowre_validation.py,
# 39 benchmark/drag_correction_figure.py
```

New to the project? Start with [`tutorial.ipynb`](tutorial.ipynb) - it designs an
airfoil for a mission you specify in a few seconds and explains each step.
True-XFoil validation is optional and needs an `xfoil` binary (see
[THIRD_PARTY_XFOIL.md](THIRD_PARTY_XFOIL.md)); the Langley parser also needs
poppler, and everything else runs with `requirements.txt` alone. Licensed MIT (see [LICENSE](LICENSE)).

## Outputs

```
data/
  airfoil_A_kulfan.csv / airfoil_A_coords.csv   # geometry (params + coordinates)
  airfoil_B_kulfan.csv / airfoil_B_coords.csv
  grid_evaluation.csv      # CL, CD, CM, L/D, confidence for A & B over 11×9 grid
  tradeoff_family.csv      # peak/worst/mean L/D + Pareto flag for each λ
  uiuc_lsat/               # raw UIUC wind-tunnel files (Vols 1-4), as downloaded
  uiuc_experimental.csv    # all 5,441 measured drag points in one table
  uiuc_neuralfoil_validation.csv + uiuc_validation_*.csv   # benchmark, point-by-point + summaries
  uiuc_experimental_lift.csv / uiuc_stall_validation.csv   # lift runs through stall
  e387_experimental_NREL.csv / e387_neuralfoil_validation.csv   # E387 detail (+ XFoil)
  soartech8/               # raw Princeton SoarTech 8 files (Stec8.zip), as downloaded
  soartech8_experimental*.csv / soartech8_*_coords.csv   # Princeton polars, lift, measured + design coords
  soartech8_neuralfoil_validation.csv + soartech8_*.csv  # second-tunnel benchmark + summaries
  cross_tunnel_*.csv       # UIUC vs Princeton vs NeuralFoil on the 15 shared airfoils
  xfoil_decomposition*.csv # XFoil at every clean point: NF-vs-tunnel, XFoil-vs-tunnel, NF-vs-XFoil
  clustered_statistics.csv / confidence_correlation_decomposition.csv   # cluster-bootstrap CIs, correlation anatomy
  error_model_fit.json / error_model_cv.csv / error_model_calibration.csv  # fitted error model + CV
  repeatability_same_model.csv   # same model, same tunnel, twice: the 3.7% noise floor
  rotor_design.csv         # blade stations of the design rotor at the hover trim point
  rotor_sizing_sweep.csv   # 48 rotors: why Reynolds position and figure of merit trade
  rotor_propagation.csv / rotor_propagation_summary.csv  # 4,000 Monte Carlo rotor trims
  rotor_weight_closure.csv # power -> battery -> weight, and the amplification factor
  rotor_forward_flight.csv # profile share and propagated error against airspeed
  harris2020/              # Harris (2020) NASA CR Appendix A text layer, PDF hash, Liege rotor-db copy for the parse check
  hover_lowre_*.csv / hover_zero_thrust.csv   # measured hover rotors, tip Re 139.5k to 548k: parse, zero thrust, sweep
  hover_swirl.csv          # swirl estimate against the power shortfall, CT/sigma 0.02 to 0.10
  langley_ltpt_e387/       # TM-4062 PDF (SHA-256 in source.json), text layer, parsed e387_ltpt.csv
  ltpt_neuralfoil_validation.csv # NeuralFoil against LTPT, per point
  testbench_results.csv / drag_correction_*.csv / residual_scatter.csv   # the test bench and every correction tried
  nf_bl_state.csv / bl_state_*.csv / bl_error_bar_*.csv   # NeuralFoil's boundary-layer state, and what it did and did not help
  zero_thrust_physics.csv  # per zero-thrust point: induced bound, n_crit ratios, matching transition
  zero_thrust_hub_fit.csv  # CP = hub + per-blade * sigma at each test and tip Re
  uncertainty_aware_sweep.csv
figures/
  1_shapes.png             # overlaid optimized shapes
  2_LD_vs_AoA.png          # L/D vs AoA at Re = 50k / 200k / 500k
  3_LD_heatmap.png         # L/D over the (Re, AoA) envelope: A, B, and B−A
  4_tradeoff.png           # peak-vs-robustness Pareto frontier
  12-16_e387_*.png         # E387: NeuralFoil vs XFoil vs experiment
  17_multifoil_parity.png  # 55-airfoil lift / drag parity
  20_trust_vs_performance.png
  21-23_uiuc_*.png         # error by airfoil, confidence calibration, tripped runs
  24-25_uiuc_*.png         # CLmax / stall-angle parity, lift curves through stall
  26-28_*.png              # two archives + n_crit, cross-archive match, measured vs design geometry
  29_xfoil_decomposition.png / 30_clustered_statistics.png / 31_error_model.png
  32_error_vs_reynolds.png # drag error vs Re, both archives, network and XFoil separated
  33_rotor_power_uncertainty.png / 34_weight_amplification.png   # the rotor and the weight loop
  35_forward_flight.png    # the power bucket, and the profile share rising with airspeed
  36_bemt_validation.png   # the solver against measured propellers with a known section
  37_printed_rotor_prediction.png   # stand readings predicted for the printed E387 rotors
  38_hover_lowre.png       # measured hover rotors: zero-thrust profile power, power error over the sweep
  39_drag_correction.png   # every correction tried on the drag error, and what the best one leaves behind
```
