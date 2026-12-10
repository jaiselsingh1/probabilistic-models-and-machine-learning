# Homework 3

Question 1 is the abstract of *Search, then distill*, the project proposed in
Homework 2, Question 3. Question 2 follows the methodological option. The
setting, algorithm and evaluation take three pages, including the references.

- `hw3.tex` and `preamble.tex` are the LaTeX sources. The PDF is supplied separately.
- `q2_gps.py` rebuilds both figures, the comparison table and the numerical values.
- `figures/` holds the generated PDFs and LaTeX inputs.
- `results/` contains the measurements used in the write-up.
- `reacher/` contains the Reacher model, experiments and training code.

## Reproduce

Run from this directory with Python 3.11. The course environment already has the
Python dependencies. For a new environment, install them with the first command.

```bash
python -m pip install -r requirements.txt
python q2_gps.py
latexmk -pdf -interaction=nonstopmode -halt-on-error hw3.tex
```

The analysis uses NumPy and Matplotlib on CPU. The saved figures also allow
direct compilation with the TeX setup used for Homework 2. All measurements
needed to rebuild the write-up are included.

## Question 1

Figure 1 takes the first test start of the action-copying comparison for
training seed 31. The script checks that the starting state is identical for
the two policies and the planner. It recovers the fingertip position from
the two arm angles, using link lengths 0.10 and 0.11 m. The initial position
is plotted. Only the 50 post-control states contribute to the cost.

## Question 2

Each Reacher training seed (31, 53, 79) uses 64 starts beginning at 41000,
42000 and 43000, respectively. I first compute the mean return over test
starts within each run, then take the three paired differences. The two-sided
95% Student t intervals use two degrees of freedom. Different rows have
different test sets. Compare methods within a row.

| Comparison | Test starts | Arrays in `results/reacher_<seed>.npz` |
| --- | --- | --- |
| State fit, planner weight 1 vs. 0 | 89100–89163 | `fixed_feedback4`, `fixed_task4` |
| State fit, calibrated weight 4 vs. 0 | 89364–89427 | `tuned_feedback`, `tuned_task` |
| Copy actions vs. match states on the same task-only plans | 89500–89563 | `clone1`–`clone4`, `rot1`–`rot4` |
| Further state matching from a well-trained copy | 92000–92511 | `fine0`, `fine64` |

The suffix `_x` denotes the reset and 50 subsequent states. The columns contain
time, four positions (including the target), and four velocities. The suffix
`_u` denotes the 50 pairs of motor commands. `reacher_references.npz` holds the
planner and zero-command comparisons. Figure 2 uses training starts for the
weight choice on the left and the third row of the table on the right.

The script checks the selected weight, the two-state matching formula, and
the measured and predicted loss slopes at the elbow limit. It reads the
per-pass weight changes from `weights.npz` and the self-matching tests from
`self_projection.json`. For row 3 the state fit produces identical evaluation
commands in rounds 2–4. For seed 31 each feedback comparison yields identical
student commands in round 4, even though the planners in row 2 produced
different commands in round 2. The script checks these claims separately.

The 512-start comparison uses a separate follow-up. I continued action
regression on the last round's labels with Adam and then L-BFGS until the
training error reached a plateau. I then refitted each copy on the same
64 planned paths with 64 state-matching proposals, refined dynamics
derivatives and an extended line search. The settings are in
`reacher/research/reacher_state_rot/clone_start/LINE_SEARCH.md`.
The cost of 3.86 belongs to the incoming copies on these 512 starts.
The table's 4.61 uses the original four-round budget on 64 other starts.

The self-cost comparison uses the 64 training paths for each of three seeds.
For every start the script compares the fitted path's cost to the planner
path's cost against itself. It also rescores the saved paths before and after
the refit with the Sinkhorn divergence, checking both marginals and the
primal and dual values. Training used the transport cost D throughout the
state fits. Training with the divergence is the proposed follow-up.

For that future test, write the paired return gain as the divergence fit's
return minus the comparator's. The lower endpoint of its two-sided 95%
interval must exceed zero against D. Against the copy trained to a plateau,
the proposed noninferiority margin is 5% of the planner's mean cost on the
same fresh starts. This borrows the percentage from the earlier two-sided
equivalence test of the copy against the planner and changes the comparison.

The Walker, Push-T and Blind Peg measurements come
from separate pilot experiments. The script computes their first recorded
threshold crossing, joint success counts and trapezoidal areas, respectively.
`original_files.sha256` lists the project files from which I extracted these
measurements. The complete training checkpoints and candidate banks reside
in the research archive.

## Training code

The full-sequence optimizer is in `reacher/src/trajopt/path_integral.py`.
The planner penalty, transport calculation and policy update are in
`reacher/src/gps/{coupling,rot,episode_step}.py`. The paired action regression
is in `reacher/research/reacher_state_rot/fit_check.py`. It uses full batches
and the same trial step fractions as the state fit.

To repeat the original Reacher training in a separate environment, I used
NumPy 2.4.3, MuJoCo 3.6.0, PyTorch 2.10.0 and tyro 1.0.13. The following
optional commands run native simulations and write new experiment data
under `reacher/research/reacher_state_rot/raw/`. The short reproduction above
reads the fixed extracts in `results/`.

```bash
cd reacher
python -m research.reacher_state_rot.confirm train
python -m research.reacher_state_rot.confirm score
python -m research.reacher_state_rot.eta_check
python -m research.reacher_state_rot.eta_trial
python -m research.reacher_state_rot.fit_check
```
