# Reacher teacher-weight check

## Protocol frozen before calibration

Does pulling the planner toward the incoming policy hurt the policy it subsequently
teaches? Compare a freely re-solved task-only teacher with a teacher that minimizes
native episode cost `J + eta * D`. Both students use the same direct state-only ROT
fit. Higher standalone native return is better.

**Calibration.** Use the archived shared first updates from seeds 31, 53 and 79.
Within each 64-reset training roster take indices 3, 19, 35 and 51, fixed in advance.
On each reset warm-start from its saved task-only plan and search with weights
`0, 0.25, 1, 4, 16, 64`. Use the identical Gaussian perturbation stream at each
weight. Advance all searches until all satisfy the existing final-noise plateau,
with 512 candidates, 50 controls per path and the existing 400-pass limit.
Replay each retained plan and recompute its native cost and lifted-cosine ROT
distance to the same incoming student. Check the recomputed objective against the
solver score. Only these training quantities enter the selection.

For each seed define relative teacher cost increase as `mean(J_eta)/mean(J_0)-1`
and relative distance reduction as `1-mean(D_eta)/mean(D_0)`. I set the task-cost
allowance to 5% per seed for this experiment. Among positive weights inside that
allowance with positive distance reduction in all three seeds, select the largest
median seed-level reduction. Break an exact tie with the smaller weight. Report
whether the reduction is at least 5% in the median, and report each seed. Freeze
the selected weight on disk before fitting. If none qualifies, report the frontier
and score the existing matched 0 and 1 checkpoints on the fresh roster. Label that
read as the existing comparison. There is no second grid.

**Paired feedback.** Start from the same 64 training starts, student, feature scale,
normalizer, teacher controls and Adam state at round 1. Recover Adam by replaying
the original first fit against the hashed first teacher bank. Require an exact
match to the archived parent weights and native commands. For rounds 2–4 re-solve
both teachers from each arm's own previous complete plan and use each incoming
student as its own reference. Use fresh common perturbations per seed, round and
reset (separate streams for calibration and training). Both arms take the same
number of useful planning passes at each reset and stop together. Abort on an
unconverged pair. Fit both with 64 full-batch Adam proposals and the original
three trial fractions per proposal. Record accepted steps, teacher costs and
checkpoint hashes. Each pair must spend identical planning, replay and fit controls.
For a comparable distance diagnostic, measure both teacher paths against the
incoming *coupled* student, including in later rounds when the arms diverge.
Report the 60 training roots per seed outside calibration separately at round 2.

**Independent read.** Freeze all checkpoints before generating the 64 Reacher
development resets 89364–89427. Every student acts alone for 50 controls.
Score the shared parent and both arms after each update on the same starts.
Recompute native return from per-control fingertip distance and squared torque.
Replay every saved action tape from the saved reset and check its state trace.
The primary contrast is round-4 coupled minus task-only return, paired by the
three training seeds. Use a two-sided 95% Student-t interval on the three
differences. A negative upper bound supports a cost of tying the teacher at this
weight, a positive lower bound supports a benefit, and an interval containing
zero is inconclusive. Also report each arm vs. the shared parent. No selection
uses the fresh returns.

**Accounting.** Each search pass costs 25,600 native controls per teacher and
each retained-plan replay costs 50 per root. Each 64-root fit costs 3,075,200.
Charge teacher-only calibration and first-fit reconstruction separately from the
matched comparison. Archived round 1 is shared. Report actual counts and elapsed
time. Local native CPU Reacher only.
