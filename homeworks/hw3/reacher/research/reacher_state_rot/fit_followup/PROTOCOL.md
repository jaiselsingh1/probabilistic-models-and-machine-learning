# Where the ROT slope breaks and where cloning stops

The previous fit scores are known. These two diagnostics use Reacher on local CPU.

## Directional derivative

Use the first and last attempted Adam directions of the stalled seed-31,
round-2 task-only fit. Recover the exact incoming actor, moments and perturbation
vectors. Compare the signed predicted derivative at each of the 64 starts with
the two-sided secant of the measured ROT loss along the identical vector. Report
start index 8, the mean excluding 8, and the starts with the largest prediction
errors. Keep start indices even for very poor predictions.

At fractions 1/64, 1/256 and 1/1024, split the discrepancy into transport
scoring on measured state displacements, the instantaneous actor response, and
the one-control plant response. Propagate all three through the same closed
loop. Check that the pieces sum to the actual error. For an anomalous start
inspect the earliest responsible transition, joint-limit activation if present,
and the native Jacobian perturbation size. Independently test float64 actor
rollouts and smaller centered differences to distinguish a local derivative
from a slope at a usable step size. Reuse the frozen checkpoints and original
teacher paths. No gradient diagnostic is used to update a policy.

## Cloning reference

Reconstruct each fourth-round clone and its Adam moments from the same four
saved banks. Continue on the fixed 3,200 round-4 labels from that seed. Keep
the original deterministic network, normalizer, full-batch action MSE and
three Adam trial fractions. There are no new training labels or training
simulations. Check training action RMSE every 256 proposals. After at least
1,024 extra proposals, require three consecutive blocks that each reduce RMSE
by under 0.0002 command units and under 1% of the block's starting RMSE.
Confirm with another 256 proposals at half the learning rate. If the
confirmation reopens progress, continue at that rate and apply the same rule.
This defines numerical training convergence at a stated resolution. Freeze the
three final checkpoints before any new deployment scores. Compare the frozen
256-step and plateau results. Select no checkpoint by deployment return.

Score one common task-only whole-episode teacher on the same previously opened
64 development resets (89500–89563). Use the existing cold full-path solve,
512 proposals, the repository's noise schedule and plateau rule, and independent
planner RNG seed 70191. Run it once per reset and replay the retained sequence
in a separate native simulator. These evaluation paths are excluded from the
fit. Score and replay each final clone acting alone for all 50 controls.
Report return, fingertip cost, torque cost and every seed's teacher-minus-clone
gap. Give a paired 95% t interval across the three training seeds conditional
on this teacher and roster. Call practical parity only if the entire interval is
within ±5% of the common teacher's mean cost.

Teacher evaluation costs 25,600 native controls per actual search pass plus
3,200 to enact the retained sequences and 3,200 to verify them. The
400-pass-per-reset limit caps the search at 655,360,000 controls. Final clone
scoring and independent replay cost 19,200 controls. Meter the gradient
diagnostic separately. Preserve Phase A, sealed starts and the training loop.
