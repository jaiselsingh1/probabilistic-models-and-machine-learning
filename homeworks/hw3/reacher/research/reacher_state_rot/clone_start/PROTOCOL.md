# Starting state-only ROT from a trained Reacher clone

The previous 64 development resets and their outcomes are known. All work uses the
local CPU. Freeze this protocol before fitting or scoring the new roster.

## Fit and derivative

For seeds 31, 53 and 79, load the final supervised checkpoint in
`raw/fit_followup/clone{seed}/supervised.npz` (Adam followed by L-BFGS). Check
its hash against its freeze receipt. Use the same 64 fourth-round task-only
planner paths on which its action labels were last fitted. Check their hashes.
Feed only the paths' post-control states to the ROT objective. Keep the raw
angles, velocity features, positive lift, entropic cosine transport, actor,
normalizer and complete 50-control horizon. Use fresh Adam moments when
switching objectives, the original learning rate 0.0003 and the original
trial fractions 1, 1/4 and 1/16. Take exactly 64 full-batch proposals.
Save steps 0, 16, 32, 48 and 64. Use the last weights, including rejected
updates, regardless of the score. No teacher re-optimization for training.

For the native one-control derivative, compute central differences at 1e-6
and 1e-7. Use the finer matrix when each entry agrees to
`1e-4 + 1e-4 * max(abs(coarse), abs(fine))`. On a discrepant transition
repeat only that transition at 1e-8 and, if necessary, 1e-9. Record all
refinements and stop that fit if no pair agrees. This checks the local branch
at the measured resolutions. Finite steps still have to lower the measured
native ROT loss. At each incoming clone independently verify its first Adam
direction on all 64 training starts. Compare the per-start adjoint on the
float64 actor to measured centered loss differences on the same float64 actor
at fractions 2⁻²⁰ and 2⁻²². Require the finer difference to agree within
`5e-5 + 0.002 * abs(prediction)` at every start. Use the original float32
actor for the actual fit and deployment.

## Frozen evaluation

Use exactly 512 fresh development reset seeds 92000–92511. Verify distinct
native states and disjointness from the three training banks and the known
earlier scoring rosters. Score each frozen actor alone using the original
64-episode batch size. For each start solve one independent task-only
whole-episode planner from zero, using the same Reacher configuration, 512
proposals per pass and the existing convergence rule. Use RNG seed derived
from [70191, reset ID] so that resuming a chunk gives the same plan. Share
that one reference across every student. Independently replay all retained
action sequences and check costs from the raw angles and controls. All new
planner paths are evaluation-only. The 64-start precedent gives an expected
1.278 billion search controls. The configured 400-pass cap costs at most
5,242,880,000 across 512 starts. Log actual passes, controls and wall time.

Primary fit contrast is final ROT minus incoming clone standalone return,
paired by reset and summarized over three training seeds (95% t interval,
conditional on this roster and planner reference). Track train and fresh
transport loss, native return, fingertip cost, squared commands, and fraction
of post-control elbow angles at or beyond the native ±3 rad bound. Record
episodes touching the limit and how much motor effort is applied there.
Report the change along the five frozen checkpoints. A fall in both training
and fresh loss alongside lower return is evidence that the local fit objective
rewards the wrong change on this distribution. A fall confined to training
leaves generalization as an explanation. A stationary fit provides little
evidence about alignment. A stable warm fit combines a changed initialization
with a corrected derivative and alone cannot attribute the result to either one.

Primary tail event for each incoming clone is planner return minus clone
return ≥10 native points. This threshold is fixed from the previously
reported 11–19 point examples. Also report ≥5 and ≥15 for sensitivity. Give
each seed's binomial Wilson 95% interval over fresh resets, mean gap on
large misses, their contribution to the overall mean, and the contribution
from every other reset. Do not count three evaluations on a common reset
as three independent starts.

Use saved traces to audit whether unwrapping the unlimited shoulder changes
the score on identical physical poses (re-express a whole reference path by
adding 2π). Measure how much actual transport mass pairs shoulder angles more
than π apart. Leave the loss unchanged for training. A winding convention and
time spent against a limit are diagnostic measurements, not causal estimates.
