# Supervised stationarity check

The registered Adam endpoint is preserved. Its last two blocks and its
half-rate confirmation accepted zero steps on all three training seeds. That
could be the minimum trial fraction of the optimizer. This supplement was
written from the training histories before inspecting any new teacher or
student deployment scores.

From each frozen Adam endpoint measure full-batch MSE gradients and continue
on the same final 3,200 labels with full-batch strong-Wolfe L-BFGS (history
20, initial step 1, float64 optimization). Preserve the same actor function
and frozen observation statistics. First measure the change over 32 optimizer
iterations. Continue if training RMSE improves by more than 0.0002 or 1%,
or the maximum absolute gradient exceeds 1e-8. No change to the teacher,
labels or policy inputs is permitted.

Check RMSE in blocks of 256 optimizer iterations. Follow the same absolute
and relative plateau rule as the Adam experiment, requiring three consecutive
blocks below both thresholds. An optimizer convergence flag is sufficient
only when accompanied by a maximum absolute gradient below 1e-8 or a
separate backtracking search along the negative gradient that cannot reduce
RMSE by 1e-6. Use the last weights after the stopping rule. Report the
actual training change and check the cast back to the original float32
deployment network before scoring. This measures a numerical plateau of
supervised training. The nonconvex network has no global optimality certificate.

Freeze all three endpoints before opening their fresh-roster scores. Reuse the
one independent teacher already requested on that roster. Additional native
controls are 9,600 for scoring and 9,600 for replay. The supervised optimizer
uses zero simulator controls.
