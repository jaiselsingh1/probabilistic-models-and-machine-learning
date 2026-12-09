# Training-only check of the minimum proposed step

The primary fit has been frozen. The only new results inspected so far are
training results. All three incoming directional derivative checks passed.
Only 1, 0 and 3 of 64 updates (seeds 31, 53 and 79) were accepted. The local
slope at the start of seed 53 was negative even though all three trial steps
increased its native training loss. None of the 512 new evaluation returns or
losses was inspected when registering this check.

Repeat from the identical frozen input clones, targets, corrected derivatives
and 64 Adam proposals. Change one setting: extend the common candidate step
fractions from 4⁰, 4⁻¹, 4⁻² down to 4⁻⁸. Use the same native minimum-loss
acceptance rule as the primary fit. Test every fraction, then keep the best
improvement. Save weights and raw training paths at proposals 0, 16, 32, 48
and 64. Record the chosen fractions. Check that native ROT at each saved
milestone agrees with the recorded accepted loss within 3e-6. Treat a drop
below this scoring resolution as indistinguishable from zero. Stop on an
unresolved native Jacobian. Never continue past proposal 64.

Freeze all three supplemental endpoints before inspecting deployment. Use the
same already scheduled roster and planner references, without further planner
search. Report this comparison beside the original three-fraction fit. A
smaller numerical step may increase the number accepted without materially
changing either training or deployment. Use the achieved loss decrease and
closed-loop outcomes to interpret that case.
