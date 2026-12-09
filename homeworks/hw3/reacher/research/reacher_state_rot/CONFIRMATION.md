# Locked four-update confirmation

This lock predates generating or scoring any confirmation reset. The engineering
checks used training resets 100000–100063 and development resets 1700–1707.
The broader 64-start archived fit improved eight-start ROT from 0.203 to 0.072
relative to the two-start fit at the same step count, geometry and normalizer.
The additional roots were existing demonstrations. Their historical generation
is outside the confirmation comparison.

- Native Reacher, 50 controls per episode, two physics steps per control. No
  GPU. No other environment, external jobs or previously sealed data.
- Independent fit/planning seeds 31, 53, 79. Respectively train on 64
  Reacher resets beginning at 41000, 42000, 43000. Reuse each training roster.
  Confirmation is 64 previously unused Reacher resets 89100–89163. Open
  them only after every checkpoint for all three seeds is written and hashed.
- State features are (two angles, two velocities times dt, one constant).
  The constant is the RMS norm of the four physical state features on the
  first shared training teacher bank. Freeze it and the actor observation
  normalizer for the lineage. Same original 256x256 MLP and bounded actor.
  Cosine ground cost, uniform all-to-all Sinkhorn, entropy 0.1, relative
  marginal tolerance 1e-4. No time, action or task reward in the fit.
- Four full updates including the shared first one. Task-only eta=0 vs
  feedback eta=1 in native episode-cost units from update two. For both arms
  re-solve every useful training start, from the arm's own last retained
  sequence. Preserve the original solver/noise schedule (K=512). Use the
  same fresh perturbation stream in paired searches, derived from training
  seed, round and reset index. No receding. Keep sampling until both arms
  meet the original final-noise plateau rule. Each extra pass still refines
  the plan and retains improvements. Renew a plateau check after material
  improvement. No fit on an unconverged solve at the 400-pass cap.
- At the first training root in each feedback round, also solve with the
  *previous* rather than the incoming student's path from that root. Use the
  same warm sequence and perturbations and stop all three together. This
  diagnostic gets no training weight. Charge its controls separately.
- Student fit uses 64 full-batch native episode-gradient steps per round
  (two development blocks of 32), Adam 3e-4, state/control central differences
  h=1e-5, and the best native mean training transport among parent, proposed
  step, quarter step and sixteenth step. Evaluate all three new candidates for
  every step. The per-fit budget is 64*50*(1 + 64*(12+3)) = 3,075,200
  native controls. The Jacobian cost includes both signs for four dynamic
  coordinates and two actuators. Save every loss and chosen fraction.
- A paired ordinary planner pass consumes 512*50 = 25,600 controls per arm
  per root. The pass count is data-dependent but equal within each pair.
  Store the pass counts and per-arm whole-path replay and standalone counts.
  Physically shared work is executed once and charged equally to both arms.
- Score the untrained student and the four frozen checkpoints alone. Use one
  common task-only independently converged teacher on the 64 scoring starts
  (RNG 70191) and the zero-action path on each for references. Do not use
  these paths for training or selection. Native score is minus the sum of
  fingertip distance and squared effort. Report both components, fraction of
  absolute actuator coordinates >=0.99, and held-out same-root state OT.
- Denote mean standalone return at update r by Rr. Working requires the
  feedback student's (Rr-Rzero)/(Rexpert-Rzero) >= 0.50 at r=3 AND r=4,
  and a strictly positive lower paired 95% bound on R4-Rinitial. Use the
  ratio of means, positive reference gap, equal weight per seed. Feedback
  earns a separate claim only if its final paired contrast against task-only
  has a positive lower bound. Intervals are two-sided Student-t across
  the three paired training-seed means (df=2). Show each seed and each
  round. Neither test is a comparison against validated KL-MDGPS. Stop after
  the locked read even if a bound crosses zero. No retention of a lucky round.
