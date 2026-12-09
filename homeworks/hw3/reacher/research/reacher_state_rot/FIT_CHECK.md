# Reacher fit diagnostic

This protocol fixes the new fits and diagnostic before scoring them. The previous
teacher-weight results are already known. This is a follow-up about the student.

- For seeds 31, 53 and 79, start action cloning from the exact saved initial actor
  and observation normalizer used by the state-only fit. Use the shared round-1
  task-only demonstrations followed by the saved η=0 demonstrations from rounds
  2–4 of the teacher-weight study. At η=0 the student has no influence on these
  searches. Both fits therefore have the same counterfactual teaching data.
- Regress the two executed commands on the 10 pre-control observations. Use
  full-batch mean squared error on the 64 × 50 examples for that round, 64 Adam
  proposals at 0.0003 and the same trial fractions 1, 1/4 and 1/16, retaining
  the best training loss including the incoming policy. Carry Adam moments
  between rounds. This matches the ROT update schedule from the common
  initialization. The standard CLI cloning option uses minibatches.
- Freeze all clone checkpoints before generating fresh Reacher development
  resets 89500–89563. Score each arm alone for all four rounds on those 64
  paired starts. Primary contrast is final clone return minus saved task-only
  ROT return. Report all three seed differences and the two-sided 95% paired
  t interval (df=2). A positive lower bound supports cloning on these banks.
  Also score the final clones on the previous development roster for comparison
  with the published ROT read. No selection from either roster.
- Reconstruct the first and last rejected directions of seed 31, round 2,
  task-only. This is the seed with no accepted follow-up steps. Rebuild the
  shared first-round Adam moments from its saved decisions, checking the final
  actor and training path exactly. Evaluate the two directions at full, quarter,
  sixteenth, and at 1/64, 1/256, 1/1024, 1/4096 and 1/16384. Also evaluate the
  negative of each of the five smaller fractions. Compare actual mean ROT with
  its predicted slope. A smaller positive step with a measurable decrease
  identifies a step-size limit on that direction. Opposite signed directional
  derivatives localize a gradient or numerical issue requiring further checks.
  A diagnostic step is never installed in a training checkpoint.
- From the archives, compare η=0 repeat searches with the same incoming plan
  and different noise, reporting the exactly equal-pass subset separately.
  Check the aggregate-budget frontier on the common six-plan calibration bank,
  with both expected and per-start spending explicit. On training and previous
  development starts decompose every moving ROT update into fingertip and
  torque costs. Check invariance to reversing the teacher's post-control states.
- Local CPU only. The new fits and search comparisons use zero teaching controls.
  Rebuilding Adam uses 2,076,800 native controls, one new gradient uses 38,400,
  and 26 diagnostic direction rollouts per training start use 83,200. Fresh
  scoring uses 76,800, independent final tape replay uses 19,200, and the
  previous development roster uses 9,600 for the final clones. Total 2,304,000
  controls. The diagnostic uses ordinary training and development starts only.
