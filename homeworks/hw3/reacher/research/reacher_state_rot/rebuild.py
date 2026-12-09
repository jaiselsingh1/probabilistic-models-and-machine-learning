"""Rebuild all tables and the one-page report from saved arrays. No simulator calls."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.gps.rot import rot_rewards, state_features

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DATA = RAW / "confirmation"
SEEDS = (31, 53, 79)
ARMS = ("task", "feedback")
N, T, K = 64, 50, 512
T_CRIT = 4.302652729749462


def capture(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def loads(path):
    return json.loads(path.read_text())


def native(x, u):
    """Independent Reacher kinematics and flat actuator accounting, per episode."""
    a = x[:, 1:, 1]
    ab = a + x[:, 1:, 2]
    tip = np.stack([0.1 * np.cos(a) + 0.11 * np.cos(ab), 0.1 * np.sin(a) + 0.11 * np.sin(ab)], -1)
    tip_cost = np.linalg.norm(tip - x[:, 1:, 3:5], axis=-1).sum(1)
    effort = (u**2).sum(axis=(1, 2))
    return np.stack([-(tip_cost + effort), tip_cost, effort, (abs(u) >= 0.99).mean((1, 2))], -1)


def features(x):
    return np.concatenate([x[:, 1:, 1:3], 0.02 * x[:, 1:, 5:7]], -1)


def cost(x, y, scale):
    return -rot_rewards(state_features(features(x), scale), state_features(features(y), scale)).sum(
        -1
    )


def interval(v):
    v = np.asarray(v)
    assert v.shape == (3,)
    m = v.mean()
    rad = T_CRIT * v.std(ddof=1) / np.sqrt(3)
    return float(m), float(m - rad), float(m + rad)


def delta_string(v):
    mean, lower, upper = interval(v)
    return f"{mean:+.3f} [{lower:+.3f}, {upper:+.3f}]"


def group(xs):
    return " / ".join(f"{x:.2f}" for x in xs)


def diagnostic():
    source = RAW / "starting_smoke"
    orig = []
    for r in (1, 2):
        raw = capture(source / f"round{r}.npz")
        vals = native(raw["eval_states"], raw["eval_actions"])
        np.testing.assert_allclose(vals[:, 0], raw["eval_returns"], rtol=0, atol=1e-12)
        orig.append(
            dict(
                training_rot=cost(raw["policy_states"], raw["trajectory_states"], None).mean(),
                eval=vals.mean(0),
            )
        )
    d = capture(RAW / "diagnostic.npz")
    s = capture(RAW / "geometry_fit.npz")
    direct = capture(RAW / "episode_development.npz")
    cover = capture(RAW / "coverage.npz")
    totals = np.zeros((10, 3), int)
    scale = float(np.sqrt(np.square(features(d["teachers"][:2])).sum(-1).mean()))
    metrics = np.stack([native(x, u) for x, u in zip(d["paths"], d["actions"])])
    ds = np.stack([[cost(x, d["teachers"], g) for x in d["paths"]] for g in [None, scale]])
    np.testing.assert_allclose(metrics, d["metrics"], atol=1e-12)
    np.testing.assert_allclose(ds, d["distances"], atol=1e-10)
    for i in range(len(d["roots"])):
        for a in range(len(metrics)):
            for b in range(a):
                tip, eff = metrics[a, i, 1:3] - metrics[b, i, 1:3]
                if abs(tip) <= 0.5 and abs(eff) >= 5:
                    totals[i, 0] += 1
                    totals[i, 1:] += (ds[:, a, i] - ds[:, b, i]) * eff < 0
    direction = d["directions"][:, :, 1] - d["directions"][:, :, 0]
    avg = direction[:, 0, 2:].mean(1)
    sig = np.sum(avg[:, 0] * avg[:, 1] > 0)
    assert np.array_equal(totals, loads(RAW / "diagnostic.json")["pair_counts"])
    # Recalculate the direction test's *actual* OT changes directly from shifted native paths.
    for j in range(len(avg)):
        for sign in range(2):
            np.testing.assert_allclose(
                d["directions"][j, 0, sign, :, 1],
                -cost(d["direction_paths"][j, 0, sign], d["teachers"], None),
            )
    geometry_cost = np.array(
        [[cost(x, d["teachers"], g) for x in paths] for g, paths in zip([None, scale], s["paths"])]
    )
    direct_cost = np.array([cost(x, d["teachers"], scale) for x in direct["paths"]])
    coverage_cost = np.array([cost(x, d["teachers"][2:], scale) for x in cover["paths"]])
    np.testing.assert_array_equal(cover["teacher_paths"][:2], d["teachers"][:2])
    for measured, saved in [
        (geometry_cost, s["loss"]),
        (direct_cost, direct["loss"]),
        (coverage_cost, cover["loss"]),
    ]:
        np.testing.assert_allclose(measured, saved, atol=1e-10)
    return (
        orig,
        totals[2:].sum(0),
        sig,
        geometry_cost[1, :, :2].mean(1),
        direct_cost[:, :2].mean(1),
        direct_cost[-1, 2:].mean(),
        coverage_cost[-1].mean(),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def rebuild(output_dir=HERE):
    start, eligible, sign, td, direct, narrow, broad = diagnostic()
    reference = capture(DATA / "reference.npz")
    score_log = loads(DATA / "scoring.json")
    heldout = {state.tobytes() for state in reference["roots"]}
    assert len(heldout) == N
    np.testing.assert_array_equal(reference["teacher"][:, 0], reference["roots"])
    np.testing.assert_array_equal(reference["zero"][:, 0], reference["roots"])
    assert not np.count_nonzero(reference["zero_actions"])
    seen_training = set()
    rexp = native(reference["teacher"], reference["teacher_actions"])[:, 0].mean()
    rzero = native(reference["zero"], reference["zero_actions"])[:, 0].mean()
    denom = rexp - rzero
    if denom <= 0:
        raise ValueError("undefined positive teacher gap")
    assert score_log["teacher_controls"] == int(reference["passes"].sum()) * K * T + N * T
    ref_controls = score_log["teacher_controls"] + score_log["zero_controls"]
    eval_ctrl = sum(v["controls"] + v["replay_controls"] for v in score_log["entries"].values())
    assert ref_controls + eval_ctrl == score_log["controls"]
    rows = []
    by = {}
    fb_cases = []
    unique_train = 0
    train_wall = 0
    extra_cf = 0
    for seed in SEEDS:
        f = DATA / f"seed{seed}"
        lg = loads(f / "train_ledger.json")
        st = lg["stages"]
        hashes = loads(f / "train_hashes.json")
        assert all(
            hashlib.sha256((f / name).read_bytes()).hexdigest() == h for name, h in hashes.items()
        )
        assert sum(v[0] for v in st.values()) == lg["controls"]
        unique_train += lg["controls"]
        train_wall += lg["wall"]
        extra_cf += sum(v[0] for k, v in st.items() if k.startswith("oldref/"))
        shared = capture(f / "shared1.npz")
        scale = np.sqrt(np.square(features(shared["teacher"])).sum(-1).mean())
        assert np.isclose(scale, lg["scale"])
        initial = capture(f / "initial.npz")
        train_roots = initial["states"][:, 0]
        keys = {state.tobytes() for state in train_roots}
        assert len(keys) == N and not keys.intersection(heldout | seen_training)
        seen_training.update(keys)
        for arm in ARMS:
            cur_train = cur_score = cur_check = 0
            wt = we = wc = 0.0
            prev = initial["states"]
            prev_actor = capture(f / "actor_initial.npz")
            for r in range(5):
                key = "initial" if not r else "shared1" if r == 1 else f"{arm}{r}"
                ev = capture(f / f"eval_{key}.npz")
                e = score_log["entries"][f"{seed}/{key}"]
                assert (
                    e["controls"] == N * T
                    and e["replay_controls"] == 2 * N * T
                    and e["actor_exact"]
                )
                np.testing.assert_array_equal(ev["states"][:, 0], reference["roots"])
                native_score, tip, eff, sat = native(ev["states"], ev["actions"]).mean(0)
                rot = cost(ev["states"], reference["teacher"], scale).mean()
                k_arm = "shared" if r <= 1 else arm
                stages = [v for k, v in st.items() if k.startswith(f"{k_arm}/{r}/")]
                stage_controls = sum(v[0] for v in stages)
                cur_train += stage_controls
                wt += sum(v[1] for v in stages)
                cur_score += e["controls"]
                cur_check += e["replay_controls"]
                we += e["seconds"]
                wc += e["replay_seconds"]
                teacher_return = fit0 = fit1 = cmd = pathdelta = None
                steps = accepted = unchanged = oldref_rms = None
                if r == 0:
                    assert stage_controls == N * T
                else:
                    q = shared if r == 1 else capture(f / f"{arm}{r}.npz")
                    np.testing.assert_array_equal(q["teacher"][:, 0], train_roots)
                    np.testing.assert_array_equal(q["states"][:, 0], train_roots)
                    assert q["passes"].shape == (N,) and np.max(q["passes"]) <= 400
                    assert stage_controls == int(q["passes"].sum()) * K * T + N * T + N * T * (
                        1 + 64 * 15
                    )
                    teacher = native(q["teacher"], q["teacher_actions"])[:, 0]
                    teacher_return = teacher.mean()
                    d0 = cost(prev, q["teacher"], scale)
                    d1 = cost(q["states"], q["teacher"], scale)
                    fit0 = d0.mean()
                    fit1 = d1.mean()
                    expected = -teacher + (d0 if r > 1 and arm == "feedback" else 0.0)
                    np.testing.assert_allclose(expected, q["model_score"], rtol=5e-5, atol=3e-5)
                    np.testing.assert_allclose(
                        [fit0, fit1], [q["history"][0, 0], q["history"][-1, -2]], atol=5e-6
                    )
                    assert np.all(q["history"][:, -2] <= q["history"][:, 0] + 1e-12)
                    steps = len(q["history"])
                    accepted = int(np.count_nonzero(q["history"][:, -1]))
                    actor = capture(f / f"actor_{key}.npz")
                    unchanged = int(all(np.array_equal(prev_actor[k], actor[k]) for k in actor))
                    if accepted == 0:
                        assert unchanged
                        assert np.all(q["history"][:, 1:4] >= q["history"][:, :1])
                    prev_actor = actor
                    prev = q["states"]
                    if r > 1 and arm == "feedback":
                        matched = capture(f / f"task{r}.npz")
                        np.testing.assert_array_equal(matched["passes"], q["passes"])
                        cf = capture(f / f"oldref{r}.npz")
                        cmd = float(
                            np.sqrt(np.square(q["teacher_actions"][:1] - cf["old_actions"]).mean())
                        )
                        pathdelta = float(
                            np.sqrt(
                                np.square(
                                    features(q["teacher"][:1]) - features(cf["old_teacher"])
                                ).mean()
                            )
                        )
                        oldref_rms = float(
                            np.sqrt(
                                np.square(
                                    features(cf["new_reference"]) - features(cf["old_reference"])
                                ).mean()
                            )
                        )
                        fb_cases.append([seed, r, cmd, pathdelta, oldref_rms])
                row = dict(
                    seed=seed,
                    round=r,
                    arm=arm,
                    standalone_return=native_score,
                    tip_cost=tip,
                    effort=eff,
                    saturated_fraction=sat,
                    heldout_rot=rot,
                    gap_closed=(native_score - rzero) / denom,
                    teacher_train_return=teacher_return,
                    train_rot_before=fit0,
                    train_rot_after=fit1,
                    fit_steps=steps,
                    accepted_fit_steps=accepted,
                    checkpoint_unchanged=unchanged,
                    old_reference_command_rms=cmd,
                    old_reference_path_rms=pathdelta,
                    incoming_reference_change_rms=oldref_rms,
                    cumulative_training_controls=cur_train,
                    cumulative_scoring_controls=cur_score,
                    cumulative_replay_controls=cur_check,
                    all_including_common_reference=cur_train + cur_score + cur_check + ref_controls,
                    cumulative_training_stage_seconds=wt,
                    cumulative_eval_seconds=we,
                    cumulative_replay_seconds=wc,
                )
                rows.append(row)
                by[seed, r, arm] = row
        for r in range(5):
            assert (
                by[seed, r, "feedback"]["cumulative_training_controls"]
                == by[seed, r, "task"]["cumulative_training_controls"]
            )
    write_csv(output_dir / "TABLE.csv", rows)
    arm = np.array([[by[s, r, "feedback"]["standalone_return"] for r in range(5)] for s in SEEDS])
    ctrl = np.array([[by[s, r, "task"]["standalone_return"] for r in range(5)] for s in SEEDS])
    ga = (arm.mean(0) - rzero) / denom
    vsinitial = arm[:, -1] - arm[:, 0]
    vscontrol = arm[:, -1] - ctrl[:, -1]
    passes = bool(min(ga[-2:]) >= 0.5 and interval(vsinitial)[1] > 0)
    _, lower, upper = interval(vscontrol)
    feedback_verdict = (
        "improved standalone return"
        if lower > 0
        else "reduced standalone return"
        if upper < 0
        else "had an inconclusive effect on standalone return"
    )
    diag_ctrl = sum(
        loads(RAW / f"{s}.json")[k]
        for s, k in [
            ("diagnostic", "total_controls"),
            ("geometry_fit", "controls"),
            ("episode_development", "controls"),
            ("coverage", "controls"),
        ]
    )
    diag_wall = sum(
        loads(RAW / f"{s}.json")["seconds"]
        for s in ["diagnostic", "geometry_fit", "episode_development", "coverage"]
    )
    cases = np.array(fb_cases)
    changed = int((cases[:, 2] > 1e-9).sum())
    new_refs = int((cases[:, 4] > 1e-9).sum())
    assert not np.any((cases[:, 2] > 1e-9) & (cases[:, 4] <= 1e-9))
    late = [row for row in rows if row["round"] >= 3]
    late_accepted = sum(row["accepted_fit_steps"] for row in late)
    late_trials = sum(row["fit_steps"] for row in late)
    same_checkpoints = sum(row["checkpoint_unchanged"] for row in late)
    final = [by[s, 4, "feedback"] for s in SEEDS]
    task_final = [by[s, 4, "task"] for s in SEEDS]

    def mean_field(records, key):
        return np.mean([row[key] for row in records])

    text = [
        "# Native Reacher morning report",
        "",
        f"**The student {'passed' if passes else 'missed'} the competence gate. Feeding it back {feedback_verdict}.** "
        f"On 64 fresh resets the final feedback student returned {arm[:, -1].mean():.3f}, a gain of {delta_string(vsinitial)} over initialization "
        f"and {delta_string(vscontrol)} over a task-only teacher re-solved at equal controls. Intervals are paired 95% t bounds across three training seeds.",
        "",
        f"Zero action returned {rzero:.3f}, the independent teacher {rexp:.3f}, and the shared first fit {arm[:, 1].mean():.3f}. "
        f"The feedback student closed {100 * ga[-2]:.1f}% and {100 * ga[-1]:.1f}% of the zero-action-to-teacher gap in rounds 3 and 4. The gate required ≥50% in both.",
        "",
        "| Training seed | Initial | Shared 1 | Task-only 2 / 3 / 4 | Feedback 2 / 3 / 4 | Final feedback − task | Training controls per arm | Timed training s, task / feedback |",
        "|---|---:|---:|---|---|---:|---:|---|",
    ]
    for i, seed in enumerate(SEEDS):
        a, b = by[seed, 4, "task"], by[seed, 4, "feedback"]
        text.append(
            f"| {seed} | {arm[i, 0]:.2f} | {arm[i, 1]:.2f} | {group(ctrl[i, 2:])} | {group(arm[i, 2:])} | {vscontrol[i]:+.3f} | {b['cumulative_training_controls']:,} | {a['cumulative_training_stage_seconds']:.1f} / {b['cumulative_training_stage_seconds']:.1f} |"
        )
    text += [
        "",
        f"**Mechanism.** The original fit improved training ROT {start[0]['training_rot']:.3f} → {start[1]['training_rot']:.3f} as held-out effort rose {start[0]['eval'][2]:.2f} → {start[1]['eval'][2]:.2f}/100. "
        f"Preserving state magnitude cut high-effort preferences from {eligible[1]}/{eligible[0]} to {eligible[2]}/{eligible[0]} among paths of similar fingertip accuracy. "
        f"The original critic got {sign}/6 development directions right. On the changed geometry TD3 raised training loss {td[0]:.3f} → {td[2]:.3f}. "
        f"Direct episode differentiation reduced it to {direct[2]:.3f}. Increasing training coverage from 2 to 64 resets lowered development ROT {narrow:.3f} → {broad:.3f}.",
        "",
        f"**Where the loop stopped.** Substituting the previous student changed the teacher on {changed}/{len(cases)} prescribed solves ({changed}/{new_refs} with a changed reference path). "
        f"Final training teacher returns were {mean_field(task_final, 'teacher_train_return'):.3f} task-only and {mean_field(final, 'teacher_train_return'):.3f} feedback. "
        f"Rounds 3–4 accepted {late_accepted}/{late_trials} optimizer steps across both arms, each tried at three sizes. "
        f"{same_checkpoints}/{len(late)} checkpoints retained their incoming weights. This establishes a stall for the tested update.",
        "",
        f"**Deployment.** Final feedback / task-only return was {arm[:, -1].mean():.3f} / {ctrl[:, -1].mean():.3f}. "
        f"Fingertip cost was {mean_field(final, 'tip_cost'):.3f} / {mean_field(task_final, 'tip_cost'):.3f}, effort {mean_field(final, 'effort'):.3f} / {mean_field(task_final, 'effort'):.3f}.",
        "",
        f"**Budget.** Development used {diag_ctrl:,} controls ({diag_wall:.1f} s), training {unique_train:,} ({train_wall:.1f} s, including {extra_cf:,} old-reference controls), and scoring, references and replays {score_log['controls']:,} ({score_log['wall']:.1f} s). "
        f"Total {diag_ctrl + unique_train + score_log['controls']:,} native controls in {diag_wall + train_wall + score_log['wall']:.1f} s on local CPU. Shared work counts once physically and equally in each arm. Historical generation and software tests are excluded.",
        "",
        "Checkpoint replay reproduced every scored state and command bit for bit. Open-loop tape replays passed their numerical tolerance. This experiment does not establish superiority to KL-MDGPS.",
        "",
        "Run `uv run --locked python -m research.reacher_state_rot.rebuild` to rebuild this report and `TABLE.csv` from committed arrays without simulation.",
    ]
    (output_dir / "MORNING_REPORT.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    rebuild()
