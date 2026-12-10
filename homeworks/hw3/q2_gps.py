"""HW3. Rebuild the estimates, diagnostic checks and figures for both questions.

The measurements in results/ come from earlier runs. This calculation does not
require a simulator, a policy checkpoint, or access to the training machine.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
from reacher.src.gps.rot import ENTROPY, _directions, rot_rewards, state_features, transport_plan

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
FIGURES = ROOT / "figures"
SEEDS = (31, 53, 79)
T_CUTOFF = 4.302652729749462  # 97.5th percentile, two degrees of freedom.


def fingertip(x):
    """Position in meters for an arbitrary batch of saved states."""
    shoulder = x[..., 1]
    forearm = shoulder + x[..., 2]
    return np.stack(
        [
            0.10 * np.cos(shoulder) + 0.11 * np.cos(forearm),
            0.10 * np.sin(shoulder) + 0.11 * np.sin(forearm),
        ],
        axis=-1,
    )


def native(x, u):
    """Per-episode return, summed fingertip distances and squared commands."""
    tip = fingertip(x[:, 1:])
    distance = np.linalg.norm(tip - x[:, 1:, 3:5], axis=-1).sum(axis=1)
    effort = (u**2).sum(axis=(1, 2))
    return np.stack([-(distance + effort), distance, effort], axis=1)


def features(path, scale):
    """Use the same post-control angles and scaled velocities for D and F."""
    z = np.concatenate([path[:, 1:, 1:3], 0.02 * path[:, 1:, 5:7]], axis=-1)
    return state_features(z, scale)


def cost(x, y, scale):
    return -rot_rewards(features(x, scale), features(y, scale)).sum(axis=1)


def entropic(x, y, scale):
    """Per-path optimum F of <C, G> + ENTROPY * KL(G | uniform product), solved tightly."""

    def softmin(values, axis):
        low = values.min(axis=axis, keepdims=True)
        mass = np.exp(-(values - low) / ENTROPY).mean(axis=axis, keepdims=True)
        return (low - ENTROPY * np.log(mass)).squeeze(axis)

    left = _directions(features(x, scale))
    right = _directions(features(y, scale))
    c = np.clip(1 - left @ right.swapaxes(-1, -2), 0, 2)
    batch, n, m = c.shape
    f = np.zeros((batch, n))
    g = np.zeros((batch, m))
    for _ in range(10_000):
        f_new = softmin(c - g[:, None, :], 2)
        g_new = softmin(c - f_new[:, :, None], 1)
        change = max(np.abs(f_new - f).max(), np.abs(g_new - g).max())
        f, g = f_new, g_new
        if change < 1e-13:
            break
    else:
        raise RuntimeError("Sinkhorn potentials did not converge")
    # Check both uniform marginals and the primal cost against the dual value.
    log_ratio = (f[:, :, None] + g[:, None, :] - c) / ENTROPY
    plan = np.exp(log_ratio) / (n * m)
    np.testing.assert_allclose(plan.sum(axis=2), 1 / n, rtol=1e-10)
    np.testing.assert_allclose(plan.sum(axis=1), 1 / m, rtol=1e-10)
    primal = (plan * (c + ENTROPY * log_ratio)).sum(axis=(1, 2))
    dual = f.mean(axis=1) + g.mean(axis=1)
    np.testing.assert_allclose(primal, dual, rtol=0, atol=1e-11)
    return dual


def sinkhorn_divergence(x, y, scale):
    return entropic(x, y, scale) - entropic(x, x, scale) / 2 - entropic(y, y, scale) / 2


def interval(differences):
    assert differences.shape == (len(SEEDS),)
    center = differences.mean()
    half = T_CUTOFF * differences.std(ddof=1) / np.sqrt(len(SEEDS))
    return center, center - half, center + half


def read_npz(name):
    with np.load(DATA / name, allow_pickle=False) as archive:
        return dict(archive)


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def pilot_measurements():
    walker = read_csv("walker.csv")
    savings = []
    for seed in ("3", "4", "5"):
        crossing = {}
        for planner in ("blend", "plain"):
            crossing[planner] = min(
                int(r["controls"])
                for r in walker
                if r["seed"] == seed and r["planner"] == planner and float(r["return"]) >= 800
            )
        saving = 1 - crossing["blend"] / crossing["plain"]
        savings.append(saving)
        print(f"Walker seed {seed}: first 800 crossing {crossing}, {saving:.2%} saved")
    push = read_npz("push_t.npz")
    rescued = push["planner_finish_step"] > 0
    kept = rescued & (push["fit_finish_step"] > 0)
    print(
        f"Push-T: {rescued.sum()}/{rescued.size} rescues, {kept.sum()} kept. "
        f"Standalone {push['incumbent'].mean():.6f} -> {push['continuation'].mean():.6f}"
    )
    assert not (push["old_finish_step"] > 0).any()
    peg = read_csv("blind_peg.csv")
    areas = {}
    for arm in ("kl", "state"):
        counts = []
        for r in range(4):
            rows = [a for a in peg if a["teacher"] == arm and int(a["update"]) == r]
            assert len(rows) == 12
            ok = [float(a["distance_m"]) < 0.06 for a in rows]
            assert all(int(i) == int(a["success"]) for i, a in zip(ok, rows, strict=True))
            counts.append(sum(ok))
        # The four checkpoints span three equal training budgets, with 12 tests each.
        auc = (counts[0] / 2 + sum(counts[1:-1]) + counts[-1] / 2) / (12 * (len(counts) - 1))
        areas[arm] = auc
        print(f"Blind Peg {arm}: {counts} out of 12. Normalized area {auc:.2%}")
    return {
        "walkerSavings": f"{savings[0]:.0%}, {savings[1]:.0%} and {savings[2]:.0%}".replace(
            "%", r"\%"
        ),
        "recovered": str(rescued.sum()),
        "retained": str(kept.sum()),
        "pegKL": f"{100 * areas['kl']:.1f}",
        "pegOT": f"{100 * areas['state']:.1f}",
    }


def summary(arrays, label):
    values = native(arrays[label + "_x"], arrays[label + "_u"])
    return values.mean(axis=0)


def output_contrasts(seeds):
    comparisons = [
        (r"State fit, $\eta=1$ vs.\ $0$", "fixed_feedback4", "fixed_task4"),
        (r"State fit, $\eta=4$ vs.\ $0$", "tuned_feedback", "tuned_task"),
        ("Action fit vs.\\ state fit", "clone4", "rot4"),
    ]
    print("Fourth-round returns, paired differences and two-sided 95% t intervals")
    rows = []
    macros = {}
    for name, left, right in comparisons:
        for z in seeds:
            np.testing.assert_array_equal(z[left + "_x"][:, 0], z[right + "_x"][:, 0])
            np.testing.assert_array_equal(z[left + "_x"][:, 0], seeds[0][left + "_x"][:, 0])
        a = np.array([summary(z, left)[0] for z in seeds])
        b = np.array([summary(z, right)[0] for z in seeds])
        delta, lo, hi = interval(a - b)
        print(left, right, a.mean(), b.mean(), a - b, (delta, lo, hi))
        if left == "clone4":
            macros = {
                "cloneCost": f"{-a.mean():.2f}",
                "rotCost": f"{-b.mean():.2f}",
                "cloneAdvantage": f"{delta:.2f}",
                "cloneSeeds": ", ".join(f"{x:+.2f}" for x in a - b),
            }
        cells = [f"{a.mean():.2f}", f"{b.mean():.2f}", f"{delta:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]"]
        rows.append(name + " & " + " & ".join("$" + t + "$" for t in cells) + r" \\")
    (FIGURES / "q2_table.tex").write_text("\n".join(rows) + "\n")
    return macros


def teacher_checks(seeds, refs):
    base, expert = (summary(refs, k)[0] for k in ("zero", "fixed_teacher"))
    ratios = []
    for r in (3, 4):
        score = np.mean([summary(z, f"fixed_feedback{r}")[0] for z in seeds])
        ratios.append((score - base) / (expert - base))
        print(
            f"Round {r}: zero {base:.4f}, planner {expert:.4f}, "
            f"feedback {score:.4f}, gap closed {(score - base) / (expert - base):.2%}"
        )
    accepted = sum(
        np.count_nonzero(z[f"fixed_{arm}{r}_steps"])
        for arm in ("feedback", "task")
        for r in (3, 4)
        for z in seeds
    )
    print("Accepted steps, both arms, rounds 3 and 4:", accepted)
    assert accepted == 0
    np.testing.assert_allclose(ratios[0], ratios[1])
    task_costs, state_costs = [], []
    for z in seeds:
        np.testing.assert_array_equal(z["eta"], [0, 4])
        task_costs.append(
            [
                -native(x, u)[:, 0].mean()
                for x, u in zip(z["teacher2_x"], z["teacher2_u"], strict=True)
            ]
        )
        state_costs.append(
            [cost(z["reference2"], x, float(z["scale"])).mean() for x in z["teacher2_x"]]
        )
    costs = np.mean(task_costs, axis=0)
    state = np.mean(state_costs, axis=0)
    print(f"Teacher J {costs}, change {costs[1] / costs[0] - 1:+.3%}")
    print(f"Teacher D {state}, change {state[1] / state[0] - 1:+.3%}")
    grid = seeds[0]["cal_weights"]
    c = np.stack([z["cal_costs"].mean(0) for z in seeds])
    d = np.stack([z["cal_gaps"].mean(0) for z in seeds])
    valid = np.all((c <= 1.05 * c[:, :1]) & (d < d[:, :1]), axis=0)
    reduction = np.median(1 - d / d[:, :1], axis=0)
    assert valid.any()
    selected = np.argmax(np.where(valid, reduction, -np.inf))
    for z in seeds:
        np.testing.assert_array_equal(grid, z["cal_weights"])
        assert grid[selected] == z["eta"][1]
    print("Training grid", grid, "selected", grid[selected])
    weights = read_npz("weights.npz")
    print(
        "Recorded passes",
        len(weights["seed"]),
        "median mass moved",
        np.median(weights["tv_0_to_4"]),
    )

    changes = np.max(c / c[:, :1] - 1, axis=0)
    return (grid, 100 * reduction, 100 * changes), {
        "gapClosed": f"{100 * ratios[0]:.1f}",
        "etaSelected": f"{grid[selected]:g}",
        "calReduction": f"{100 * reduction[selected]:.2f}",
        "calFail": f"{100 * changes[grid == 16].item():.2f}",
        "taskChange": f"{100 * (costs[1] / costs[0] - 1):.2f}",
        "distanceReduction": f"{100 * (1 - state[1] / state[0]):.2f}",
        "passCount": f"{len(weights['seed']):,}".replace(",", "{,}"),
        "massMoved": f"{100 * np.median(weights['tv_0_to_4']):.1f}",
        "acceptedSteps": str(accepted),
    }


def slope_check():
    probe = read_npz("limit_precision.npz")
    rk = json.loads((DATA / "rk_stages.json").read_text())
    assert probe["root"] == rk["root"] and probe["control"] == rk["control"]
    nominal, plus, minus, fine_plus, fine_minus = rk["stages"][:5]
    crossed = np.flatnonzero(np.array(plus["active"]) != minus["active"])
    assert crossed.size == 1 and fine_plus["active"] == fine_minus["active"] == nominal["active"]
    margin = 3.0 - abs(nominal["angles"][crossed.item()])
    print("Elbow at reset index", rk["root"], "control", rk["control"], "margin (rad)", margin)
    original = probe["predicted"][0, 0, 0]
    corrected = probe["replaced"][0, 1, 0]
    finest = np.flatnonzero(probe["fractions"] == 2.0**-20).item()
    measured = probe["fp64_tight"][0, finest]
    slopes = [r for r in read_csv("directional_derivatives.csv") if r["direction"] == "first"]
    for key, values in (
        ("original_slope", original),
        ("change_only_index56_control16", corrected),
        ("fp64_tight_measured_at_2pow_minus20", measured),
    ):
        np.testing.assert_allclose(values, [float(r[key]) for r in slopes], atol=1e-6)
        print("Mean directional derivative", key, values.mean())
    assert original.mean() < 0 < corrected.mean()
    np.testing.assert_allclose(corrected.mean(), measured.mean(), atol=1e-6)
    return {"oldSlope": f"{original.mean():+.5f}", "newSlope": f"{corrected.mean():+.5f}"}


def projection_checks(seeds, refs):
    for label in ("clone4", "rot4"):
        print(
            label,
            "return, summed tip distance and squared commands",
            np.mean([summary(z, label) for z in seeds], axis=0),
        )
    print("Planner reference on the 512 fresh starts", summary(refs, "fine_teacher"))
    for z in seeds:
        for key in ("fine0_x", "fine64_x"):
            np.testing.assert_array_equal(z[key][:, 0], refs["fine_teacher_x"][:, 0])
    # Rescore both saved checkpoints on each corresponding training start.
    training, self_cost, divergence = [], [], []
    for z in seeds:
        scale = float(z["scale"])
        planner = z["demonstrations"]
        fits = z["fine_training"]
        for path in fits:
            np.testing.assert_array_equal(path[:, 0], planner[:, 0])
        self_cost.append(cost(planner, planner, scale))
        training.append([cost(path, planner, scale) for path in fits])
        divergence.append([sinkhorn_divergence(planner, path, scale) for path in fits])
    self_cost = np.array(self_cost)
    training = np.array(training)
    divergence = np.array(divergence)
    assert np.all(divergence >= -1e-10)
    below = np.count_nonzero(training[:, 1] < self_cost)
    own = self_cost.mean()
    training = training.mean(axis=2)
    divergence = divergence.mean(axis=2)
    before = np.array([summary(z, "fine0") for z in seeds])
    after = np.array([summary(z, "fine64") for z in seeds])
    print("Training distance before/after", training.mean(0))
    print("Fresh return, tip cost, effort before/after", before.mean(0), after.mean(0))
    print("Paired return change and interval", interval((after - before)[:, 0]))
    # Each state has mass 1/2 in the two-state self-comparison.
    for d in (0.02, 0.1, 0.5, 1.0):
        distances = np.array([[0.0, d], [d, 0.0]])
        actual = np.sum(transport_plan(distances) * distances)
        np.testing.assert_allclose(actual, d / (1 + np.exp(d / ENTROPY)), atol=1e-12)
    exact = json.loads((DATA / "self_projection.json").read_text())["rows"]
    for row in exact:
        err = np.max(np.abs(np.array(row["predicted"])[None, :, None] - row["fd"]))
        print(
            "Exact-copy test",
            row["seed"],
            "command RMS",
            row["action_rms_change"],
            "largest smooth-rollout derivative error",
            err,
        )
        assert err < 1e-6 and row["min_internal_margin_rad"] > 0

    diff, lo, hi = interval((after - before)[:, 0])
    # Compare deployed student commands. The two planners can still differ.
    for z in seeds:
        for r in (3, 4):
            np.testing.assert_array_equal(z["rot2_u"], z[f"rot{r}_u"])
    np.testing.assert_array_equal(seeds[0]["rot1_u"], seeds[0]["rot4_u"])
    assert not np.array_equal(*seeds[0]["teacher2_u"])
    for a, b in (("fixed_feedback4", "fixed_task4"), ("tuned_feedback", "tuned_task")):
        np.testing.assert_array_equal(seeds[0][a + "_u"], seeds[0][b + "_u"])
    plans = refs["matched_teacher_x"]

    def last_cm(x):
        return 100 * np.linalg.norm(fingertip(x[:, -1]) - x[:, -1, 3:5], axis=-1).mean()

    held_out = {
        key: (
            np.mean([cost(plans, z[key + "_x"], float(z["scale"])).mean() for z in seeds]),
            np.mean([last_cm(z[key + "_x"]) for z in seeds]),
        )
        for key in ("clone4", "rot4")
    }
    print("Sinkhorn divergence before/after, by seed", divergence, "mean", divergence.mean(0))
    print("Fitted paths below the planner's own cost:", below, "of", self_cost.size)
    print(
        "Converged copies and planner on 512 starts",
        before[:, 0].mean(),
        summary(refs, "fine_teacher")[0],
    )
    print("Held-out D to the planner's paths and final distance (cm)", held_out)
    print("Planner paths matched with themselves on training starts", own)
    return {
        "plannerCost": f"{-summary(refs, 'matched_teacher')[0]:.2f}",
        "cloneHeldD": f"{held_out['clone4'][0]:.3f}",
        "rotHeldD": f"{held_out['rot4'][0]:.3f}",
        "cloneFinal": f"{held_out['clone4'][1]:.1f}",
        "rotFinal": f"{held_out['rot4'][1]:.1f}",
        "selfD": f"{own:.4f}",
        "sinkBefore": f"{divergence[:, 0].mean():.5f}",
        "sinkAfter": f"{divergence[:, 1].mean():.5f}",
        "sinkRose": str(np.count_nonzero(divergence[:, 1] > divergence[:, 0])),
        "belowSelf": str(below),
        "fitCount": str(self_cost.size),
        "convergedCost": f"{-before[:, 0].mean():.2f}",
        "convergedPlanner": f"{-summary(refs, 'fine_teacher')[0]:.2f}",
        "distInShort": f"{training[:, 0].mean():.4f}",
        "distOutShort": f"{training[:, 1].mean():.4f}",
        "selfMoved": str(sum(row["action_rms_change"] > 0 for row in exact)),
        "distIn": f"{training[:, 0].mean():.5f}",
        "distOut": f"{training[:, 1].mean():.5f}",
        "tipSaving": f"{(before - after)[:, 1].mean():.3f}",
        "effortAdded": f"{(after - before)[:, 2].mean():.3f}",
        "warmChange": f"{diff:+.3f}",
        "warmCI": f"[{lo:+.3f},{hi:+.3f}]",
    }


def first_reach(plt, seed, refs):
    """The first evaluation episode for the first training seed, fixed by index."""
    paths = [
        (refs, "matched_teacher", "Planner", "#222222", "-"),
        (seed, "clone4", "Copy actions", "#166a9b", "--"),
        (seed, "rot4", "Match states", "#bc4c19", "-."),
    ]
    initial = refs["matched_teacher_x"][0, 0]
    goal = initial[3:5] * 100
    fig, (xy, error) = plt.subplots(1, 2, figsize=(6.6, 3.08), layout="constrained")
    numbers = {}
    for data, key, label, color, style in paths:
        x, u = data[key + "_x"][:1], data[key + "_u"][:1]
        np.testing.assert_array_equal(initial, x[0, 0])
        p = 100 * fingertip(x[0])
        distances = np.linalg.norm(p - goal, axis=1)
        xy.plot(*p.T, color=color, ls=style, lw=1.55)
        for t in (10, 20):
            xy.plot(*p[t], marker="o", ms=3.3, color=color)
        error.plot(np.arange(len(p)), distances, color=color, ls=style, lw=1.55, label=label)
        values = native(x, u)[0]
        np.testing.assert_allclose(values[1], distances[1:].sum() / 100.0)
        print("First reach", label, "final distance (cm), cost", distances[-1], -values[0])
        if data is seed:
            method = "clone" if key == "clone4" else "rot"
            numbers[method + "End"] = f"{distances[-1]:.2f}"
            numbers[method + "Example"] = f"{-values[0]:.2f}"
    start = 100 * fingertip(initial)
    xy.scatter(*start, c="#222222", s=20, zorder=4)
    xy.annotate("Start", start, xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=9)
    xy.scatter(*goal, facecolor="white", edgecolor="#222222", marker="o", s=35, zorder=5)
    xy.scatter(*goal, c="#222222", s=5, zorder=6)
    xy.annotate(
        "Target", goal, xytext=(-8, -12), textcoords="offset points", ha="center", fontsize=9
    )
    xy.set(
        xlim=(-10, 23), ylim=(-18.0, 8), xlabel=r"Fingertip $x$ (cm)", ylabel=r"Fingertip $y$ (cm)"
    )
    xy.set_aspect("equal", adjustable="box")
    error.set_box_aspect(26 / 33)
    error.set(xlim=(0, 50), ylim=(0, 28), xlabel="Control step", ylabel="Distance to target (cm)")
    error.legend(loc="upper right", fontsize=8.4, frameon=False)
    fig.savefig(FIGURES / "q1_reach.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return numbers


def plot(seeds, refs, calibration):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.4, 1.95), layout="constrained")
    blue, rust, black = "#166a9b", "#bc4c19", "#222222"
    weights, reduction, changes = calibration
    ticks = np.arange(len(weights))
    left.axhline(5, ls=":", color=black, lw=1)
    left.plot(ticks, reduction, "o-", color=blue, lw=1.6, ms=4, label=r"Median reduction in $D$")
    left.plot(ticks, changes, "s--", color=rust, lw=1.4, ms=3.8, label=r"Largest increase in $S$")
    left.set(
        xticks=ticks,
        xticklabels=[f"{v:g}" for v in weights],
        xlabel=r"Planner weight $\eta$",
        ylabel=r"Change from $\eta=0$ (%)",
        ylim=(-2, 37),
    )
    left.legend(loc="upper left", frameon=False, fontsize=8.2, borderaxespad=0.3)

    planner = native(refs["matched_teacher_x"], refs["matched_teacher_u"])[:, 0].mean()
    right.axhline(planner, color=black, lw=1.25, ls=":", label="Planner")
    for key, label, color, fmt in (
        ("clone", "Copy actions", blue, "o-"),
        ("rot", "Match states", rust, "s--"),
    ):
        returns = []
        for r in range(1, 5):
            label_key = key + str(r)
            for z in seeds:
                np.testing.assert_array_equal(
                    z[label_key + "_x"][:, 0], refs["matched_teacher_x"][:, 0]
                )
            returns.append(np.mean([summary(z, label_key)[0] for z in seeds]))
        print(key, "mean returns", np.round(returns, 4))
        right.plot(range(1, 5), returns, fmt, color=color, ms=4, lw=1.6, label=label)
    right.set(
        xlabel="Training round",
        ylabel="Mean return",
        xticks=[1, 2, 3, 4],
        ylim=(-10, -2.65),
        yticks=[-10, -8, -6, -4],
    )
    right.legend(
        loc="center right",
        frameon=False,
        fontsize=8.2,
        borderaxespad=0.4,
        bbox_to_anchor=(1.0, 0.33),
    )
    fig.savefig(FIGURES / "q2_reacher.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return first_reach(plt, seeds[0], refs)


def main():
    FIGURES.mkdir(exist_ok=True)
    seeds = [read_npz(f"reacher_{seed}.npz") for seed in SEEDS]
    refs = read_npz("reacher_references.npz")
    macros = pilot_measurements()
    macros.update(output_contrasts(seeds))
    calibration, measurements = teacher_checks(seeds, refs)
    macros.update(measurements)
    macros.update(slope_check())
    macros.update(projection_checks(seeds, refs))
    macros.update(plot(seeds, refs, calibration))
    (FIGURES / "q2_numbers.tex").write_text(
        "% Generated by q2_gps.py from the saved measurements in results/.\n"
        + "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in macros.items())
    )


if __name__ == "__main__":
    main()
