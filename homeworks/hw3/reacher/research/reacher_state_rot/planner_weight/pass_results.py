"""Rebuild per-pass and per-start comparisons from the actual candidate banks."""

import csv
from math import gamma, pi, sqrt

import numpy as np

from src.trajopt.path_integral import SequenceSearch
from src.utils.math import softmin_weights, temperature_for_ess

from ..common import T, write_json
from ..confirm import SEEDS
from ..eta_check import CFG, saved_first
from .collect import DATA, HERE
from .dual import FixedKL, bracket_zero, ess, gibbs, kl_uniform, squared_weight_optimum, temperature


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def tv(x, y):
    return float(0.5 * np.abs(x - y).sum())


class Replay:
    """New weight-selection path on recorded candidate costs and regenerated perturbations."""

    nu = 2

    def __init__(self, key, cost, distance, price, saved):
        self.rng = np.random.default_rng(key)
        self.cost, self.distance, self.price, self.saved = cost, distance, price, saved
        self.n = 0

    def _pass(self, state, nominal, k, sigma, prior_cost, lam, ess_fraction):
        j, d = self.cost[self.n], self.distance[self.n]
        # Reproduce the code's temperature where a price is explicitly fixed.
        if self.price == 0:
            limit = d.max()  # always feasible; eta=0 from complementary slackness
            lam = temperature_for_ess(j, k * ess_fraction)
            w = softmin_weights(j, lam)
            if w @ d > limit:
                raise ArithmeticError("loose distance constraint bound")
            score = j
        else:
            score = j + self.price * d
            lam = temperature_for_ess(score, k * ess_fraction)
            w = softmin_weights(score, lam)
        np.testing.assert_array_equal(w, self.saved[self.n])
        noise = sigma * self.rng.standard_normal((k, *nominal.shape))
        noise[0] = 0
        candidates = np.clip(nominal + noise, -1, 1)
        self.n += 1
        new = np.clip(nominal + np.einsum("k,kha->ha", w, candidates - nominal), -1, 1)
        return new, {"score_plan": float(score[0])}

    low, high = -1, 1


def replay_tapes(z, parent, index):
    n = z["cost"].shape[1]
    scales = []
    for arm, eta in enumerate((0, 4)):
        probe = Replay(
            int(z["source_seed"]), z["cost"][arm], z["distance"][arm], eta, z["weight"][arm]
        )
        loop = SequenceSearch(
            probe, parent["states"][index, 0], T, CFG, initial=parent["teacher_actions"][index]
        )
        schedule = []
        for _ in range(n):
            schedule.append(loop.sigma)
            loop.advance()
        np.testing.assert_array_equal(loop.best_U, z["best_tapes"][arm])
        scales.append(schedule)
    return scales


def one_pass(j, d, live, branch, near, student_branch, arm, seed, index, num, self_score):
    dual = FixedKL(j, d)
    w0 = dual.free
    assert dual.d_free > dual.d_min
    temp4 = temperature(j + 4 * d, 8, shannon=False)
    w4 = gibbs(j + 4 * d, temp4)
    assert tv(live, (w0, w4)[arm]) < 1e-10
    lin = squared_weight_optimum(j, 8)
    same = branch == student_branch
    qualified = near & (j <= w0 @ j)
    both = np.any(qualified & (branch < 0)) and np.any(qualified & (branch > 0))
    fixed, _ = dual.tilted(4)
    row = dict(
        seed=seed,
        start=index,
        original_price=4 * arm,
        pass_index=num,
        j_sd=np.std(j),
        j_p10=np.percentile(j, 10),
        j_p90=np.percentile(j, 90),
        d_sd=np.std(d),
        d_p10=np.percentile(d, 10),
        d_p90=np.percentile(d, 90),
        tv_0_to_4=tv(w0, w4),
        implied_kl_0=dual.kappa,
        implied_kl_4=kl_uniform(w4),
        tv_true_ess_optimum=tv(w0, lin),
        ess_optimum_task_saving=(w0 - lin) @ j,
        squared_active=int((lin > 0).sum()),
        tv_kl4_vs_ess4=tv(fixed, w4),
        d_free=dual.d_free,
        d_min=dual.d_min,
        self_score=self_score,
        both_signs=bool(branch.min() < 0 < branch.max()),
        both_qualified=bool(both),
        same_branch_0=w0 @ same,
        same_branch_4=w4 @ same,
    )
    for level in (25, 50, 75):
        e = dual.limit(level / 100)
        w, lam, eta = dual.solve(e)
        kl = kl_uniform(w)
        gap = (
            lam * dual.kappa
            + eta * e
            + lam * (np.logaddexp.reduce(-(j + eta * d) / lam) - np.log(len(j)))
            + w @ j
        )
        row.update(
            {
                f"e{level}": e,
                f"eta{level}": eta,
                f"lambda{level}": lam,
                f"ess{level}": ess(w),
                f"j{level}": w @ j,
                f"tv{level}_vs_4": tv(w, w4),
                f"branch{level}": w @ same,
                f"err_kl{level}": kl - dual.kappa,
                f"err_d{level}": w @ d - e,
                f"gap{level}": gap,
            }
        )
        if max(abs(kl - dual.kappa), abs(w @ d - e), abs(gap) / max(1, abs(w @ j))) > 2e-7:
            raise ArithmeticError("KKT residual")
        if level == 50:
            # Directly check the rescaling in the swapped constrained problem.
            swapped = gibbs(d + j / eta, lam / eta)
            row["swapped_weight_tv"] = tv(w, swapped)
            assert row["swapped_weight_tv"] < 1e-10
            h = (dual.d_free - dual.d_min) * 1e-4
            plus = dual.solve(e + h)[0]
            minus = dual.solve(e - h)[0]
            slope = (plus - minus) @ j / (2 * h)
            row["shadow_relative_error"] = abs(slope + eta) / max(1, eta)
            if row["shadow_relative_error"] > 2e-5:
                raise ArithmeticError("shadow-price finite difference")
    # At fixed ESS the implied Shannon radius moves; a fixed price is generally not the slope.
    ws = []
    for price in (3.9996, 4.0004):
        s = j + price * d
        ws.append(gibbs(s, temperature(s, 8, shannon=False)))
    diff = ws[1] - ws[0]
    row["ess_shadow_at4"] = (
        float(-(diff @ j) / (diff @ d)) if abs(diff @ d) > 1e-14 else float("nan")
    )
    return row


def fresh_test(seed, i, data, first, *, centers=("unchanged", "updated"), comparisons=52):
    out = []
    dof = len(data["cost"][0]) - 1
    nodes, weights = np.polynomial.legendre.leggauss(32)
    const = gamma((dof + 1) / 2) / (sqrt(pi) * gamma(dof / 2))

    def tail(x):
        lo = np.arctan(x / sqrt(dof))
        span = (pi / 2 - lo) / 2
        return const * span * (weights @ np.cos(lo + span * (1 + nodes)) ** (dof - 1))

    cutoff = bracket_zero(lambda x: tail(x) - 0.05 / (2 * comparisons), 0, 100)
    limit = first["e50"]
    for nominal, tag in enumerate(centers):
        for metric, threshold in (("distance", limit), ("kl", first["implied_kl_0"])):
            sample = []
            for j, d in zip(data["cost"][nominal], data["distance"][nominal], strict=True):
                w = gibbs(j + first["eta50"] * d, first["lambda50"])
                sample.append(w @ d if metric == "distance" else kl_uniform(w))
            mean = np.mean(sample)
            se = np.std(sample, ddof=1) / np.sqrt(len(sample))
            width = cutoff * se
            out.append(
                dict(
                    seed=seed,
                    start=i,
                    nominal=tag,
                    metric=metric,
                    limit=threshold,
                    mean=mean,
                    se=se,
                    lo=mean - width,
                    hi=mean + width,
                    breach_count=int(np.sum(np.array(sample) > threshold)),
                    detected=bool(mean - width > threshold),
                )
            )
    return out


def main():
    if not (DATA / "recording.json").exists():
        raise FileNotFoundError("Complete the recorded searches before rebuilding the tables.")
    rows, starts, fresh = [], [], []
    for seed in SEEDS:
        parent = saved_first(seed)
        for i in range(len(parent["states"])):
            path = DATA / f"seed{seed}" / f"start{i:02d}.npz"
            with np.load(path) as raw:
                data = dict(raw)
            scales = replay_tapes(data, parent, i)
            for arm in range(2):
                group = []
                for p in range(data["cost"].shape[1]):
                    row = one_pass(
                        *(
                            data[k][arm, p]
                            for k in ("cost", "distance", "weight", "branch", "near_target")
                        ),
                        data["student_branch"],
                        arm,
                        seed,
                        i,
                        p + 1,
                        float(data["self_score"]),
                    )
                    row["noise_sd"] = scales[arm][p]
                    group.append(row)
                rows.extend(group)
                price = np.array([r["eta50"] for r in group])
                jumps = np.maximum(price[1:] / price[:-1], price[:-1] / price[1:])
                starts.append(
                    dict(
                        seed=seed,
                        start=i,
                        original_price=4 * arm,
                        passes=len(group),
                        eta50_min=min(price),
                        eta50_median=np.median(price),
                        eta50_max=max(price),
                        largest_adjacent_factor=max(jumps),
                        median_adjacent_factor=np.median(jumps),
                        jumps_over_2x=int(np.sum(jumps > 2)),
                        tv_0_to_4=np.mean([r["tv_0_to_4"] for r in group]),
                        two_routes=sum(r["both_qualified"] for r in group),
                    )
                )
                f = path.with_name(f"fresh{i:02d}.npz")
                if arm == 0 and f.exists():
                    with np.load(f) as sample:
                        fresh.extend(fresh_test(seed, i, dict(sample), group[0]))
            if (i + 1) % 8 == 0:
                print(f"read {seed}, {i + 1}/64", flush=True)
    write_rows(DATA / "passes.csv", rows)
    write_rows(HERE / "starts.csv", starts)
    write_rows(HERE / "fresh_batches.csv", fresh)

    def stats(col, subset=rows):
        values = np.array([r[col] for r in subset])
        return dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.nanpercentile(values, [0, 10, 50, 90, 100]).tolist(),
                strict=True,
            )
        )

    both = [r for r in rows if r["both_qualified"]]
    for r in rows:
        r["branch_shift"] = r["branch50"] - r["same_branch_4"]
        r["abs_branch_shift"] = abs(r["branch_shift"])
    summary = {
        k: stats(k)
        for k in (
            "j_sd",
            "d_sd",
            "tv_0_to_4",
            "implied_kl_0",
            "implied_kl_4",
            "tv_true_ess_optimum",
            "ess_optimum_task_saving",
            "squared_active",
            "tv_kl4_vs_ess4",
            "eta25",
            "eta50",
            "eta75",
            "ess50",
            "shadow_relative_error",
            "ess_shadow_at4",
        )
    }
    summary.update(
        starts=192,
        retained_tapes=384,
        passes=len(rows),
        two_route_passes=len(both),
        anysign_passes=sum(r["both_signs"] for r in rows),
        two_route_starts=len({(r["seed"], r["start"]) for r in both}),
        two_route_tv=stats("tv50_vs_4", both),
        two_route_branch=stats("branch_shift", both),
        two_route_abs_branch=stats("abs_branch_shift", both),
        adjacent_fold_change=stats("median_adjacent_factor", starts),
        max_adjacent_fold=stats("largest_adjacent_factor", starts),
        detected_fresh={
            f"{n}_{m}": sum(r["detected"] for r in fresh if r["nominal"] == n and r["metric"] == m)
            for n in ("unchanged", "updated")
            for m in ("distance", "kl")
        },
        max_kl_residual=max(abs(r[f"err_kl{level}"]) for r in rows for level in (25, 50, 75)),
        max_d_residual=max(abs(r[f"err_d{level}"]) for r in rows for level in (25, 50, 75)),
        max_dual_gap=max(abs(r[f"gap{level}"]) for r in rows for level in (25, 50, 75)),
    )
    write_json(DATA / "pass_summary.json", summary)


if __name__ == "__main__":
    main()
