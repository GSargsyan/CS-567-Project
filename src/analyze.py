"""SC vs. GenRM Best-of-N vs. GenRM weighted voting (Fix 1) at matched compute.

Reads data/processed/<model>_<dataset>.pkl (from load_data.py or load_phase2.py) and writes results/<model>/.
Verification scores: "text" = Yes/No read from the verification (paper's Llama setting),
"hybrid" = p(yes) where recorded, else text (paper's Qwen setting).

Part A, reproduction of the paper's Fig. 1b with the authors' exact protocol:
  * SC: majority vote over S solutions drawn from all released solutions, 25 repetitions.
  * GenRM Best-of-N: score = mean of the FIRST V verdicts, invalid answers scored 0,
    the authors' unbiased Best-of-k estimator over the 256 verified solutions, ties
    broken by 100 random shuffles.
  * Compute C = S * (1 + lambda * V), lambda = 2.

Part B, the Fix 1 comparison (Monte Carlo, identical draws for every method):
  For each problem, (S, V) and repetition r: draw S of the 256 verified solutions and,
  for each, V of its 32 verdicts. Then
  * SC-256      majority vote over the S answers (same solutions GenRM sees)
  * Best-of-N   answer of the solution with the highest mean verdict (paper's rule)
  * Weighted    answer with the highest SUM of solution scores (Fix 1)
  Invalid answers are never picked by SC or Weighted unless every answer is invalid;
  ties are broken uniformly at random. Error bars: bootstrap over the 128 problems.

Usage:  python src/analyze.py [--model llama8b|qwen7b|phase2] [--score text|hybrid] [--reps 200] [--boot 2000]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.special import comb

sys.path.insert(0, str(Path(__file__).parent))
import mathgrade as mg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORE = {"llama8b": "text", "qwen7b": "hybrid", "phase2": "text"}  # as in the authors' configs
MODEL_NAME = {"llama8b": "Llama-3.1-8B", "qwen7b": "Qwen-2.5-7B", "phase2": "Llama-3.1-8B"}
DATASET = {"llama8b": "math128", "qwen7b": "math128", "phase2": "math489"}  # cache file suffix
DATASET_NAME = {"math128": "MATH128", "math489": "fresh MATH-500"}
SC_POOL = {"llama8b": 16384, "qwen7b": 256, "phase2": 128}  # max_num_solutions_without_verifs in the authors' configs

LAMBDA = 2.0
# Set in main() from the data: K verified solutions per problem, NV verdicts per solution
# (256 x 32 for the released MATH128 data, 64 x 8 for Phase 2).
K, NV = 256, 32
S_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256]
V_GRID = [1, 2, 4, 8, 16, 32]
S_GRID_SC = [2**i for i in range(15)]  # up to 16384
DATA_NAME = "MATH128"


def cost(s, v):
    return s * (1 + LAMBDA * v)


# ---------------------------------------------------------------- shared helpers


def encode(answers):
    """Map answers to integer ids; returns ids and a mask of invalid ids."""
    uniq = {}
    ids = np.array([uniq.setdefault(a, len(uniq)) for a in answers])
    invalid_id = np.zeros(len(uniq), dtype=bool)
    for a, i in uniq.items():
        invalid_id[i] = mg.is_invalid(a)
    return ids, invalid_id, len(uniq)


def argmax_random_ties(values, rng):
    """Row-wise argmax with uniform random tie-breaking. values: [R, K], -inf allowed."""
    noise = rng.random(values.shape)
    best = values.max(axis=1, keepdims=True)
    cand = np.where(values == best, noise, -1.0)
    return cand.argmax(axis=1)


def solution_scores(verdicts_sub):
    """Mean of verdicts ignoring nan; all-nan -> 0 (authors' get_solution_score)."""
    with np.errstate(invalid="ignore"):
        cnt = np.sum(~np.isnan(verdicts_sub), axis=-1)
        tot = np.nansum(verdicts_sub, axis=-1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


# ---------------------------------------------------------------- Part A: reproduction


def verifier_at_k(correct_sorted, k):
    """Authors' Best-of-k estimator: P(top-scored of k random draws is correct)."""
    n = len(correct_sorted)
    i = np.arange(n - k + 1)
    w = comb(n - i - 1, k - 1) / comb(n, k)
    return float(np.sum(np.asarray(correct_sorted[: n - k + 1], dtype=float) * w))


def repro_problem(answers, correct, verdicts, rng):
    ids, invalid_id, n_ids = encode(answers)
    id_correct = np.zeros(n_ids, dtype=bool)
    id_correct[ids] = correct
    out = {"sc": {}, "bon": {}}

    # SC from the full pool, 25 reps (num_reps_sc = 25; 1 rep when S = pool size).
    n = len(answers)
    for s in [x for x in S_GRID_SC if x <= n]:
        reps = 1 if s == n else 25
        succ = []
        for _ in range(reps):
            idx = rng.choice(n, s, replace=False)
            votes = np.bincount(ids[idx], minlength=n_ids).astype(float)
            ok = (votes > 0) & ~invalid_id  # only sampled, valid answers can win
            if not ok.any():
                succ.append(False)  # authors' code then picks an invalid answer
                continue
            pick = argmax_random_ties(np.where(ok, votes, -1e18)[None], rng)[0]
            succ.append(id_correct[pick])
        out["sc"][s] = float(np.mean(succ))

    # Best-of-N with the first v verdicts; invalid answers scored 0.
    invalid_sol = invalid_id[ids[:K]]
    corr256 = correct[:K]
    for v in V_GRID:
        sc = solution_scores(verdicts[:, :v])
        sc = np.where(invalid_sol, 0.0, sc)
        # 100 random tie-breaking orders (shared across S; each S averages over all 100).
        orders = []
        for _ in range(100):
            perm = rng.permutation(K)
            orders.append(corr256[perm[np.argsort(-sc[perm], kind="stable")]])
        for s in S_GRID:
            out["bon"][(s, v)] = float(np.mean([verifier_at_k(o, s) for o in orders]))
    return out


# ---------------------------------------------------------------- Part B: Fix 1


def fix1_problem(answers, correct, verdicts, reps, rng):
    """Success indicators averaged over reps, for every (S, V), on identical draws."""
    ans256 = answers[:K]
    ids, invalid_id, n_ids = encode(ans256)
    id_correct = np.zeros(n_ids, dtype=bool)
    id_correct[ids] = correct[:K]
    sol_correct = correct[:K]
    sol_invalid = invalid_id[ids]

    res = {"sc": {}, "bon": {}, "wsc": {}}
    for s in S_GRID:
        # [reps, s] solution indices without replacement
        sol_idx = np.argsort(rng.random((reps, K)), axis=1)[:, :s]
        sid = ids[sol_idx]  # answer ids [reps, s]

        # SC over the same S solutions
        rows = np.repeat(np.arange(reps), s)
        votes = np.zeros((reps, n_ids))
        np.add.at(votes, (rows, sid.ravel()), 1.0)
        present = np.zeros((reps, n_ids), dtype=bool)
        present[rows, sid.ravel()] = True
        ok = present & ~invalid_id[None, :]  # only sampled, valid answers can win
        pick = argmax_random_ties(np.where(ok, votes, -1e18), rng)
        res["sc"][s] = float(np.mean(id_correct[pick] & ok.any(axis=1)))

        for v in V_GRID:
            # V of the NV verdicts for each drawn solution
            ver_idx = np.argsort(rng.random((reps, s, NV)), axis=2)[:, :, :v]
            sub = np.take_along_axis(verdicts[sol_idx], ver_idx, axis=2)  # [reps, s, v]
            score = solution_scores(sub)
            score = np.where(sol_invalid[sol_idx], 0.0, score)

            # Best-of-N: highest single solution score (invalid scored 0, still eligible)
            b = argmax_random_ties(score, rng)
            res["bon"][(s, v)] = float(np.mean(sol_correct[sol_idx[np.arange(reps), b]]))

            # Weighted voting: sum of scores per answer, invalid answers excluded
            tot = np.zeros((reps, n_ids))
            np.add.at(tot, (np.repeat(np.arange(reps), s), sid.ravel()), score.ravel())
            present = np.zeros((reps, n_ids), dtype=bool)
            present[np.repeat(np.arange(reps), s), sid.ravel()] = True
            ok = present & ~invalid_id[None, :]
            tot = np.where(ok, tot, -1e18)
            w = argmax_random_ties(tot, rng)
            any_valid = ok.any(axis=1)
            res["wsc"][(s, v)] = float(np.mean(id_correct[w] & any_valid))
    return res


# ---------------------------------------------------------------- summaries


def envelope(points):
    """points: {cost: acc}. Best accuracy reachable at cost <= C, for each C in points."""
    cs = sorted(points)
    best, out = -1.0, {}
    for c in cs:
        best = max(best, points[c])
        out[c] = best
    return out


def interp_log(curve, c):
    """Piecewise-linear interpolation of {cost: acc} in log2(cost); flat beyond the ends."""
    xs = np.log2(sorted(curve))
    ys = np.array([curve[k] for k in sorted(curve)])
    return float(np.interp(np.log2(c), xs, ys))


def genrm_points(table):
    """{(s, v): acc} -> {cost: best acc among configs with exactly that cost}."""
    pts = {}
    for (s, v), a in table.items():
        c = cost(s, v)
        pts[c] = max(pts.get(c, -1), a)
    return pts


def crossover(sc_curve, gen_table):
    """Smallest budget C at which the best GenRM config with cost <= C reaches SC(C).

    Returns (C, C / 3) where 3 = cost of the cheapest GenRM config (S=1, V=1), or None."""
    env = envelope(genrm_points(gen_table))
    for c in sorted(env):
        if env[c] >= interp_log(sc_curve, c) - 1e-12:
            return c
    return None


def sc_peak_match(sc_curve, gen_table):
    """Compute GenRM needs to reach SC's best accuracy (SC curve at its max), ratio to SC's."""
    sc_best_c = max(sc_curve, key=lambda k: (sc_curve[k], -k))
    target = sc_curve[sc_best_c]
    env = envelope(genrm_points(gen_table))
    for c in sorted(env):
        if env[c] >= target - 1e-12:
            return c / sc_best_c
    return None


def mean_over(problems_results, key):
    return {k: float(np.mean([r[key][k] for r in problems_results])) for k in problems_results[0][key]}


def bootstrap(per_problem, boot, rng, sc_key="sc"):
    """CIs for curves and for crossover budgets, resampling problems."""
    n = len(per_problem)
    curves = {m: {k: [] for k in per_problem[0][m]} for m in per_problem[0]}
    xs = {"bon": [], "wsc": []}
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        sample = [per_problem[i] for i in idx]
        means = {m: mean_over(sample, m) for m in per_problem[0]}
        for m in means:
            for k, val in means[m].items():
                curves[m][k].append(val)
        for m in xs:
            xs[m].append(crossover(means[sc_key], means[m]))
    ci = {m: {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in curves[m].items()}
          for m in curves}
    return ci, xs


def describe_crossovers(vals):
    arr = np.array([np.nan if v is None else v for v in vals], dtype=float)
    never = float(np.mean(np.isnan(arr)))
    if never == 1.0:
        return {"never_frac": 1.0}
    finite = arr[~np.isnan(arr)]
    return {
        "never_frac": never,
        "median": float(np.median(finite)),
        "ci95": [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))],
    }


# ---------------------------------------------------------------- plotting


def plot_curves(sc, tables, ci, title, path, sc_label="SC", sc_ci=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tables), figsize=(6.5 * len(tables), 5), sharey=True)
    if len(tables) == 1:
        axes = [axes]
    cmap = plt.get_cmap("viridis")
    for ax, (name, table, key) in zip(axes, tables):
        sx = sorted(sc)
        ax.plot(sx, [100 * sc[s] for s in sx], "k-o", ms=3, lw=2, label=sc_label, zorder=5)
        if sc_ci is not None:
            ax.fill_between(sx, [100 * sc_ci[s][0] for s in sx], [100 * sc_ci[s][1] for s in sx],
                            color="k", alpha=0.12, lw=0)
        for i, v in enumerate(V_GRID):
            xs = [cost(s, v) for s in S_GRID]
            ys = [100 * table[(s, v)] for s in S_GRID]
            col = cmap(i / (len(V_GRID) - 1))
            ax.plot(xs, ys, "-o", ms=3, color=col, label=f"V={v}")
            if ci is not None and key in ci:
                ax.fill_between(xs, [100 * ci[key][(s, v)][0] for s in S_GRID],
                                [100 * ci[key][(s, v)][1] for s in S_GRID], color=col, alpha=0.10, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Inference compute per problem, C = S(1+2V)  [solution units]")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Success rate (%)")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_envelopes(sc, bon, wsc, ci, path, model_name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    sx = sorted(sc)
    ax.plot(sx, [100 * sc[s] for s in sx], "k-o", ms=3, lw=2, label=f"SC (same {K}-solution pool)")
    ax.fill_between(sx, [100 * ci["sc"][s][0] for s in sx], [100 * ci["sc"][s][1] for s in sx],
                    color="k", alpha=0.12, lw=0)
    for table, lab, col in [(bon, "GenRM Best-of-N (paper)", "tab:red"),
                            (wsc, "GenRM weighted voting (Fix 1)", "tab:blue")]:
        env = envelope(genrm_points(table))
        cs = sorted(env)
        ax.step(cs, [100 * env[c] for c in cs], where="post", color=col, lw=2, label=lab + ", best config")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Inference compute per problem, C = S(1+2V)  [solution units]")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"Best achievable accuracy at each budget ({model_name}, {DATA_NAME})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-repro", action="store_true")
    ap.add_argument("--model", choices=sorted(DEFAULT_SCORE), default="llama8b")
    ap.add_argument("--score", choices=["text", "hybrid"], default=None)
    ap.add_argument("--out", default=None, help="results folder (default: results/<model>[_<score>])")
    args = ap.parse_args()
    score = args.score or DEFAULT_SCORE[args.model]
    name = MODEL_NAME[args.model]

    global OUT, K, NV, S_GRID, V_GRID, S_GRID_SC, DATA_NAME
    OUT = Path(args.out) if args.out else ROOT / "results" / (args.model if args.score is None else f"{args.model}_{score}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "processed" / f"{args.model}_{DATASET[args.model]}.pkl", "rb") as f:
        d = pickle.load(f)
    scores = d["verdicts"] if score == "text" else d["hybrid"]
    _, K, NV = scores.shape
    S_GRID = [2**i for i in range(20) if 2**i <= K]
    V_GRID = [2**i for i in range(20) if 2**i <= NV]
    DATA_NAME = DATASET_NAME[DATASET[args.model]]
    n_prob = len(d["answers"])
    n_pool = min(len(d["answers"][0]), SC_POOL[args.model])
    summary = {"model": args.model, "score": score, "n_problems": n_prob, "sc_pool": n_pool,
               "reps": args.reps, "boot": args.boot, "seed": args.seed,
               "aligned_frac": float(d["aligned"].mean()), "grade_stats": d["grade_stats"]}
    S_GRID_SC = [2**i for i in range(20) if 2**i <= n_pool]
    print(f"{name}, {DATA_NAME}: {n_prob} problems, score = {score}, SC pool = {n_pool}, "
          f"verified K = {K}, verdicts NV = {NV}")

    # ---- Part A
    if not args.skip_repro:
        print("Part A: reproducing Fig. 1b with the authors' protocol ...")
        rng = np.random.default_rng(args.seed)
        rep = [repro_problem(d["answers"][p][:n_pool], d["correct"][p][:n_pool], scores[p], rng)
               for p in range(n_prob)]
        sc_full = mean_over(rep, "sc")
        bon_rep = mean_over(rep, "bon")
        plot_curves(sc_full, [("GenRM-FT Best-of-N (authors' protocol)", bon_rep, "bon")], None,
                    f"Reproduction of the paper's figure: {name}, {DATA_NAME} ({score} scores)",
                    OUT / "fig_A_repro.png", sc_label=f"SC ({n_pool} pool)")
        summary["repro"] = {
            "sc_full": {str(k): v for k, v in sc_full.items()},
            "bon": {f"S{s}_V{v}": a for (s, v), a in bon_rep.items()},
            "crossover_budget": crossover(sc_full, bon_rep),
            "peak_match_ratio": sc_peak_match(sc_full, bon_rep),
            "bon_best": max(bon_rep.values()),
            "sc_best": max(sc_full.values()),
        }
        print(f"  SC best {100 * summary['repro']['sc_best']:.1f}%, Best-of-N best "
              f"{100 * summary['repro']['bon_best']:.1f}%, crossover at C = {summary['repro']['crossover_budget']}, "
              f"compute to reach SC peak = {summary['repro']['peak_match_ratio']}x")

    # ---- Part B
    print("Part B: SC vs Best-of-N vs weighted voting on identical draws ...")
    rng = np.random.default_rng(args.seed + 1)
    per = []
    for p in range(n_prob):
        per.append(fix1_problem(d["answers"][p], d["correct"][p], scores[p], args.reps, rng))
        if (p + 1) % 32 == 0:
            print(f"  {p + 1}/{n_prob}")
    sc = mean_over(per, "sc")
    bon = mean_over(per, "bon")
    wsc = mean_over(per, "wsc")
    print("  bootstrapping ...")
    ci, xs = bootstrap(per, args.boot, np.random.default_rng(args.seed + 2))

    plot_curves(sc, [("GenRM Best-of-N (paper's rule)", bon, "bon"),
                     ("GenRM weighted voting (Fix 1)", wsc, "wsc")], ci,
                f"Same solutions, same verdicts, different selection rule ({name}, {DATA_NAME}, {score} scores)",
                OUT / "fig_B_bon_vs_weighted.png", sc_label=f"SC ({K} pool)", sc_ci=ci["sc"])
    plot_envelopes(sc, bon, wsc, ci, OUT / "fig_B_envelopes.png", name)

    # Head-to-head at equal (S, V): weighted - BoN, with bootstrap CI
    diffs = {}
    for s in S_GRID:
        for v in V_GRID:
            dd = np.array([r["wsc"][(s, v)] - r["bon"][(s, v)] for r in per])
            bs = [dd[np.random.default_rng(1000 + i).integers(0, n_prob, n_prob)].mean() for i in range(500)]
            diffs[f"S{s}_V{v}"] = {"mean": float(dd.mean()),
                                  "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    # GenRM vs SC at fixed budgets (envelope vs interpolated SC)
    budgets = sorted({cost(s, v) for s in S_GRID for v in V_GRID if cost(s, v) <= 256})
    env_b, env_w = envelope(genrm_points(bon)), envelope(genrm_points(wsc))
    at_budget = {str(c): {"sc": interp_log(sc, c), "bon": env_b[c], "wsc": env_w[c]} for c in budgets}

    summary["fix1"] = {
        "sc": {str(k): v for k, v in sc.items()},
        "bon": {f"S{s}_V{v}": a for (s, v), a in bon.items()},
        "wsc": {f"S{s}_V{v}": a for (s, v), a in wsc.items()},
        "crossover_point_estimate": {"bon": crossover(sc, bon), "wsc": crossover(sc, wsc)},
        "crossover_bootstrap": {"bon": describe_crossovers(xs["bon"]), "wsc": describe_crossovers(xs["wsc"])},
        "peak_match_ratio": {"bon": sc_peak_match(sc, bon), "wsc": sc_peak_match(sc, wsc)},
        # Same, but against SC drawn from the full pool (no plateau at S=K).
        "vs_sc_full": None if "repro" not in summary else {
            "crossover": {"bon": crossover(sc_full, bon), "wsc": crossover(sc_full, wsc)},
            "peak_match_ratio": {"bon": sc_peak_match(sc_full, bon), "wsc": sc_peak_match(sc_full, wsc)},
        },
        "wsc_minus_bon_same_SV": diffs,
        "at_budget": at_budget,
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    f1 = summary["fix1"]
    print("\n=== Part B results ===")
    print(f"SC-{K} at S={K}: {100 * sc[K]:.1f}%   best BoN: {100 * max(bon.values()):.1f}%   "
          f"best weighted: {100 * max(wsc.values()):.1f}%")
    print(f"crossover budget (point est.): BoN {f1['crossover_point_estimate']['bon']}, "
          f"weighted {f1['crossover_point_estimate']['wsc']}")
    print(f"crossover bootstrap: {f1['crossover_bootstrap']}")
    print(f"compute to reach SC-{K} peak (ratio): {f1['peak_match_ratio']}")
    print("\nweighted - BoN at the same (S, V), percentage points:")
    print("        " + "".join(f"V={v:<7}" for v in V_GRID))
    for s in S_GRID:
        print(f"S={s:<5} " + "".join(f"{100 * diffs[f'S{s}_V{v}']['mean']:+6.1f}  " for v in V_GRID))
    print("\nat fixed budgets (best config with cost <= C):")
    for c in budgets:
        b = at_budget[str(c)]
        print(f"  C={c:>5.0f}: SC {100 * b['sc']:.1f}  BoN {100 * b['bon']:.1f}  weighted {100 * b['wsc']:.1f}")


if __name__ == "__main__":
    main()
