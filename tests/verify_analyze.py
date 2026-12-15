"""Check the analysis code against exact enumeration. No data or GPU needed (~2 min).

For small made-up problems, the exact success probability of SC, Best-of-N and weighted voting
is computed by brute force (exact fractions, uniform tie-breaking) and compared with what
src/analyze.py returns. Verdict parsing and the hybrid score are compared with the authors'
own functions when their eval_utils.py is available.

Usage:  python tests/verify_analyze.py [path/to/sc-genrm-scaling/llmonk/evaluate/eval_utils.py]
        (default: the first eval_utils.py found under external/; skipped if there is none)
"""

import ast
import itertools
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import analyze as az  # noqa: E402
import mathgrade as mg  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- exact reference


def frac(x):
    return Fraction(float(x)).limit_denominator(10**6)


def top_fraction(scores_by_key, is_correct):
    """P(correct) when the highest-scored key wins and ties are broken uniformly."""
    m = max(scores_by_key.values())
    top = [k for k, v in scores_by_key.items() if v == m]
    return Fraction(sum(bool(is_correct[k]) for k in top), len(top))


def majority(sub, answers, invalid, ans_ok):
    counts = {}
    for i in sub:
        if not invalid[i]:
            counts[answers[i]] = counts.get(answers[i], 0) + 1
    return top_fraction(counts, ans_ok) if counts else Fraction(0)


def exact_problem(answers, correct, verdicts, s_list, v_list):
    """Exact P(success) of the three rules: S random solutions, V random verdicts for each."""
    k, nv = verdicts.shape
    invalid = [mg.is_invalid(a) for a in answers]
    ans_ok = {a: bool(c) for a, c in zip(answers, correct)}
    out = {"sc": {}, "bon": {}, "wsc": {}}
    for s in s_list:
        subsets = list(itertools.combinations(range(k), s))
        out["sc"][s] = float(sum(majority(sub, answers, invalid, ans_ok) for sub in subsets) / len(subsets))
        for v in v_list:
            vsubs = list(itertools.combinations(range(nv), v))
            score = {}  # score[i][c]: solution i with the c-th choice of v verdicts
            for i in range(k):
                row = []
                for vs in vsubs:
                    vals = [frac(verdicts[i, j]) for j in vs if not np.isnan(verdicts[i, j])]
                    sc = (sum(vals) / len(vals)) if vals else Fraction(0)
                    row.append(Fraction(0) if invalid[i] else sc)
                score[i] = row
            tb = tw = Fraction(0)
            n = 0
            for sub in subsets:
                for combo in itertools.product(range(len(vsubs)), repeat=s):
                    scores = {i: score[i][c] for i, c in zip(sub, combo)}
                    tb += top_fraction(scores, correct)
                    totals = {}
                    for i, sc in scores.items():
                        if not invalid[i]:
                            totals[answers[i]] = totals.get(answers[i], Fraction(0)) + sc
                    if totals:
                        tw += top_fraction(totals, ans_ok)
                    n += 1
            out["bon"][(s, v)] = float(tb / n)
            out["wsc"][(s, v)] = float(tw / n)
    return out


def exact_bon_first_v(answers, correct, verdicts, s_list, v_list):
    """Authors' protocol: score = mean of the first V verdicts; top-scored of S random draws."""
    k = verdicts.shape[0]
    invalid = [mg.is_invalid(a) for a in answers]
    out = {}
    for v in v_list:
        score = {}
        for i in range(k):
            vals = [frac(x) for x in verdicts[i, :v] if not np.isnan(x)]
            sc = (sum(vals) / len(vals)) if vals else Fraction(0)
            score[i] = Fraction(0) if invalid[i] else sc
        for s in s_list:
            subsets = list(itertools.combinations(range(k), s))
            tot = sum(top_fraction({i: score[i] for i in sub}, correct) for sub in subsets)
            out[(s, v)] = float(tot / len(subsets))
    return out


def exact_sc_pool(answers, correct, s_list):
    invalid = [mg.is_invalid(a) for a in answers]
    ans_ok = {a: bool(c) for a, c in zip(answers, correct)}
    out = {}
    for s in s_list:
        subsets = list(itertools.combinations(range(len(answers)), s))
        out[s] = float(sum(majority(sub, answers, invalid, ans_ok) for sub in subsets) / len(subsets))
    return out


# ---------------------------------------------------------------- made-up problems


def make_problem(rng, k, nv, kind):
    pool = ["A", "B", "C", "D", "[invalidanswer]", ""]
    if kind == "all_invalid":
        answers = [str(rng.choice(["[invalidanswer]", ""])) for _ in range(k)]
    elif kind == "all_same":
        answers = ["A"] * k
    elif kind == "no_correct":
        answers = [str(rng.choice(["B", "C", "D", "[invalidanswer]"])) for _ in range(k)]
    else:
        p = rng.dirichlet(np.ones(len(pool)))
        answers = [str(rng.choice(pool, p=p)) for _ in range(k)]
    correct = np.array([a == "A" for a in answers])
    if kind == "continuous":
        verdicts = rng.random((k, nv))
    elif kind == "dyadic":
        verdicts = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(k, nv))
    else:
        verdicts = (rng.random((k, nv)) < np.where(correct, 0.75, 0.45)[:, None]).astype(float)
    if kind == "all_nan":
        verdicts[:] = np.nan
    elif kind != "continuous":
        verdicts[rng.random((k, nv)) < 0.25] = np.nan
    return answers, correct, verdicts


def test_part_b():
    k, nv = 6, 4
    az.K, az.NV = k, nv
    az.S_GRID, az.V_GRID = [1, 2, 4, 6], [1, 2, 4]
    reps, tol = 200_000, 0.006  # tolerance > 5 standard errors at 200k repetitions
    rng = np.random.default_rng(12345)
    kinds = ["binary"] * 14 + ["dyadic"] * 4 + ["continuous"] * 4 + ["all_invalid", "all_same", "no_correct", "all_nan"]
    worst = {"sc": 0.0, "bon": 0.0, "wsc": 0.0}
    for t, kind in enumerate(kinds):
        answers, correct, verdicts = make_problem(rng, k, nv, kind)
        ex = exact_problem(answers, correct, verdicts, az.S_GRID, az.V_GRID)
        mc = az.fix1_problem(answers, correct, verdicts, reps, np.random.default_rng(1000 + t))
        for m in worst:
            for key, val in ex[m].items():
                worst[m] = max(worst[m], abs(val - mc[m][key]))
    for m, label in [("sc", "SC"), ("bon", "Best-of-N"), ("wsc", "weighted voting")]:
        check(f"Part B: {label} matches exact enumeration ({len(kinds)} problems)", worst[m] <= tol,
              f"max |diff| {worst[m]:.4f}")


def test_part_a():
    n_pool, k, nv = 8, 6, 4
    az.K, az.NV = k, nv
    az.S_GRID, az.V_GRID, az.S_GRID_SC = [1, 2, 4, 6], [1, 2, 4], [1, 2, 4, 8]
    rng = np.random.default_rng(777)
    n_runs = 300
    worst_b = worst_z = 0.0
    for t in range(8):
        answers, correct, verdicts = make_problem(rng, n_pool, nv, "binary" if t < 6 else "dyadic")
        verd = verdicts[:k]
        ex_b = exact_bon_first_v(answers[:k], correct[:k], verd, az.S_GRID, az.V_GRID)
        ex_s = exact_sc_pool(answers, correct, az.S_GRID_SC)
        runs = [az.repro_problem(answers, correct, verd, np.random.default_rng(50 * t + r)) for r in range(n_runs)]
        for key, val in ex_b.items():
            worst_b = max(worst_b, abs(val - np.mean([r["bon"][key] for r in runs])))
        for s, val in ex_s.items():
            # repro_problem uses 25 repetitions per call, and 1 when S is the whole pool
            reps = n_runs * (1 if s == n_pool else 25)
            se = np.sqrt(val * (1 - val) / reps)
            worst_z = max(worst_z, (abs(val - np.mean([r["sc"][s] for r in runs])) - 0.002) / max(se, 1e-9))
    check("Part A: Best-of-N estimator matches exact enumeration", worst_b <= 0.01, f"max |diff| {worst_b:.4f}")
    check("Part A: SC from the full pool matches exact enumeration", worst_z <= 5,
          f"largest deviation {max(worst_z, 0):.1f} standard errors")


def test_helpers():
    check("cost(S, V) = S(1 + 2V)", az.cost(4, 8) == 68 and az.cost(1, 1) == 3 and az.cost(64, 8) == 1088)
    table = {(1, 1): 0.20, (2, 1): 0.55, (1, 2): 0.30, (3, 1): 0.40, (1, 4): 0.50}  # costs 3, 6, 5, 9, 9
    pts = az.genrm_points(table)
    check("genrm_points keeps the best config at each cost", pts == {3: 0.20, 6: 0.55, 5: 0.30, 9: 0.50})
    check("envelope = best accuracy at cost <= C", az.envelope(pts) == {3: 0.20, 5: 0.30, 6: 0.55, 9: 0.55})
    sc = {1: 0.30, 2: 0.40, 4: 0.50}
    check("interp_log interpolates in log2(cost), flat beyond the ends",
          abs(az.interp_log(sc, 3) - (0.40 + 0.10 * (np.log2(3) - 1))) < 1e-12
          and az.interp_log(sc, 64) == 0.50 and az.interp_log(sc, 0.5) == 0.30)
    check("crossover = first budget where the GenRM envelope reaches SC", az.crossover(sc, table) == 6)
    check("crossover is None when GenRM never reaches SC", az.crossover({1: 0.9, 2: 0.95}, table) is None)
    check("sc_peak_match = cost to reach SC's best / SC's cost", az.sc_peak_match(sc, table) == 1.5)

    x = np.array([[1.0, 0.0, np.nan, 1.0], [np.nan] * 4, [0.0, 0.0, 0.0, np.nan]])
    check("solution_scores ignores missing verdicts, all-missing -> 0",
          np.allclose(az.solution_scores(x), [2 / 3, 0.0, 0.0]))

    vals = np.tile(np.array([[3.0, 5.0, 5.0, -1e18, 5.0]]), (60000, 1))
    picks = np.bincount(az.argmax_random_ties(vals, np.random.default_rng(0)), minlength=5) / 60000
    check("argmax_random_ties picks only maxima, uniformly",
          picks[0] == 0 and picks[3] == 0 and np.all(np.abs(picks[[1, 2, 4]] - 1 / 3) < 0.01))

    rng = np.random.default_rng(1)
    ok = True
    for _ in range(20):
        n = int(rng.integers(3, 9))
        c = rng.random(n) < 0.5
        for kk in range(1, n + 1):
            brute = np.mean([c[min(sub)] for sub in itertools.combinations(range(n), kk)])
            ok &= abs(brute - az.verifier_at_k(c, kk)) < 1e-9
    check("verifier_at_k (Best-of-k formula) equals brute force", ok)


def test_answer_extraction():
    s = "We compute it.\nFinal Answer: The final answer is $\\frac{1}{2}$. I hope it is correct.\n\n"
    check("extract_answer reads the 'Final Answer' line", mg.extract_answer(s) == "\\frac{1}{2}")
    check("no 'Final Answer' line -> invalid", mg.is_invalid(mg.extract_answer("The answer is 5.")))
    check("gt_answer takes the last \\boxed{}",
          mg.gt_answer("so $x=\\boxed{3}$ and thus $\\boxed{\\frac{1}{2}}.$") == "\\frac{1}{2}")
    check("gt_answer strips a trailing .0", mg.gt_answer(12.0) == "12")
    check("cheap_correct: equal strings and 0.5 == \\frac{1}{2}",
          mg.cheap_correct("24", "24") and mg.cheap_correct("0.5", "\\frac{1}{2}") and not mg.cheap_correct("23", "24"))


# ---------------------------------------------------------------- against the authors' functions


def load_functions(path, names, extra=None):
    """Exec only the named top-level functions of a file, so its other imports are not needed."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    ns = {"re": re, "np": np, **(extra or {})}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_against_authors(path):
    import scipy.special

    au = load_functions(path, {"check_solution_status", "extract_final_verification",
                               "extract_final_verification_from_logprobs", "verification_extraction_wrapper",
                               "is_invalid_answer", "verifier_at_k"}, {"scsp": scipy.special})
    heads = ["", "The solution is right.\n\n", "Step 1 is wrong.\nIs the answer correct? maybe\n", "## Grade\n"]
    qs = ["Verification: Is the answer correct (Yes/No)? ", "**Verification: Is the answer correct (Yes/No)?** ",
          "Is the solution correct? ", "is the ANSWER correct (yes/no)", "Is the answer correct (Yes/No)?\n",
          "Solution status: ", "Status: [", "Assessment: (", "Final verdict: "]
    tails = ["Yes", "No", "Yes**", "**No**", "\\boxed{Yes}", "\\text{No}.", "$\\boxed{\\text{yes}}$", "X", "",
             "Not sure", "CORRECT]", "incorrect)", "correct", "Yes\n\nExtra text after", "No, because 2+2=4", "none",
             "Yes or No"]
    texts = [h + q + t for h in heads for q in qs for t in tails] + ["", "   ", "yes", "no"]
    same = sum(au["extract_final_verification"](t) == mg.extract_verdict(t) for t in texts)
    check("extract_verdict == authors' extract_final_verification", same == len(texts), f"{same}/{len(texts)} strings")

    # hybrid_score is exec'd from the file because importing load_data needs PyYAML
    tm = load_functions(SRC / "load_data.py", {"hybrid_score"}, {"mg": mg})
    ok, n = True, 0
    for p_yes in (-1, 0, 0.0, 1e-9, 0.3, 1.0):
        for p_no in (-1, 0, 0.2, 1.0):
            for t in ("Is the answer correct (Yes/No)? Yes", "Is the answer correct (Yes/No)? No", "nothing here"):
                ver = {"p(yes)": p_yes, "p(no)": p_no, "verification": t}
                a = au["verification_extraction_wrapper"](ver, True, False)
                a = np.nan if a is None else float(a)
                b = tm["hybrid_score"](ver)
                n += 1
                ok &= (np.isnan(a) and np.isnan(b)) or a == b
    check("hybrid_score == authors' verification_extraction_wrapper(use_hybrid=True)", ok, f"{n} cases")

    ans = ["[invalidanswer]", "", "42", "invalidanswer", " ", "\\frac{1}{2}"]
    check("is_invalid == authors' is_invalid_answer", all(au["is_invalid_answer"](a) == mg.is_invalid(a) for a in ans))

    rng = np.random.default_rng(2)
    ok = True
    for _ in range(20):
        n = int(rng.integers(3, 40))
        c = (rng.random(n) < 0.5).astype(float)
        for kk in (1, 2, n // 2 or 1, n):
            ok &= abs(au["verifier_at_k"](list(c), kk) - az.verifier_at_k(c, kk)) < 1e-6
    check("verifier_at_k == authors' verifier_at_k", ok)


def find_authors_eval():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    found = sorted((ROOT / "external").glob("**/llmonk/evaluate/eval_utils.py"))
    return found[0] if found else None


if __name__ == "__main__":
    test_helpers()
    test_answer_extraction()
    authors = find_authors_eval()
    if authors and authors.exists():
        test_against_authors(authors)
    else:
        print("SKIP  comparison with the authors' functions (no eval_utils.py given or found under external/)")
    test_part_a()
    test_part_b()
    print("\n" + ("ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)
