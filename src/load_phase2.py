"""Parse Phase 2 outputs (fresh MATH-500 problems) into the same cache format as load_data.py.

Input:  experiments/phase2/outputs/solutions.jsonl      one line per problem: samples[N]
        experiments/phase2/outputs/verifications.jsonl  one line per (problem id, solution k): verifications[V]
Output: data/processed/phase2_math489.pkl with the keys analyze.py reads:
  answers, correct, gt                  per problem, all N solutions
  verdicts, hybrid  [P, K, V]           text / hybrid scores for the first K solutions
  aligned           [P, K]              verification prompt contains samples[k]
  ids                                   problem ids kept

Only problems with all K solutions verified V times are kept (so a partial run, such as the
20-problem timing run, gives a smaller but complete set).

Usage:  python src/load_phase2.py [--solutions ...] [--verifications ...] [--out ...]
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import load_data as ld  # noqa: E402
import mathgrade as mg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "experiments" / "phase2" / "outputs"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solutions", default=str(OUTPUTS / "solutions.jsonl"))
    ap.add_argument("--verifications", default=str(OUTPUTS / "verifications.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "phase2_math489.pkl"))
    args = ap.parse_args()
    t0 = time.time()

    sols = {r["id"]: r for r in read_jsonl(args.solutions)}
    by_problem = defaultdict(dict)
    for r in read_jsonl(args.verifications):
        by_problem[r["id"]][r["k"]] = r  # a resumed run may repeat a pair; the last one wins

    # K and V = the most common shape (the run's settings); keep problems that are complete.
    K = max((len(v) for v in by_problem.values()), default=0)
    V = max((len(r["verifications"]) for v in by_problem.values() for r in v.values()), default=0)
    keep = sorted(p for p, v in by_problem.items()
                  if p in sols and set(range(K)) <= set(v) and all(len(v[k]["verifications"]) >= V for k in range(K)))
    print(f"{len(sols)} problems with solutions, {len(by_problem)} with verifications; "
          f"K={K}, V={V}; complete: {len(keep)}")
    if not keep:
        sys.exit("nothing complete to analyze")

    problems = []
    for p in keep:
        s, vers = sols[p], by_problem[p]
        samples = s["samples"]
        verdicts = np.full((K, V), np.nan)
        hybrid = np.full((K, V), np.nan)
        aligned = np.zeros(K, dtype=bool)
        for k in range(K):
            aligned[k] = samples[k].strip()[:300] in vers[k]["prompt"]
            for j, ver in enumerate(vers[k]["verifications"][:V]):
                t = mg.extract_verdict(ver["verification"])
                if t is not None:
                    verdicts[k, j] = 1.0 if t else 0.0
                hybrid[k, j] = ld.hybrid_score(ver)
        problems.append({"p": p, "answers": [mg.extract_answer(x) for x in samples],
                         "gt": mg.gt_answer(s["gt_answer"]), "verdicts": verdicts, "hybrid": hybrid,
                         "aligned": aligned, "n_samples": len(samples)})

    print("Grading answers ...")
    correct_fn, grade_stats = ld.build_correctness(problems)
    data = {
        "ids": [pr["p"] for pr in problems],
        "answers": [pr["answers"] for pr in problems],
        "gt": [pr["gt"] for pr in problems],
        "correct": [np.array([correct_fn(a, pr["gt"]) for a in pr["answers"]]) for pr in problems],
        "verdicts": np.stack([pr["verdicts"] for pr in problems]),
        "hybrid": np.stack([pr["hybrid"] for pr in problems]),
        "aligned": np.stack([pr["aligned"] for pr in problems]),
        "grade_stats": grade_stats,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(data, f)

    v, h = data["verdicts"], data["hybrid"]
    print(f"\nSaved {args.out} ({time.time() - t0:.0f}s)")
    print(f"solutions per problem: {sorted({pr['n_samples'] for pr in problems})}")
    print(f"aligned (verification k is about samples[k]): {data['aligned'].mean():.4f}")
    print(f"verdicts: yes {np.nanmean(v):.3f} of found; missing {np.isnan(v).mean():.4f}")
    print(f"hybrid scores: mean {np.nanmean(h):.3f}; missing {np.isnan(h).mean():.4f}")
    print(f"per-sample accuracy (all solutions): {np.mean([c.mean() for c in data['correct']]):.4f}")
    print(f"grading: {grade_stats}")


if __name__ == "__main__":
    main()
