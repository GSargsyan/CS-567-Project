"""Parse the authors' released MATH128 solutions and GenRM-FT verifications into one cache.

Output: data/processed/<model>_math128.pkl, a dict with
  answers      list[128] of list[str]   normalized final answer of every solution (16384 each)
  correct      list[128] of np.bool_    correctness of every solution
  gt           list[128] of str         normalized ground-truth answer
  verdicts     np.ndarray [128, 256, 32] 1.0 = Yes, 0.0 = No, nan = no verdict found (text)
  hybrid       np.ndarray [128, 256, 32] authors' "hybrid" score: p(yes) if recorded, else
               1 - p(no) if recorded, else the text verdict (used for Qwen in the paper)
  aligned      np.ndarray [128, 256] bool  verification prompt contains samples[k]

Verification k of problem p is assumed to be about samples[k] of problem p (the authors'
code assumes this). `aligned` checks it.

Usage:  python src/load_data.py [--model llama8b|qwen7b]
"""

import argparse
import functools

import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import mathgrade as mg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "llama8b": (ROOT / "data" / "solutions" / "Llama-3.1-8B-Instruct", ROOT / "data" / "verifications" / "data"),
    "qwen7b": (ROOT / "data" / "qwen" / "solutions" / "Qwen2.5-7B-Instruct", ROOT / "data" / "qwen" / "verifications" / "data"),
}

N_PROBLEMS = 128
N_VERIFIED = 256
N_VERIFS = 32
SYMPY_TIMEOUT = 5.0  # seconds, same as the original signal.alarm timeout
N_WORKERS = min(8, max(1, (os.cpu_count() or 2) - 1))  # more workers ran out of RAM on a 16 GB laptop

Loader = yaml.CSafeLoader


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=Loader)


def hybrid_score(ver):
    """Authors' verification_extraction_wrapper with use_hybrid=True."""
    p_yes, p_no = ver.get("p(yes)", -1), ver.get("p(no)", -1)
    lp = p_yes if p_yes != -1 else (1 - p_no if p_no != -1 else None)
    if lp:  # note: a probability of exactly 0 is falsy and falls back to the text verdict
        return float(lp)
    t = mg.extract_verdict(ver["verification"])
    return np.nan if t is None else float(t)


def load_problem(p, sol_dir, ver_dir):
    sol = load_yaml(sol_dir / f"{p}.yaml")
    samples = sol["samples"]
    answers = [mg.extract_answer(s) for s in samples]
    gt = mg.gt_answer(sol["gt_answer"])

    verdicts = np.full((N_VERIFIED, N_VERIFS), np.nan)
    hybrid = np.full((N_VERIFIED, N_VERIFS), np.nan)
    aligned = np.zeros(N_VERIFIED, dtype=bool)
    n_verifs_found = []
    for k in range(N_VERIFIED):
        v = load_yaml(ver_dir / f"problem_{p}" / f"solution_{k}.yaml")
        # The verification prompt embeds the solution text; check it is samples[k].
        snippet = samples[k].strip()[:300]
        aligned[k] = snippet in v["prompt"]
        vs = v["verifications"]
        n_verifs_found.append(len(vs))
        for j, ver in enumerate(vs[:N_VERIFS]):
            verdict = mg.extract_verdict(ver["verification"])
            if verdict is not None:
                verdicts[k, j] = 1.0 if verdict else 0.0
            hybrid[k, j] = hybrid_score(ver)
    return {
        "p": p,
        "answers": answers,
        "gt": gt,
        "verdicts": verdicts,
        "hybrid": hybrid,
        "aligned": aligned,
        "min_verifs": min(n_verifs_found),
        "n_samples": len(samples),
    }


def _sympy_worker(args):
    pred, gt = args
    return mg.minerva_is_equiv(pred, gt)


def build_correctness(problems):
    """Correctness per distinct (answer, gt) pair: cheap string checks, then sympy with a timeout."""
    pairs = set()
    cheap = {}
    for pr in problems:
        gt = pr["gt"]
        for a in set(pr["answers"]):
            key = (a, gt)
            if key in cheap:
                continue
            ok = mg.cheap_correct(a, gt)
            cheap[key] = ok
            if not ok and not mg.is_invalid(a):
                pairs.add(key)
    pairs = sorted(pairs)
    print(f"  {len(cheap)} distinct (answer, gt) pairs; {len(pairs)} need a sympy check")

    sym = {}
    timeouts = 0
    pool = mp.Pool(N_WORKERS)
    pending = [(key, pool.apply_async(_sympy_worker, (key,))) for key in pairs]
    for i, (key, res) in enumerate(pending):
        try:
            sym[key] = res.get(timeout=SYMPY_TIMEOUT)
        except mp.TimeoutError:
            # A stuck worker blocks the pool; restart it and resubmit what is left.
            sym[key] = False
            timeouts += 1
            pool.terminate()
            pool = mp.Pool(N_WORKERS)
            pending[i + 1 :] = [(k, pool.apply_async(_sympy_worker, (k,))) for k, _ in pending[i + 1 :]]
        if (i + 1) % 2000 == 0:
            print(f"  sympy {i + 1}/{len(pending)}")
    pool.terminate()
    print(f"  sympy timeouts (counted as wrong, as in the original): {timeouts}")

    def correct(a, gt):
        return cheap[(a, gt)] or sym.get((a, gt), False)

    return correct, {"n_pairs": len(cheap), "n_sympy": len(pairs), "n_timeouts": timeouts,
                     "n_sympy_true": int(sum(sym.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="llama8b")
    args = ap.parse_args()
    sol_dir, ver_dir = MODELS[args.model]
    OUT = ROOT / "data" / "processed" / f"{args.model}_math128.pkl"

    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Loading problems ...")
    with mp.Pool(N_WORKERS) as pool:
        problems = []
        for i, pr in enumerate(pool.imap(functools.partial(load_problem, sol_dir=sol_dir, ver_dir=ver_dir), range(N_PROBLEMS))):
            problems.append(pr)
            if (i + 1) % 16 == 0:
                print(f"  {i + 1}/{N_PROBLEMS} problems loaded ({time.time() - t0:.0f}s)")
    problems.sort(key=lambda d: d["p"])

    print("Grading answers ...")
    correct_fn, grade_stats = build_correctness(problems)

    data = {
        "answers": [pr["answers"] for pr in problems],
        "gt": [pr["gt"] for pr in problems],
        "correct": [np.array([correct_fn(a, pr["gt"]) for a in pr["answers"]]) for pr in problems],
        "verdicts": np.stack([pr["verdicts"] for pr in problems]),
        "hybrid": np.stack([pr["hybrid"] for pr in problems]),
        "aligned": np.stack([pr["aligned"] for pr in problems]),
        "grade_stats": grade_stats,
    }
    with open(OUT, "wb") as f:
        pickle.dump(data, f)

    n_samples = {pr["n_samples"] for pr in problems}
    min_verifs = min(pr["min_verifs"] for pr in problems)
    v = data["verdicts"]
    print(f"\nSaved {OUT} ({time.time() - t0:.0f}s)")
    print(f"solutions per problem: {n_samples}; min verifications per solution: {min_verifs}")
    print(f"aligned (verification k is about samples[k]): {data['aligned'].mean():.4f}")
    h = data["hybrid"]
    print(f"verdicts: yes {np.nanmean(v):.3f} of found; missing {np.isnan(v).mean():.4f}")
    print(f"hybrid scores: mean {np.nanmean(h):.3f}; missing {np.isnan(h).mean():.4f}; "
          f"non-binary {np.mean((h > 0) & (h < 1)):.3f}")
    print(f"per-sample accuracy (all solutions): {np.mean([c.mean() for c in data['correct']]):.4f}")
    print(f"grading: {grade_stats}")


if __name__ == "__main__":
    main()
