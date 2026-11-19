"""Summarize the Monte Carlo seed check: seed 0 = results/<model>/, seeds 1-4 = results/seeds/<model>_seed<k>/.

Prints, per setting, the mean and standard deviation over the 5 seeds of the key Part B quantities,
and writes results/seeds/seed_summary.json.

Usage:  python src/summarize_seeds.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["llama8b", "qwen7b", "phase2"]
SEEDS = [0, 1, 2, 3, 4]


def load(model, seed):
    path = ROOT / "results" / model / "summary.json" if seed == 0 else \
        ROOT / "results" / "seeds" / f"{model}_seed{seed}" / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def key_numbers(s):
    f = s["fix1"]
    d = f["wsc_minus_bon_same_SV"]
    k = max(int(x) for x in f["sc"])  # largest S in this setting's grid
    return {
        "sc_best": max(f["sc"].values()),
        "bon_best": max(f["bon"].values()),
        "wsc_best": max(f["wsc"].values()),
        "crossover_bon": f["crossover_point_estimate"]["bon"],
        "crossover_wsc": f["crossover_point_estimate"]["wsc"],
        "gain_S8_V1": d["S8_V1"]["mean"],
        f"gain_S{k}_V1": d[f"S{k}_V1"]["mean"],
    }


def main():
    out = {}
    for m in MODELS:
        runs = [(k, load(m, k)) for k in SEEDS]
        runs = [(k, s) for k, s in runs if s is not None]
        if not runs:
            continue
        nums = [key_numbers(s) for _, s in runs]
        out[m] = {"seeds": [k for k, _ in runs], "per_seed": nums, "mean_sd": {}}
        print(f"\n{m}: seeds {[k for k, _ in runs]}")
        for key in nums[0]:
            vals = [n[key] for n in nums]
            if any(v is None for v in vals):
                out[m]["mean_sd"][key] = {"values": vals}
                print(f"  {key:15s} {vals}")
                continue
            arr = np.array(vals, dtype=float)
            scale = 100 if not key.startswith("crossover") else 1
            out[m]["mean_sd"][key] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                                      "values": vals}
            print(f"  {key:15s} {scale * arr.mean():8.2f} +- {scale * (arr.std(ddof=1) if len(arr) > 1 else 0):.2f}"
                  f"   {[round(scale * v, 1) for v in vals]}")
    dest = ROOT / "results" / "seeds" / "seed_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
