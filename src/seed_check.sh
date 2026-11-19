#!/usr/bin/env bash
# Robustness of the Fix 1 comparison to the Monte Carlo seed: re-run Part B with seeds 1..4
# (seed 0 = the main results in results/<model>/), 200 repetitions and 500 bootstrap resamples each.
# Output: results/seeds/<model>_seed<k>/summary.json; summarize with src/summarize_seeds.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
for m in llama8b qwen7b phase2; do
  for k in 1 2 3 4; do
    $PY src/analyze.py --model "$m" --seed "$k" --skip-repro --boot 500 --out "results/seeds/${m}_seed${k}" > /dev/null
    echo "done $m seed $k"
  done
done
