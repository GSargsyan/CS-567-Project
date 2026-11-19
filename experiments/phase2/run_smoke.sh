#!/usr/bin/env bash
# Smoke test of the whole pipeline with a tiny ungated model (fits the a100-10 slice).
# Checks that the code runs end to end and writes well-formed outputs; the numbers are meaningless.
set -euo pipefail
cd "$(dirname "$0")"
source /workspace/env.sh
source /workspace/venv/bin/activate

TINY=Qwen/Qwen2.5-0.5B-Instruct
python build_problems.py
python gen_solutions.py --model "$TINY" --n 4 --limit 3 --chunk 3 --gpu-mem 0.6 \
    --out outputs/smoke_solutions.jsonl
python gen_verifications.py --model "$TINY" --k 4 --v 2 --chunk 6 --gpu-mem 0.6 \
    --solutions outputs/smoke_solutions.jsonl --out outputs/smoke_verifications.jsonl
python check_outputs.py --solutions outputs/smoke_solutions.jsonl --verifications outputs/smoke_verifications.jsonl
echo "SMOKE TEST OK"
