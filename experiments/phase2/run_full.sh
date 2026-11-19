#!/usr/bin/env bash
# Phase 2 generation on a full A100 (40 GB). Run inside tmux:  tmux new -s phase2 'bash run_full.sh'
# Both steps are resumable: rerunning skips finished problems / (problem, solution) pairs.
#
#   step 1: Llama-3.1-8B-Instruct, N solutions for each of the 489 problems
#   step 2: the authors' GenRM-FT verifier, V verifications for the first K solutions of each problem
#
# Optional overrides: N=128 K=64 V=8 LIMIT=20 bash run_full.sh   (LIMIT=20 is the timing run)
set -euo pipefail
cd "$(dirname "$0")"
source /workspace/env.sh
source /workspace/venv/bin/activate

N=${N:-128}; K=${K:-64}; V=${V:-8}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
mkdir -p outputs

python build_problems.py
echo "== step 1: solutions (N=$N) $(date)"
python gen_solutions.py --model meta-llama/Llama-3.1-8B-Instruct --n "$N" $LIMIT_ARG 2>&1 | tee -a outputs/log_solutions.log
# No volume: the root disk may not hold both models (Llama ~16 GB + float32 verifier ~32 GB).
# If free space is short, drop the generator from the HF cache before downloading the verifier
# (a later resume of step 1 simply re-downloads it).
FREE_GB=$(df -BG --output=avail "$(python -c 'from huggingface_hub import constants; print(constants.HF_HUB_CACHE)' | xargs dirname)" | tail -1 | tr -dc 0-9)
if [ "$FREE_GB" -lt 40 ] && [ "${KEEP_GENERATOR:-0}" != 1 ]; then
    echo "only ${FREE_GB} GB free: removing the Llama cache before the verifier download"
    rm -rf "$(python -c 'from huggingface_hub import constants; print(constants.HF_HUB_CACHE)')/models--meta-llama--Llama-3.1-8B-Instruct"
fi
df -h / | tail -1
echo "== step 2: verifications (K=$K, V=$V) $(date)"
python gen_verifications.py --model sc-genrm-scaling/llama_3.1_8b_genrm_ft --k "$K" --v "$V" $LIMIT_ARG 2>&1 | tee -a outputs/log_verifications.log
python check_outputs.py | tee outputs/check.log
echo "== ALL DONE $(date)"
