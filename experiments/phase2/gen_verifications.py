"""Step 2: verify the first K solutions of every problem, V times each, with the GenRM-FT verifier.

Each output line: {id, k: solution index, verifications: [{verification, p(yes), p(no)}]*V, model, settings}.
One line per (problem, solution) pair, so a crash loses at most one chunk. Resumable.

The released verifier stores float32 weights (32 GB); it is loaded in bfloat16 (16 GB) to fit one A100.

Usage:
  python gen_verifications.py --model sc-genrm-scaling/llama_3.1_8b_genrm_ft --k 64 --v 8
  python gen_verifications.py --model Qwen/Qwen2.5-0.5B-Instruct --k 4 --v 2 \\
      --solutions outputs/smoke_solutions.jsonl --out outputs/smoke_verifications.jsonl
"""

import argparse
import time

from vllm import LLM, SamplingParams

from common import OUT_DIR, VERIFICATION_SETTINGS, append_jsonl, chunks, extract_p_yes, read_jsonl, \
    verification_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sc-genrm-scaling/llama_3.1_8b_genrm_ft")
    ap.add_argument("--solutions", default=str(OUT_DIR / "solutions.jsonl"))
    ap.add_argument("--out", default=str(OUT_DIR / "verifications.jsonl"))
    ap.add_argument("--k", type=int, default=64, help="verify the first K solutions per problem")
    ap.add_argument("--v", type=int, default=8, help="verifications per solution")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--chunk", type=int, default=256, help="(problem, solution) pairs per vLLM call")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sols = read_jsonl(args.solutions)[: args.limit]
    done = {(r["id"], r["k"]) for r in read_jsonl(args.out)}
    pairs = [(s, k) for s in sols for k in range(min(args.k, len(s["samples"]))) if (s["id"], k) not in done]
    print(f"{len(sols)} problems, {len(done)} pairs done, {len(pairs)} pairs to go", flush=True)
    if not pairs:
        return

    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, seed=args.seed)
    tok = llm.get_tokenizer()
    params = SamplingParams(n=args.v, seed=args.seed, **VERIFICATION_SETTINGS)
    settings = {**VERIFICATION_SETTINGS, "n": args.v, "seed": args.seed, "dtype": args.dtype,
                "max_model_len": args.max_model_len}

    t0, n_tok, n_pairs = time.time(), 0, 0
    for batch in chunks(pairs, args.chunk):
        prompts = [verification_prompt(tok, s["question"], s["samples"][k]) for s, k in batch]
        outs = llm.generate(prompts, params)
        rows = []
        for (s, k), prompt, o in zip(batch, prompts, outs):
            vs = []
            for c in o.outputs:
                n_tok += len(c.token_ids)
                p_yes, p_no = extract_p_yes(c.logprobs, tok)
                vs.append({"verification": c.text, "p(yes)": p_yes, "p(no)": p_no})
            rows.append({"id": s["id"], "k": k, "prompt": prompt, "verifications": vs,
                         "model": args.model, "settings": settings})
        append_jsonl(args.out, rows)
        n_pairs += len(batch)
        el = time.time() - t0
        eta = el / n_pairs * (len(pairs) - n_pairs)
        print(f"  {n_pairs}/{len(pairs)} pairs; {n_tok / el:.0f} output tok/s; "
              f"elapsed {el / 60:.1f} min; ETA {eta / 3600:.1f} h", flush=True)
    print(f"done: {n_tok} output tokens in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
