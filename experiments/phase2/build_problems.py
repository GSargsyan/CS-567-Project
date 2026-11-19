"""Fresh problem set: MATH-500 minus any problem that is also in the paper's MATH128.

Writes outputs/problems.jsonl with fields: id, unique_id, level, subject, question, gt_answer
(gt_answer is the full reference solution, as in the authors' files; the grader extracts \\boxed{}).

Usage:  python build_problems.py
"""

from datasets import load_dataset

from common import OUT_DIR, append_jsonl


def norm(s):
    return " ".join(s.split())


def main():
    out = OUT_DIR / "problems.jsonl"
    if out.exists():
        print(f"{out} exists, leaving it as is")
        return
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m128 = load_dataset("nishadsinghi/MATH128", split="test")
    seen = {norm(x["problem"]) for x in m128}
    rows = []
    for x in m500:
        if norm(x["problem"]) in seen:
            continue
        rows.append({
            "id": len(rows),
            "unique_id": x["unique_id"],
            "level": x["level"],
            "subject": x["subject"],
            "question": x["problem"],
            "gt_answer": x["solution"],
        })
    append_jsonl(out, rows)
    print(f"wrote {len(rows)} problems to {out} ({len(m500) - len(rows)} overlapped with MATH128)")


if __name__ == "__main__":
    main()
