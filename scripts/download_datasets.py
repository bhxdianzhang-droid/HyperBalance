from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List


def _fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def _fetch_json(url: str, timeout: int = 30):
    return json.loads(_fetch_text(url, timeout=timeout))


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] Saved {len(rows)} rows -> {path}")


def _extract_boxed(solution: str) -> str:
    idx = solution.rfind("\\boxed{")
    if idx == -1:
        return solution.strip()
    start = idx + len("\\boxed{")
    depth = 1
    out = []
    for ch in solution[start:]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out).strip()


def download_dataset(name: str, out_dir: Path, max_rows: int = 500) -> None:
    ds_name = name.lower()
    target = out_dir / f"{ds_name}.jsonl"
    if target.is_file() and target.stat().st_size > 1024:
        print(f"[SKIP] {target} already exists.")
        return

    rows: List[Dict] = []

    if ds_name == "aqua":
        lines = _fetch_text("https://raw.githubusercontent.com/google-deepmind/AQuA/master/test.json").splitlines()
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            ex = json.loads(ln)
            opts = " ".join(ex["options"])
            rows.append(
                {
                    "id": f"aqua_{i}",
                    "question": f"{ex['question']}\nOptions: {opts}",
                    "answer": ex["correct"].strip().upper(),
                    "subject": "algebra",
                }
            )

    elif ds_name == "svamp":
        data = _fetch_json("https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json")
        for i, ex in enumerate(data):
            q = f"{ex.get('Body', '').strip()} {ex.get('Question', '').strip()}".strip()
            ans = ex["Answer"]
            ans_s = str(int(ans)) if isinstance(ans, float) and ans.is_integer() else str(ans).strip()
            rows.append({"id": f"svamp_{i}", "question": q, "answer": ans_s, "subject": "arithmetic"})

    elif ds_name == "multiarith":
        data = _fetch_json(
            "https://raw.githubusercontent.com/kojima-takeshi188/zero_shot_cot/main/dataset/MultiArith/MultiArith.json"
        )
        for i, ex in enumerate(data):
            ans = ex["lSolutions"][0]
            ans_s = str(int(ans)) if isinstance(ans, float) and ans.is_integer() else str(ans).strip()
            rows.append({"id": f"multiarith_{i}", "question": ex["sQuestion"].strip(), "answer": ans_s, "subject": "arithmetic"})

    elif ds_name == "gsm8k":
        try:
            lines = _fetch_text("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl").splitlines()
            for i, ln in enumerate(lines):
                if not ln.strip():
                    continue
                ex = json.loads(ln)
                ans = ex["answer"].split("####")[-1].replace(",", "").strip()
                rows.append({"id": f"gsm8k_{i}", "question": ex["question"], "answer": ans})
        except Exception:
            from datasets import load_dataset

            ds = load_dataset("openai/gsm8k", "main", split="test")
            for i, ex in enumerate(ds):
                ans = ex["answer"].split("####")[-1].replace(",", "").strip()
                rows.append({"id": f"gsm8k_{i}", "question": ex["question"], "answer": ans})

    elif ds_name == "humaneval":
        try:
            import gzip

            req = urllib.request.Request(
                "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                raw_text = gzip.decompress(r.read()).decode("utf-8")
            for ln in raw_text.splitlines():
                if not ln.strip():
                    continue
                ex = json.loads(ln)
                rows.append(
                    {
                        "task_id": ex.get("task_id"),
                        "prompt": ex["prompt"],
                        "entry_point": ex["entry_point"],
                        "test": ex["test"],
                        "canonical_solution": ex.get("canonical_solution", ""),
                    }
                )
        except Exception:
            from datasets import load_dataset

            ds = load_dataset("openai/openai_humaneval", split="test")
            for ex in ds:
                rows.append(
                    {
                        "task_id": ex["task_id"],
                        "prompt": ex["prompt"],
                        "entry_point": ex["entry_point"],
                        "test": ex["test"],
                        "canonical_solution": ex.get("canonical_solution", ""),
                    }
                )

    elif ds_name == "math":
        hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        lines = _fetch_text(f"{hf_base}/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl").splitlines()
        for i, ln in enumerate(lines[:max_rows]):
            if not ln.strip():
                continue
            ex = json.loads(ln)
            ans = str(ex.get("answer") or _extract_boxed(ex.get("solution", ""))).strip()
            rows.append(
                {
                    "id": f"math_{i}",
                    "question": ex["problem"],
                    "answer": ans,
                    "subject": str(ex.get("subject", "")),
                    "difficulty": f"Level {ex.get('level', '')}",
                }
            )

    elif ds_name == "mmlu":
        letters = ["A", "B", "C", "D"]
        for offset in range(0, max_rows, 100):
            url = f"https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config=all&split=test&offset={offset}&length=100"
            data = _fetch_json(url)
            for item in data["rows"]:
                ex = item["row"]
                opts = "\n".join(f"({letters[j]}) {c}" for j, c in enumerate(ex["choices"]))
                rows.append(
                    {
                        "id": f"mmlu_{item['row_idx']}",
                        "question": f"Subject: {ex['subject'].replace('_', ' ')}\n{ex['question']}\n{opts}",
                        "answer": letters[int(ex["answer"])],
                        "subject": ex["subject"],
                    }
                )

    elif ds_name == "scienceqa":
        letters = ["A", "B", "C", "D", "E"]
        for offset in range(0, max_rows * 2, 100):
            if len(rows) >= max_rows:
                break
            url = f"https://datasets-server.huggingface.co/rows?dataset=derek-thomas%2FScienceQA&config=default&split=test&offset={offset}&length=100"
            data = _fetch_json(url)
            for item in data["rows"]:
                ex = item["row"]
                if ex.get("image") is not None:
                    continue
                choices = ex.get("choices", [])
                if len(choices) < 2 or len(choices) > 4:
                    continue
                hint = (ex.get("hint") or "").strip()
                opts = "\n".join(f"({letters[j]}) {c}" for j, c in enumerate(choices))
                q = (f"Context: {hint}\n" if hint else "") + f"{ex['question']}\n{opts}"
                rows.append(
                    {
                        "id": f"scienceqa_{item['row_idx']}",
                        "question": q,
                        "answer": letters[int(ex["answer"])],
                        "subject": ex.get("subject", "science"),
                    }
                )
                if len(rows) >= max_rows:
                    break
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    _write_jsonl(target, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download normalized benchmark datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["gsm8k", "humaneval", "aqua", "svamp", "multiarith", "mmlu", "scienceqa", "math"],
    )
    parser.add_argument("--output-dir", type=str, default="datasets")
    parser.add_argument("--max-rows", type=int, default=500)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    for ds in args.datasets:
        try:
            download_dataset(ds, out_dir, max_rows=args.max_rows)
        except Exception as exc:
            print(f"[WARN] Failed to download {ds}: {exc}")


if __name__ == "__main__":
    main()
