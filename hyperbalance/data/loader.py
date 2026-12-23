from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class BenchmarkSample:

    sample_id: str
    dataset: str
    question: str
    answer: str
    test_code: str = ""
    entry_point: str = ""
    subject: str = ""
    difficulty: str = ""


def _read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_benchmark(
    dataset: str,
    data_dir: str | Path = "datasets",
    *,
    train_size: int = 40,
    eval_size: int = 100,
    seed: int = 42,
) -> Tuple[List[BenchmarkSample], List[BenchmarkSample]]:
    ds = dataset.lower()
    base = Path(data_dir)
    candidates = [
        base / f"{ds}.jsonl",
        base / ds / f"{ds}.jsonl",
        base / ds / f"{ds}-py.jsonl",
    ]
    found: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(
            f"Dataset '{dataset}' not found under {base}. "
            f"Run `python scripts/download_datasets.py --datasets {ds} --output-dir {base}` first."
        )

    raw_rows = _read_jsonl(found)
    samples: List[BenchmarkSample] = []

    for idx, row in enumerate(raw_rows):
        if ds == "humaneval":
            samples.append(
                BenchmarkSample(
                    sample_id=str(row.get("task_id") or row.get("name") or f"humaneval_{idx}"),
                    dataset=ds,
                    question=str(row["prompt"]),
                    answer=str(row.get("canonical_solution", "")),
                    test_code=str(row["test"]),
                    entry_point=str(row.get("entry_point", "")),
                )
            )
        elif ds == "gsm8k":
            ans_raw = str(row["answer"])
            ans = ans_raw.split("####")[-1].replace(",", "").strip() if "####" in ans_raw else ans_raw.strip()
            samples.append(
                BenchmarkSample(
                    sample_id=str(row.get("id", f"gsm8k_{idx}")),
                    dataset=ds,
                    question=str(row["question"]),
                    answer=ans,
                )
            )
        else:

            samples.append(
                BenchmarkSample(
                    sample_id=str(row.get("id", f"{ds}_{idx}")),
                    dataset=ds,
                    question=str(row["question"]),
                    answer=str(row["answer"]).strip(),
                    subject=str(row.get("subject", "")),
                    difficulty=str(row.get("difficulty", "")),
                )
            )

    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    shuffled = [samples[i] for i in indices]


    n_eval = min(eval_size, len(shuffled))
    eval_split = shuffled[:n_eval]
    remaining = shuffled[n_eval:]
    n_train = min(train_size, len(remaining)) if train_size > 0 else 0
    train_split = remaining[:n_train]
    return train_split, eval_split
