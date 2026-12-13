import json
import os
import random
import numpy as np
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_jsonl(path):
    records = []
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            labels = row.get("labels", {})
            if isinstance(labels, str):
                labels = json.loads(labels)
            query = str(row.get("query", "") or "").strip()
            context = str(row.get("context", "") or "").strip()
            answer = str(row.get("output", "") or "").strip()
            if not answer or not context:
                continue
            conflict = int(float(labels.get("evident_conflict", 0) or 0) > 0)
            baseless = int(float(labels.get("baseless_info", 0) or 0) > 0)
            records.append({
                "id": str(row.get("id", len(records))),
                "query": query,
                "context": context,
                "output": answer,
                "task_type": str(row.get("task_type", "unknown")),
                "conflict": conflict,
                "baseless": baseless,
                "any_hallucination": int(conflict or baseless)
            })
    if not records:
        raise ValueError(f"No usable records found in {path}")
    return records

def load_splits(data_dir):
    paths = {
        name: os.path.join(data_dir, f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    splits = {name: read_jsonl(path) for name, path in paths.items()}
    for name, rows in splits.items():
        print(
            f"{name.upper()}: {len(rows):,} samples | "
            f"conflict={sum(x['conflict'] for x in rows):,} | "
            f"baseless={sum(x['baseless'] for x in rows):,} | "
            f"any={sum(x['any_hallucination'] for x in rows):,}"
        )
    return splits

def make_model_text(row):
    return (
        "[QUESTION] " + row["query"] +
        " [CONTEXT] " + row["context"] +
        " [ANSWER] " + row["output"]
    )

def labels_array(rows):
    return np.asarray([[r["conflict"], r["baseless"]] for r in rows], dtype=np.float32)

def write_json(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
