import json
from pathlib import Path
from typing import Dict, Any, List
from .rag_pipeline import EvidenceRAGPipeline
from .output_adapter import make_integration_record, save_outputs

def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_dataset(input_path: str, config_path: str = "config.json", output_dir: str = None):
    config = load_config(config_path)
    with open(input_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        samples = payload.get("samples", [payload])
        documents = payload.get("documents", [])
    else:
        raise ValueError("Input JSON must be an object containing 'documents' and 'samples'.")
    pipeline = EvidenceRAGPipeline(config)
    index_report = pipeline.index(documents)
    records = []
    for sample in samples:
        rag_result = pipeline.run(sample)
        records.append(make_integration_record(rag_result))
    target = output_dir or config.get("output_dir", "outputs")
    json_path, csv_path = save_outputs(records, target)
    report_path = Path(target) / "retrieval_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump({"index": index_report, "samples_processed": len(samples),
                   "outputs": [json_path, csv_path]}, f, indent=2)
    return index_report, json_path, csv_path, str(report_path)
