import argparse, json, os
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
from src.pipeline import TruthGuardianPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL evaluation file")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    engine = TruthGuardianPipeline()
    y_true, y_pred = [], []
    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    for sample in samples:
        report = engine.analyze(sample)
        rows.append(report)
        gold = sample.get("gold_claim_labels")
        if gold:
            predicted = [c["verdict"] for c in report["claims"]]
            if len(gold) != len(predicted):
                print(f"Skipping metrics for {report['sample_id']}: gold/predicted claim counts differ.")
                continue
            y_true.extend(gold)
            y_pred.extend(predicted)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    if y_true:
        labels = ["SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_EVIDENCE"]
        metrics = classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        )
        result = {
            "classification_report": metrics,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "labels_order": labels,
            "sample_count": len(samples),
            "evaluated_claim_count": len(y_true)
        }
        with open(args.output + "_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
    else:
        print("Predictions saved. No aligned gold_claim_labels were supplied; metrics were not computed.")

if __name__ == "__main__":
    main()
