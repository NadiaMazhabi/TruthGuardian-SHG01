import argparse, json, os, csv
from src.pipeline import TruthGuardianPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        sample = json.load(f)

    engine = TruthGuardianPipeline()
    report = engine.analyze(sample)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    json_path = args.output if args.output.endswith(".json") else args.output + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = os.path.splitext(json_path)[0] + "_claims.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "claim_id", "text_original", "text_english", "verdict",
            "confidence", "best_entailment_score", "best_contradiction_score"
        ])
        writer.writeheader()
        for claim in report["claims"]:
            writer.writerow({k: claim.get(k) for k in writer.fieldnames})

    print(json.dumps({
        "answer_verdict": report["answer_verdict"],
        "hallucination_risk_score": report["hallucination_risk_score"],
        "claim_counts": report["claim_counts"],
        "json_report": json_path,
        "csv_report": csv_path
    }, indent=2))

if __name__ == "__main__":
    main()
