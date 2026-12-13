import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        sample = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    text = (
        "[QUESTION] " + str(sample.get("query", "")) +
        " [CONTEXT] " + str(sample.get("context", "")) +
        " [ANSWER] " + str(sample.get("output", ""))
    )
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True,
        max_length=384, padding=True
    ).to(device)

    with torch.inference_mode():
        probs = torch.sigmoid(model(**encoded).logits.float()).cpu().numpy()[0]

    with open(os.path.join(args.model_dir, "thresholds.json"), "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    conflict = float(probs[0])
    baseless = float(probs[1])
    conflict_flag = conflict >= thresholds["conflict"]
    baseless_flag = baseless >= thresholds["baseless"]
    any_score = 1.0 - (1.0 - conflict) * (1.0 - baseless)
    verdict = "HALLUCINATED" if conflict_flag or baseless_flag else "NO_HALLUCINATION_FLAGGED"

    result = {
        "sample_id": sample.get("id", "inference"),
        "language_policy": "English input expected. Translate non-English text before inference.",
        "verdict": verdict,
        "conflict_score": conflict,
        "baseless_score": baseless,
        "any_hallucination_score": any_score,
        "thresholds": thresholds,
        "risk_score_note": "Model scores are not calibrated probabilities unless a calibration step is performed."
    }
    out = os.path.join(args.output_dir, "prediction.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
