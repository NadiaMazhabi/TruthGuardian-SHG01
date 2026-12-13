import argparse
import os
import json
import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from data_utils import load_splits, make_model_text, labels_array, write_json
from metrics_utils import tune_thresholds, evaluate_multilabel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--threshold_objective", choices=["f1", "recall", "precision"], default="f1")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    splits = load_splits(args.data_dir)
    vectorizer = HashingVectorizer(
        n_features=262144, alternate_sign=False,
        ngram_range=(1, 2), norm="l2",
        strip_accents="unicode", lowercase=True,
        stop_words="english", dtype=np.float32
    )
    x_train = vectorizer.transform([make_model_text(r) for r in splits["train"]])
    x_val = vectorizer.transform([make_model_text(r) for r in splits["validation"]])
    x_test = vectorizer.transform([make_model_text(r) for r in splits["test"]])
    y_train = labels_array(splits["train"])
    y_val = labels_array(splits["validation"])
    y_test = labels_array(splits["test"])

    models = []
    val_probs = []
    test_probs = []
    for index, label in enumerate(["conflict", "baseless"]):
        model = SGDClassifier(
            loss="log_loss", penalty="l2", alpha=1e-5,
            class_weight="balanced", max_iter=2000,
            tol=1e-4, random_state=42
        )
        model.fit(x_train, y_train[:, index].astype(int))
        positive_index = list(model.classes_).index(1)
        val_prob = model.predict_proba(x_val)[:, positive_index]
        test_prob = model.predict_proba(x_test)[:, positive_index]
        models.append(model)
        val_probs.append(val_prob)
        test_probs.append(test_prob)
        joblib.dump(model, os.path.join(args.output_dir, f"baseline_{label}.joblib"))

    val_probs = np.column_stack(val_probs)
    test_probs = np.column_stack(test_probs)
    thresholds = tune_thresholds(y_val, val_probs, args.threshold_objective)
    val_metrics, _, _ = evaluate_multilabel(y_val, val_probs, thresholds)
    test_metrics, test_predictions, any_prob = evaluate_multilabel(y_test, test_probs, thresholds)

    joblib.dump(vectorizer, os.path.join(args.output_dir, "vectorizer.joblib"))
    write_json(os.path.join(args.output_dir, "thresholds.json"), {
        "conflict": thresholds[0], "baseless": thresholds[1],
        "selection_split": "validation", "objective": args.threshold_objective
    })
    write_json(os.path.join(args.output_dir, "validation_metrics.json"), val_metrics)
    write_json(os.path.join(args.output_dir, "test_metrics.json"), test_metrics)

    with open(os.path.join(args.output_dir, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        for row, probs, preds, risk in zip(splits["test"], test_probs, test_predictions, any_prob):
            item = {
                "id": row["id"],
                "gold_conflict": row["conflict"],
                "gold_baseless": row["baseless"],
                "pred_conflict": int(preds[0]),
                "pred_baseless": int(preds[1]),
                "conflict_score": float(probs[0]),
                "baseless_score": float(probs[1]),
                "any_hallucination_score": float(risk),
                "gold_any_hallucination": row["any_hallucination"]
            }
            f.write(json.dumps(item) + "\n")

    print(json.dumps({"thresholds": thresholds, "test_metrics": test_metrics}, indent=2))
    print("Baseline training and evaluation completed.")

if __name__ == "__main__":
    main()
