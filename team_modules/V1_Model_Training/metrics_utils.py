import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support, classification_report,
    confusion_matrix, average_precision_score, roc_auc_score
)

LABELS = ["EVIDENT_CONFLICT", "BASELESS_INFO"]

def choose_threshold(y_true, probabilities, objective="f1"):
    candidates = np.linspace(0.05, 0.95, 91)
    best = {"threshold": 0.5, "score": -1.0}
    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, pred, average="binary", zero_division=0
        )
        score = f1 if objective == "f1" else (r if objective == "recall" else p)
        if score > best["score"]:
            best = {
                "threshold": float(threshold),
                "score": float(score),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1)
            }
    return best

def evaluate_multilabel(y_true, probabilities, thresholds):
    predictions = (probabilities >= np.asarray(thresholds)[None, :]).astype(int)
    output = {}
    for i, name in enumerate(LABELS):
        y = y_true[:, i]
        p = predictions[:, i]
        result = {
            "precision_recall_f1_support": {
                "precision": float(precision_recall_fscore_support(y, p, average="binary", zero_division=0)[0]),
                "recall": float(precision_recall_fscore_support(y, p, average="binary", zero_division=0)[1]),
                "f1": float(precision_recall_fscore_support(y, p, average="binary", zero_division=0)[2]),
                "support": int(y.sum())
            },
            "classification_report": classification_report(
                y, p, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()
        }
        try:
            result["pr_auc"] = float(average_precision_score(y, probabilities[:, i]))
        except Exception:
            result["pr_auc"] = None
        try:
            result["roc_auc"] = float(roc_auc_score(y, probabilities[:, i]))
        except Exception:
            result["roc_auc"] = None
        output[name] = result

    any_true = np.logical_or(y_true[:, 0], y_true[:, 1]).astype(int)
    any_prob = 1.0 - np.prod(1.0 - probabilities, axis=1)
    any_pred = np.logical_or(predictions[:, 0], predictions[:, 1]).astype(int)
    p, r, f1, support = precision_recall_fscore_support(
        any_true, any_pred, average="binary", zero_division=0
    )
    output["ANY_HALLUCINATION"] = {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "support": int(support),
        "confusion_matrix": confusion_matrix(any_true, any_pred, labels=[0, 1]).tolist(),
        "pr_auc": float(average_precision_score(any_true, any_prob))
    }
    return output, predictions, any_prob

def tune_thresholds(y_true, probabilities, objective="f1"):
    return [
        choose_threshold(y_true[:, i], probabilities[:, i], objective)["threshold"]
        for i in range(y_true.shape[1])
    ]
