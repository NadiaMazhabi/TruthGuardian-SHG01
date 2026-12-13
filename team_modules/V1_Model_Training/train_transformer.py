import argparse
import os
import json
import math
import copy
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from data_utils import load_splits, make_model_text, labels_array, write_json, set_seed
from metrics_utils import tune_thresholds, evaluate_multilabel

class HallucinationDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer(
            make_model_text(row),
            truncation=True,
            max_length=self.max_length,
            padding=False
        )
        encoded["labels"] = [float(row["conflict"]), float(row["baseless"])]
        encoded["sample_id"] = row["id"]
        return encoded

def collate_batch(batch, tokenizer):
    labels = torch.tensor([x.pop("labels") for x in batch], dtype=torch.float32)
    ids = [x.pop("sample_id") for x in batch]
    padded = tokenizer.pad(batch, padding=True, return_tensors="pt")
    padded["labels"] = labels
    padded["sample_ids"] = ids
    return padded

def make_loader(rows, tokenizer, batch_size, max_length, shuffle):
    dataset = HallucinationDataset(rows, tokenizer, max_length)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=0, collate_fn=lambda batch: collate_batch(batch, tokenizer)
    )

@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    all_ids = []
    for batch in loader:
        labels = batch.pop("labels")
        ids = batch.pop("sample_ids")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
        all_ids.extend(ids)
    return np.vstack(all_probs), np.vstack(all_labels), all_ids

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="distilbert-base-uncased")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--threshold_objective", choices=["f1", "recall", "precision"], default="f1")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True

    splits = load_splits(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, problem_type="multi_label_classification"
    ).to(device)

    y_train = labels_array(splits["train"])
    positives = y_train.sum(axis=0)
    negatives = len(y_train) - positives
    pos_weight = torch.tensor(
        np.maximum(negatives / np.maximum(positives, 1), 1.0),
        dtype=torch.float32, device=device
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_loader = make_loader(
        splits["train"], tokenizer, args.train_batch_size, args.max_length, True
    )
    val_loader = make_loader(
        splits["validation"], tokenizer, args.eval_batch_size, args.max_length, False
    )
    test_loader = make_loader(
        splits["test"], tokenizer, args.eval_batch_size, args.max_length, False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    steps_per_epoch = math.ceil(len(train_loader) / max(args.grad_accum, 1))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.08),
        num_training_steps=total_steps
    )

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch.pop("sample_ids")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_probs, val_labels, _ = predict(model, val_loader, device)
        val_thresholds = tune_thresholds(val_labels, val_probs, args.threshold_objective)
        val_metrics, _, _ = evaluate_multilabel(val_labels, val_probs, val_thresholds)
        val_f1 = val_metrics["ANY_HALLUCINATION"]["f1"]
        record = {
            "epoch": epoch + 1,
            "mean_train_loss": running_loss / max(len(train_loader), 1),
            "validation_any_hallucination_f1": val_f1,
            "validation_thresholds": val_thresholds
        }
        history.append(record)
        print(json.dumps(record))

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            model.save_pretrained(os.path.join(args.output_dir, "best_model"))
            tokenizer.save_pretrained(os.path.join(args.output_dir, "best_model"))
            write_json(os.path.join(args.output_dir, "thresholds.json"), {
                "conflict": val_thresholds[0],
                "baseless": val_thresholds[1],
                "selection_split": "validation",
                "objective": args.threshold_objective
            })
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping triggered.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    val_probs, val_labels, _ = predict(model, val_loader, device)
    with open(os.path.join(args.output_dir, "thresholds.json"), "r", encoding="utf-8") as f:
        threshold_data = json.load(f)
    thresholds = [threshold_data["conflict"], threshold_data["baseless"]]
    val_metrics, _, _ = evaluate_multilabel(val_labels, val_probs, thresholds)

    test_probs, test_labels, test_ids = predict(model, test_loader, device)
    test_metrics, test_predictions, any_probs = evaluate_multilabel(
        test_labels, test_probs, thresholds
    )
    write_json(os.path.join(args.output_dir, "training_history.json"), {
        "best_epoch": best_epoch,
        "best_validation_any_hallucination_f1": best_f1,
        "history": history,
        "device": str(device),
        "model_name": args.model_name
    })
    write_json(os.path.join(args.output_dir, "validation_metrics.json"), val_metrics)
    write_json(os.path.join(args.output_dir, "test_metrics.json"), test_metrics)

    with open(os.path.join(args.output_dir, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        with open(os.path.join(args.output_dir, "error_analysis.jsonl"), "w", encoding="utf-8") as error_file:
            for i, (row, probs, preds, any_score) in enumerate(
                zip(splits["test"], test_probs, test_predictions, any_probs)
            ):
                item = {
                    "id": row["id"],
                    "task_type": row["task_type"],
                    "gold_conflict": row["conflict"],
                    "gold_baseless": row["baseless"],
                    "pred_conflict": int(preds[0]),
                    "pred_baseless": int(preds[1]),
                    "conflict_score": float(probs[0]),
                    "baseless_score": float(probs[1]),
                    "any_hallucination_score": float(any_score),
                    "gold_any_hallucination": row["any_hallucination"],
                    "answer_preview": row["output"][:700]
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                if item["gold_conflict"] != item["pred_conflict"] or item["gold_baseless"] != item["pred_baseless"]:
                    error_file.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps({
        "best_epoch": best_epoch,
        "best_validation_any_hallucination_f1": best_f1,
        "thresholds": thresholds,
        "test_metrics": test_metrics,
        "artifacts": args.output_dir
    }, indent=2))
    print("Transformer training and final test evaluation completed.")

if __name__ == "__main__":
    main()
