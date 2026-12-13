import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class NLIEngine:
    def __init__(self, model_name: str, device: str, max_length: int = 384):
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)
        self.model.eval()
        self.label_map = self._resolve_labels()

    def _resolve_labels(self):
        mapping = {}
        for idx, label in self.model.config.id2label.items():
            name = str(label).lower()
            if "entail" in name:
                mapping["entailment"] = int(idx)
            elif "contrad" in name:
                mapping["contradiction"] = int(idx)
            elif "neutral" in name:
                mapping["neutral"] = int(idx)
        if len(mapping) != 3:
            raise RuntimeError(
                f"Could not safely map NLI labels from model config: {self.model.config.id2label}"
            )
        return mapping

    @torch.inference_mode()
    def predict(self, premise: str, hypothesis: str):
        encoded = self.tokenizer(
            premise, hypothesis, return_tensors="pt",
            truncation=True, max_length=self.max_length
        ).to(self.device)
        logits = self.model(**encoded).logits[0]
        probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
        scores = {name: float(probs[idx]) for name, idx in self.label_map.items()}
        label = max(scores, key=scores.get)
        return {"nli_label": label.upper(), "nli_scores": scores}
