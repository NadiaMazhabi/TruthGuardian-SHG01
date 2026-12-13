from dataclasses import dataclass
import torch

@dataclass
class Settings:
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    translation_model: str = "facebook/nllb-200-distilled-600M"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_evidence: int = 5
    max_nli_length: int = 384
    nli_batch_size: int = 4
    translation_max_length: int = 512
    entailment_threshold: float = 0.62
    contradiction_threshold: float = 0.62
    retrieval_threshold: float = 0.12
    use_translation: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

SETTINGS = Settings()
