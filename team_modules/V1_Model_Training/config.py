from dataclasses import dataclass
import torch

@dataclass
class Config:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 384
    train_batch_size: int = 2
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    patience: int = 2
    seed: int = 42
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

CFG = Config()
