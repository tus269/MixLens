"""Fine-tuning and prediction with Hugging Face, for train_small.py and train_text_router.py (runs on a GPU).

`transformers` (Apache-2.0) and `torch` (BSD) are imported only when a function is called, so a laptop does not need them.
Fixed number of epochs, no early stopping on dev (log 2026-12-02); the last checkpoint is used.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


@dataclass
class TrainConfig:
    model_name: str
    num_labels: int
    seed: int
    lr: float = 2e-5
    epochs: int = 5
    batch_size: int = 32
    max_len: int = 256
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _set_seed(seed: int) -> None:
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fine_tune(cfg: TrainConfig, texts: Sequence[str], labels: Sequence[int]):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=cfg.num_labels).to(dev)
    enc = tok(list(texts), truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt")
    y = torch.tensor(list(labels), dtype=torch.long)
    g = torch.Generator().manual_seed(cfg.seed)
    n = len(y)
    steps = cfg.epochs * ((n + cfg.batch_size - 1) // cfg.batch_size)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for nm, p in model.named_parameters() if not any(x in nm for x in no_decay)],
               "weight_decay": cfg.weight_decay},
              {"params": [p for nm, p in model.named_parameters() if any(x in nm for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    use_amp = cfg.fp16 and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            batch = {k: v[idx].to(dev) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = model(**batch, labels=y[idx].to(dev)).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model, tok


def predict(model, tok, texts: Sequence[str], max_len: int = 256, batch_size: int = 64,
            mc_passes: int = 0) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """(probs (n, k), mc_probs (n, passes, k) or None, latency_ms per sample)."""
    import torch

    dev = next(model.parameters()).device
    probs, mcs, lat = [], [], []
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i:i + batch_size])
        enc = {k: v.to(dev) for k, v in tok(chunk, truncation=True, max_length=max_len, padding=True,
                                            return_tensors="pt").items()}
        model.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat += [1000 * (time.perf_counter() - t0) / len(chunk)] * len(chunk)
        probs.append(p)
        if mc_passes:
            model.train()                         # turn dropout on
            with torch.no_grad():
                runs = [torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy() for _ in range(mc_passes)]
            mcs.append(np.stack(runs, axis=1))
            model.eval()
    return np.concatenate(probs), (np.concatenate(mcs) if mc_passes else None), np.asarray(lat)
