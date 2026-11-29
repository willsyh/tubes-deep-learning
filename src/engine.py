"""Loop pelatihan, evaluasi, dan pengukuran waktu inferensi."""
import json
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .config import MODELS_DIR, RESULTS_DIR
from .data import make_loaders
from .models import backbone_and_head, build_model, count_params

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ExpConfig:
    name: str                    # nama eksperimen, mis. "proposed"
    model: str                   # baseline_cnn | efficientnet_b0 | mobilenet_v3_large
    seed: int = 42
    augment: bool = True
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3             # LR kepala / model dari nol
    lr_backbone: float = 1e-4    # LR backbone saat fine-tuning
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    warmup_epochs: int = 0       # epoch awal dengan backbone dibekukan (transfer learning)
    freeze_backbone: bool = False  # True = tanpa fine-tuning (hanya kepala yang dilatih)
    patience: int = 6            # early stopping pada val macro-F1


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"acc": accuracy_score(y_true, y_pred), "prec": p, "rec": r, "f1": f1}


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        out = model(x)
        probs.append(out.float().softmax(1).cpu())
        ys.append(y.cpu())
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def _set_backbone_trainable(model, flag: bool):
    backbone, _ = backbone_and_head(model)
    for p in backbone:
        p.requires_grad = flag


def train_experiment(cfg: ExpConfig, verbose: bool = True) -> dict:
    set_seed(cfg.seed)
    train_dl, val_dl, test_dl = make_loaders(cfg.batch_size, cfg.augment, cfg.seed, DEVICE)
    model = build_model(cfg.model).to(DEVICE)

    if cfg.model == "baseline_cnn":
        param_groups = [{"params": model.parameters(), "lr": cfg.lr}]
    else:
        backbone, head = backbone_and_head(model)
        param_groups = [{"params": head, "lr": cfg.lr}]
        if not cfg.freeze_backbone:
            param_groups.append({"params": backbone, "lr": cfg.lr_backbone})
        _set_backbone_trainable(model, False)  # mulai dari backbone beku

    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * len(train_dl))
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    tag = f"{cfg.name}_s{cfg.seed}"
    ckpt = MODELS_DIR / f"{tag}.pt"
    hist, best_f1, bad = [], -1.0, 0
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        if cfg.model != "baseline_cnn" and not cfg.freeze_backbone:
            _set_backbone_trainable(model, ep > cfg.warmup_epochs)
        if cfg.model != "baseline_cnn" and (cfg.freeze_backbone or ep <= cfg.warmup_epochs):
            model.eval()  # BatchNorm backbone beku -> pakai statistik ImageNet
            model.classifier.train()
        else:
            model.train()

        tl, tc, tn = 0.0, 0, 0
        for x, y in train_dl:
            # Presisi penuh fp32: AMP fp16 menghasilkan NaN & lebih lambat di GTX 16xx
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)

        model.eval()
        vl, vprobs, vys = 0.0, [], []
        with torch.no_grad():
            for x, y in val_dl:
                out = model(x)
                vl += crit(out, y).item() * len(y)
                vprobs.append(out.argmax(1).cpu())
                vys.append(y.cpu())
        vm = metrics(torch.cat(vys), torch.cat(vprobs))
        row = {"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn,
               "val_loss": vl / val_dl.n, "val_acc": vm["acc"], "val_f1": vm["f1"]}
        hist.append(row)
        if verbose:
            print(f"[{tag}] ep{ep:02d} loss {row['train_loss']:.3f}/{row['val_loss']:.3f} "
                  f"acc {row['train_acc']:.3f}/{row['val_acc']:.3f} valF1 {vm['f1']:.3f}", flush=True)
        if vm["f1"] > best_f1:
            best_f1, bad = vm["f1"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"[{tag}] early stopping di epoch {ep}")
                break
    train_time = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    probs, ys = predict(model, test_dl)
    np.savez_compressed(RESULTS_DIR / f"{tag}_test_preds.npz", probs=probs, y=ys)
    res = {"tag": tag, **asdict(cfg), **{f"test_{k}": v for k, v in metrics(ys, probs.argmax(1)).items()},
           "best_val_f1": best_f1, "epochs_run": len(hist), "train_time_s": train_time,
           "params_M": count_params(model), "history": hist}
    with open(RESULTS_DIR / f"{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


@torch.no_grad()
def inference_ms(model, device: str, n: int = 50, size: int = 224) -> float:
    """Rerata waktu inferensi 1 gambar (batch=1) dalam milidetik."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.randn(1, 3, size, size, device=dev)
    for _ in range(10):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000
