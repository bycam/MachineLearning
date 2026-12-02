"""
Domain transfer of the Workshop 2/5 ResNet1D from MIT-BIH (source hospital,
USA, 360 Hz) to INCART (target hospital, Russia, 257 Hz -> resampled).

Transfer strategies (--strategy):
  zeroshot  deploy the source model as it is (no INCART label, no training)
  adabn     unsupervised adaptation: re-estimate the BatchNorm statistics on
            the (unlabeled) INCART training beats; weights unchanged
            (Li et al., 2018, "Adaptive Batch Normalization")
  head      feature reuse: freeze the whole convolutional backbone (BatchNorm
            keeps the source statistics) and retrain only the linear head
  partial   fine-tune the last residual stage + head (stem..stage3 frozen)
  full      fine-tune every layer with a small learning rate
  scratch   same architecture, random initialization, trained on INCART only
            (ablation: how much does the transfer itself contribute?)

Ablation options:
  --input   raw | filt | native  (resampled / resampled + band-pass /
                                  not resampled)
  --balance sqrt | none | gan    (pos_weight = sqrt(N/A) / no weighting /
                                  sqrt + 4,000 synthetic abnormal beats from
                                  the Workshop 5 vanilla GAN)
  --source  w2 | w5gan | w5real | w5wgan | w5over
                                 (W2 model, or the W5 models retrained with GAN beats,
                                  real data only, WGAN beats or oversampling)
  --n-patients k                 (label efficiency: only k INCART training patients)

Every run keeps the epoch with the best PR-AUC on the INCART validation
patients, stores the threshold that maximizes F1 on them, and saves
probabilities for validation, test and the MIT-BIH test patients (to measure
forgetting of the source hospital). Results are appended to
reports/transfer_runs.csv; runs already in that file are skipped, so an
interrupted suite can simply be relaunched.

Usage (from workshop_6/):
  python src/transfer.py --strategy full --smoke        # quick test (~1 min)
  python src/transfer.py --suite main                    # zeroshot, adabn, head, partial, full, scratch x 2 seeds
  python src/transfer.py --suite ablations               # preprocessing, balancing, source, label efficiency
  python src/transfer.py --suite extra                   # fair W5 comparison, 2nd seeds, combined model
  python src/transfer.py --strategy full --input filt    # a single run
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from medical_preprocessing import W6_DIR, load_incart, load_mitbih, medical_augment, zscore

REPO = W6_DIR.parent
sys.path.append(str(REPO / "workshop_2" / "src"))
from model import ECGResNet1D  # noqa: E402

CKPT = W6_DIR / "checkpoints"
RUNS = W6_DIR / "runs" / "workshop6"
REPORTS = W6_DIR / "reports"
SOURCES = {"w2": REPO / "workshop_2" / "checkpoints" / "model_best.pt",
           "w5gan": REPO / "workshop_5" / "checkpoints" / "w2_retrained_vanilla.pt",
           # W5 models retrained with the same short recipe (6 epochs): fair comparison for w5gan
           "w5real": REPO / "workshop_5" / "checkpoints" / "w2_retrained_real.pt",
           "w5wgan": REPO / "workshop_5" / "checkpoints" / "w2_retrained_wgan.pt",
           "w5over": REPO / "workshop_5" / "checkpoints" / "w2_retrained_oversample.pt"}
SYNTHETIC = REPO / "workshop_5" / "data" / "synthetic_vanilla.npy"
TRAINABLE = {"head": ["head"], "partial": ["stage4", "head"], "full": None, "scratch": None}
DEFAULT_LR = {"head": 1e-3, "partial": 3e-4, "full": 1e-4, "scratch": 3e-4}


# ---------------------------------------------------------------- helpers
class BeatDataset(Dataset):
    def __init__(self, X, y, augment):
        self.X, self.y, self.augment = X, y, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        beat = medical_augment(self.X[i]) if self.augment else self.X[i]
        return torch.from_numpy(np.ascontiguousarray(beat)).unsqueeze(0), torch.tensor(float(self.y[i]))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(net, X, batch=2048):
    net.eval()
    out = [torch.sigmoid(net(torch.from_numpy(X[i:i + batch]).unsqueeze(1))).numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def load_source(source, strategy):
    ckpt = torch.load(SOURCES[source], map_location="cpu")
    kwargs = ckpt.get("model_kwargs", {"base_channels": 16, "dropout": 0.5})
    net = ECGResNet1D(**kwargs)
    if strategy != "scratch":
        net.load_state_dict(ckpt["model_state"])
    return net, kwargs, float(ckpt.get("threshold", 0.5))


def freeze(net, strategy):
    names = TRAINABLE[strategy]
    for name, module in net.named_children():
        for p in module.parameters():
            p.requires_grad = names is None or name in names
    return names


def train_mode(net, names):
    """Trainable blocks in train mode; frozen blocks in eval mode (BatchNorm keeps source statistics)."""
    net.train()
    if names is not None:
        for name, module in net.named_children():
            if name not in names:
                module.eval()


@torch.no_grad()
def adapt_batchnorm(net, X, batch=512):
    """AdaBN: replace the source BatchNorm statistics by those of the target beats (no labels)."""
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None                         # cumulative average over all batches
    net.train()
    for m in net.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    for i in range(0, len(X), batch):
        net(torch.from_numpy(X[i:i + batch]).unsqueeze(1))
    net.eval()


def subset_patients(X, y, meta, n_patients, seed=0):
    patients = np.random.default_rng(seed).permutation(sorted(meta["patient"].unique()))[:n_patients]
    mask = meta["patient"].isin(patients).to_numpy()
    return X[mask], y[mask], sorted(int(p) for p in patients)


# ---------------------------------------------------------------- one run
def run_name(cfg):
    name = f"{cfg['source']}_{cfg['strategy']}_{cfg['input']}_{cfg['balance']}"
    if cfg.get("n_patients"):
        name += f"_p{cfg['n_patients']}"
    if cfg["strategy"] not in ("zeroshot", "adabn"):
        name += f"_s{cfg['seed']}"
    return name + ("_smoke" if cfg.get("smoke") else "")


def run(cfg, cache):
    name = run_name(cfg)
    set_seed(cfg["seed"])
    t0 = time.time()
    if cfg["input"] not in cache:
        cache[cfg["input"]] = load_incart(cfg["input"])
    data = cache[cfg["input"]]
    X_tr, y_tr, meta_tr = data["train"]
    X_va, y_va, _ = data["val"]
    X_te, y_te, meta_te = data["test"]
    patients_used = sorted(int(p) for p in meta_tr["patient"].unique())
    if cfg.get("n_patients"):
        X_tr, y_tr, patients_used = subset_patients(X_tr, y_tr, meta_tr, cfg["n_patients"])
    if cfg.get("smoke"):
        X_tr, y_tr = X_tr[::20], y_tr[::20]

    net, kwargs, source_thr = load_source(cfg["source"], cfg["strategy"])
    history = []
    if cfg["strategy"] == "adabn":
        adapt_batchnorm(net, X_tr)
    elif cfg["strategy"] != "zeroshot":
        names = freeze(net, cfg["strategy"])
        pos_weight = 1.0 if cfg["balance"] == "none" else float(np.sqrt((y_tr == 0).sum() / max(1, (y_tr == 1).sum())))
        if cfg["balance"] == "gan":
            synth = zscore(np.load(SYNTHETIC)[:4000])
            X_tr = np.concatenate([X_tr, synth])
            y_tr = np.concatenate([y_tr, np.ones(len(synth), dtype=np.int64)])
        loader = DataLoader(BeatDataset(X_tr, y_tr, augment=True), batch_size=256, shuffle=True,
                            generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
        params = [p for p in net.parameters() if p.requires_grad]
        lr = cfg.get("lr") or DEFAULT_LR[cfg["strategy"]]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        best, best_state = -1.0, None
        for epoch in range(1, cfg["epochs"] + 1):
            te = time.time()
            train_mode(net, names)
            losses = []
            for i, (x, y) in enumerate(loader):
                if cfg.get("smoke") and i >= 10:
                    break
                loss = criterion(net(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            sched.step()
            p_va = predict(net, X_va)
            pr, roc = float(average_precision_score(y_va, p_va)), float(roc_auc_score(y_va, p_va))
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_pr_auc": pr,
                            "val_roc_auc": roc, "seconds": float(time.time() - te)})
            print(f"    epoch {epoch}/{cfg['epochs']}: loss {np.mean(losses):.4f} | val PR-AUC {pr:.4f} "
                  f"ROC-AUC {roc:.4f} | {time.time() - te:.0f}s", flush=True)
            if pr > best:
                best, best_state = pr, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)

    # thresholds: the one shipped with the source model, and one tuned on INCART validation
    p_va, p_te = predict(net, X_va), predict(net, X_te)
    mit_key = "mit_filt" if cfg["input"] == "filt" else "mit_raw"
    if mit_key not in cache:
        cache[mit_key] = load_mitbih("filt" if cfg["input"] == "filt" else "raw")
    mit_te = cache[mit_key]
    p_mit = predict(net, mit_te["test"][0])
    thr = best_f1_threshold(y_va, p_va)
    pred = p_te >= thr
    cls = meta_te["aami_class"].to_numpy()
    row = {"run": name, **{k: cfg.get(k) for k in ["source", "strategy", "input", "balance", "n_patients", "seed"]},
           "train_patients": len(patients_used), "train_beats": len(y_tr),
           "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad)
           if cfg["strategy"] not in ("zeroshot", "adabn") else 0,
           "best_epoch": int(np.argmax([h["val_pr_auc"] for h in history]) + 1) if history else 0,
           "val PR-AUC": average_precision_score(y_va, p_va), "threshold": thr, "source_threshold": source_thr,
           "test PR-AUC": average_precision_score(y_te, p_te), "test ROC-AUC": roc_auc_score(y_te, p_te),
           "test sensitivity": float(pred[y_te == 1].mean()), "test specificity": float(1 - pred[y_te == 0].mean()),
           "test PPV": float(y_te[pred].mean()) if pred.any() else float("nan"),
           "detected S (%)": 100 * float(pred[cls == "S"].mean()), "detected V (%)": 100 * float(pred[cls == "V"].mean()),
           "MIT-BIH test PR-AUC": average_precision_score(mit_te["test"][1], p_mit),
           "minutes": (time.time() - t0) / 60}

    CKPT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": net.state_dict(), "model_kwargs": kwargs, "threshold": thr,
                "source_threshold": source_thr, "config": cfg, "train_patients": patients_used,
                "history": history}, CKPT / f"{name}.pt")
    np.savez_compressed(RUNS / f"{name}_probs.npz", val=p_va, test=p_te, mitbih_test=p_mit)
    if history:
        pd.DataFrame(history).to_csv(RUNS / f"{name}_history.csv", index=False)
    print(f"  -> {name}: val PR-AUC {row['val PR-AUC']:.4f} | test PR-AUC {row['test PR-AUC']:.4f} "
          f"Se {row['test sensitivity']:.3f} Sp {row['test specificity']:.3f} PPV {row['test PPV']:.3f} | "
          f"S {row['detected S (%)']:.1f}% V {row['detected V (%)']:.1f}% | "
          f"MIT-BIH PR-AUC {row['MIT-BIH test PR-AUC']:.4f} | {row['minutes']:.1f} min", flush=True)
    return row


# ---------------------------------------------------------------- suites
def suite(name, epochs):
    base = {"source": "w2", "input": "raw", "balance": "sqrt", "epochs": epochs, "seed": 42}
    if name == "main":
        cfgs = [dict(base, strategy="zeroshot"), dict(base, strategy="adabn")]
        for seed in [42, 43]:
            cfgs += [dict(base, strategy=s, seed=seed) for s in ["head", "partial", "full", "scratch"]]
        return cfgs
    if name == "ablations":
        cfgs = [dict(base, strategy="zeroshot", input="native"),      # no resolution normalization
                dict(base, strategy="zeroshot", input="filt"),
                dict(base, strategy="full", input="filt"),            # band-pass preprocessing
                dict(base, strategy="full", input="native"),
                dict(base, strategy="full", balance="none"),          # class balancing
                dict(base, strategy="full", balance="gan"),
                dict(base, strategy="zeroshot", source="w5gan"),      # W5 GAN-augmented source
                dict(base, strategy="full", source="w5gan")]
        for k in [2, 4, 8]:                                           # label efficiency
            cfgs += [dict(base, strategy="full", n_patients=k), dict(base, strategy="scratch", n_patients=k)]
        return cfgs
    if name == "extra":
        cfgs = [dict(base, strategy="zeroshot", source=s) for s in ["w5real", "w5wgan", "w5over"]]
        cfgs += [dict(base, strategy="full", input="filt", seed=43),          # 2nd seed of the filter ablation
                 dict(base, strategy="full", source="w5gan", seed=43),      # 2nd seed of the W5 source
                 dict(base, strategy="full", source="w5gan", input="filt", seed=42),   # best ingredients combined
                 dict(base, strategy="full", source="w5gan", input="filt", seed=43)]
        return cfgs
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["main", "ablations", "extra"])
    p.add_argument("--strategy", choices=["zeroshot", "adabn", "head", "partial", "full", "scratch"], default="full")
    p.add_argument("--source", choices=list(SOURCES), default="w2")
    p.add_argument("--input", choices=["raw", "filt", "native"], default="raw")
    p.add_argument("--balance", choices=["sqrt", "none", "gan"], default="sqrt")
    p.add_argument("--n-patients", type=int, default=None)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)

    if args.suite:
        cfgs = suite(args.suite, args.epochs)
    else:
        cfgs = [{"source": args.source, "strategy": args.strategy, "input": args.input, "balance": args.balance,
                 "n_patients": args.n_patients, "epochs": 1 if args.smoke else args.epochs, "lr": args.lr,
                 "seed": args.seed, "smoke": args.smoke}]
    out_csv = REPORTS / ("transfer_smoke.csv" if args.smoke else "transfer_runs.csv")
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["run"])
    cache = {}
    for k, cfg in enumerate(cfgs, 1):
        name = run_name(cfg)
        if name in set(done["run"]):
            print(f"[{k}/{len(cfgs)}] {name}: already done, skipped")
            continue
        print(f"[{k}/{len(cfgs)}] {name}", flush=True)
        row = run(cfg, cache)
        done = pd.concat([done[done["run"] != name], pd.DataFrame([row])], ignore_index=True)
        done.to_csv(out_csv, index=False)
    cols = ["run", "val PR-AUC", "test PR-AUC", "test ROC-AUC", "test sensitivity", "test specificity",
            "test PPV", "detected S (%)", "detected V (%)", "MIT-BIH test PR-AUC"]
    print("\n" + done[cols].round(3).to_string(index=False))
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
