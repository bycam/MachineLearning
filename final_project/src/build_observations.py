"""
Final project, step 1: what the agents perceive.

Runs the frozen perception models of the course ONCE over every heartbeat of
both hospitals and stores compact per-beat observations, so that the
multi-agent simulation (pure numpy, fast on any CPU) never has to touch raw
signals again:

  - W2 ResNet1D (deep learning, perception): P(abnormal) and logit of every beat
  - W4 convolutional VAE (representation): 16-dim latent mean (compact state)
    and anomaly score (reconstruction error x 216 + KL)
  - W6 rhythm features (domain knowledge): RR before / after, prematurity
  - W5 vanilla GAN: 5,000 synthetic abnormal beats passed through the same
    models (synthetic anomalies for training and edge-case testing)

Outputs (final_project/data/):
  obs_mitbih.npz   source hospital, Workshop 1 patient split (train / val / test)
  obs_incart.npz   target hospital, Workshop 6 patient split
  obs_gan.npz      synthetic abnormal beats from the Workshop 5 generator

Requires the processed data of Workshops 1 and 6 on this computer.
Usage (from final_project/):  python src/build_observations.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

FP_DIR = Path(__file__).resolve().parents[1]
REPO = FP_DIR.parent
for sub in ["workshop_6/src", "workshop_2/src", "workshop_4/src"]:
    sys.path.insert(0, str(REPO / sub))
from autoencoder import build_model, kl_divergence, recon_error  # noqa: E402  (W4)
from medical_preprocessing import load_incart, load_mitbih, zscore  # noqa: E402  (W6)
from model import ECGResNet1D  # noqa: E402  (W2)

OUT = FP_DIR / "data"


def load_perception():
    ck = torch.load(REPO / "workshop_2" / "checkpoints" / "model_best.pt", map_location="cpu")
    cnn = ECGResNet1D(**ck["model_kwargs"])
    cnn.load_state_dict(ck["model_state"])
    cnn.eval()
    cv = torch.load(REPO / "workshop_4" / "checkpoints" / "vae_best.pt", map_location="cpu")
    vae = build_model(cv["model_kwargs"]["kind"], cv["model_kwargs"]["z_dim"])
    vae.load_state_dict(cv["model_state"])
    vae.eval()
    return cnn, vae, float(ck["threshold"])


@torch.no_grad()
def perceive(cnn, vae, X, batch=2048):
    logit, score, mu = [], [], []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).unsqueeze(1)
        logit.append(cnn(x).numpy())
        o = vae(x, sample=False)
        score.append((recon_error(o["recon"], x) * x.shape[-1] + kl_divergence(o["mu"], o["logvar"])).numpy())
        mu.append(o["mu"].numpy())
    return np.concatenate(logit), np.concatenate(score), np.concatenate(mu)


def save_hospital(name, data, cnn, vae, patient_col):
    parts = {k: [] for k in ["split", "record", "patient", "sample", "cls", "label", "logit", "vae_score", "mu",
                             "rr_prev", "rr_next", "prematurity", "age", "sex"]}
    for split in ["train", "val", "test"]:
        X, y, meta = data[split]
        order = np.lexsort((meta["sample"].to_numpy(), meta["record_id"].astype(str).to_numpy()))   # time order
        X, y, meta = X[order], y[order], meta.iloc[order].reset_index(drop=True)
        logit, score, mu = perceive(cnn, vae, X)
        n = len(y)
        parts["split"].append(np.full(n, split))
        parts["record"].append(meta["record_id"].astype(str).to_numpy())
        parts["patient"].append(meta[patient_col].astype(str).to_numpy())
        parts["sample"].append(meta["sample"].to_numpy().astype(np.int64))
        parts["cls"].append(meta["aami_class"].astype(str).to_numpy())
        parts["label"].append(y.astype(np.int8))
        parts["logit"].append(logit.astype(np.float32))
        parts["vae_score"].append(score.astype(np.float32))
        parts["mu"].append(mu.astype(np.float16))
        for c in ["rr_prev", "rr_next", "prematurity", "age"]:
            parts[c].append(meta[c].to_numpy().astype(np.float32) if c in meta else np.full(n, np.nan, np.float32))
        parts["sex"].append(meta["sex"].astype(str).to_numpy() if "sex" in meta else np.full(n, "?"))
        p = 1 / (1 + np.exp(-logit))
        print(f"  {name} {split}: {n:,} beats, {meta['record_id'].nunique()} records | mean P(abnormal) "
              f"N {p[y == 0].mean():.3f} / abnormal {p[y == 1].mean():.3f} | VAE score N "
              f"{np.median(score[y == 0]):.1f} / abnormal {np.median(score[y == 1]):.1f}")
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez_compressed(OUT / f"obs_{name}.npz", **arrays)
    return arrays


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cnn, vae, thr = load_perception()
    print(f"Perception: W2 ResNet1D (threshold {thr:.3f}) + W4 VAE")
    save_hospital("mitbih", load_mitbih("raw"), cnn, vae, "record_id")
    save_hospital("incart", load_incart("raw"), cnn, vae, "patient")
    synth = zscore(np.load(REPO / "workshop_5" / "data" / "synthetic_vanilla.npy"))
    logit, score, mu = perceive(cnn, vae, synth)
    np.savez_compressed(OUT / "obs_gan.npz", logit=logit.astype(np.float32), vae_score=score.astype(np.float32),
                        mu=mu.astype(np.float16))
    print(f"  GAN: {len(synth):,} synthetic abnormal beats | mean P(abnormal) {(1 / (1 + np.exp(-logit))).mean():.3f}")
    print(f"\nSaved {sorted(p.name for p in OUT.glob('obs_*.npz'))} to {OUT}")


if __name__ == "__main__":
    main()
