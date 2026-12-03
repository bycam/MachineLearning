"""
Interpretability of the transferred ResNet1D on the INCART test patients.

Two attribution methods:
  - Grad-CAM 1D (Selvaraju et al., 2017) on the output of stage 3 (54 time
    steps, upsampled to the 216 samples of the beat): which part of the beat
    the last convolutional features respond to.
  - Integrated Gradients (Sundararajan et al., 2017), baseline = flat line
    (0 after the per-beat z-score), 64 steps: per-sample contribution to the
    abnormal logit, with sign.

Clinical validation: the attribution mass is split into the waveform regions a
cardiologist reads (R-peak at sample 72, 360 Hz):
  P wave / PR segment  -200 to  -50 ms   (atrial activity: key for S beats)
  QRS complex           -50 to  +60 ms   (ventricular depolarization: wide in V beats)
  ST segment / T wave   +60 to +400 ms   (repolarization: discordant T in V beats)
and compared between classes and between the zero-shot and the fine-tuned
model (does adaptation change where the model looks?).

Faithfulness check (deletion test): flattening the 10% most-attributed samples
should lower P(abnormal) much more than flattening 10% random samples.

15 test cases are drawn (fixed seed) from the clinically relevant outcomes:
detected V, detected and missed S, missed V, false alarms on normal beats,
correctly normal beats and an F beat.

Outputs (reports/): interpretability_cases.png, attribution_profiles.png,
interpretability_cases.csv, attribution_regions.csv, faithfulness.csv

Usage (from workshop_6/):  python src/interpretability.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from medical_preprocessing import BEFORE, FS, load_incart
from transfer import CKPT, REPORTS, ECGResNet1D, predict

REGIONS = {"P wave / PR": (-200, -50), "QRS": (-50, 60), "ST-T": (60, 400)}
T_MS = (np.arange(216) - BEFORE) / FS * 1000
REGION_IDX = {k: (T_MS >= a) & (T_MS < b) for k, (a, b) in REGIONS.items()}
CASES = [("V", "TP", 3), ("S", "TP", 2), ("S", "FN", 3), ("V", "FN", 2), ("N", "FP", 3), ("N", "TN", 1), ("F", "any", 1)]
OUTCOME_LABEL = {"TP": "detected", "FN": "MISSED", "FP": "FALSE ALARM", "TN": "correct normal", "any": ""}


def load_model(run):
    ck = torch.load(CKPT / f"{run}.pt", map_location="cpu")
    net = ECGResNet1D(**ck["model_kwargs"])
    net.load_state_dict(ck["model_state"])
    net.eval()
    return net, ck


def choose_fine_tuned():
    f = REPORTS / "evaluation_summary.json"
    if f.exists():
        return json.loads(f.read_text())["fine_tuned_run"]
    runs = pd.read_csv(REPORTS / "transfer_runs.csv")
    runs = runs[~runs.strategy.isin(["zeroshot", "adabn"]) & runs.n_patients.isna()]
    return runs.loc[runs["val PR-AUC"].idxmax(), "run"]


# ---------------------------------------------------------------- attribution methods
def grad_cam(net, X, batch=256):
    """Grad-CAM on stage 3 output, upsampled to 216 samples and scaled to [0, 1] per beat."""
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).unsqueeze(1)
        h = net.stage2(net.stage1(net.stem(x)))
        acts = net.stage3(h)
        logit = net.head(net.pool(net.stage4(acts))).squeeze(1)
        grads = torch.autograd.grad(logit.sum(), acts)[0]
        cam = torch.relu((grads.mean(-1, keepdim=True) * acts).sum(1)).detach().numpy()
        cam = np.stack([np.interp(np.linspace(0, cam.shape[1] - 1, 216), np.arange(cam.shape[1]), c) for c in cam])
        out.append(cam / (cam.max(1, keepdims=True) + 1e-12))
    return np.concatenate(out)


def integrated_gradients(net, X, steps=64, batch=16):
    """IG with a flat baseline; returns (n, 216) signed attributions of the abnormal logit."""
    alphas = torch.linspace(1 / steps, 1, steps).view(steps, 1, 1, 1)
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).unsqueeze(1)                 # (b, 1, 216)
        path = (alphas * x.unsqueeze(0)).reshape(-1, 1, 216).requires_grad_(True)
        grads = torch.autograd.grad(net(path).sum(), path)[0].reshape(steps, len(x), 1, 216)
        out.append((x * grads.mean(0)).squeeze(1).detach().numpy())
    return np.concatenate(out)


def region_shares(attr):
    """Share of the absolute attribution in each waveform region (rows sum to ~1)."""
    a = np.abs(attr)
    a = a / (a.sum(1, keepdims=True) + 1e-12)
    return {k: a[:, m].sum(1) for k, m in REGION_IDX.items()}


@torch.no_grad()
def deletion_test(net, X, attr, frac=0.1, seed=0):
    """Mean drop of P(abnormal) after flattening the top-attributed vs random samples."""
    k = int(frac * X.shape[1])
    rng = np.random.default_rng(seed)
    top = np.argsort(-np.abs(attr), axis=1)[:, :k]
    rnd = np.stack([rng.choice(X.shape[1], k, replace=False) for _ in range(len(X))])
    p0 = predict(net, X)
    res = {}
    for name, idx in [("top attributed", top), ("random", rnd)]:
        Xm = X.copy()
        np.put_along_axis(Xm, idx, 0.0, axis=1)
        res[name] = float((p0 - predict(net, Xm)).mean())
    return res


# ---------------------------------------------------------------- main
def main():
    ft_run = choose_fine_tuned()
    ft, ck = load_model(ft_run)
    zs, _ = load_model("w2_zeroshot_raw_sqrt")
    thr = float(ck["threshold"])
    variant = ck["config"]["input"]
    X_ft, y, meta = load_incart(variant)["test"]
    X_zs = load_incart("raw")["test"][0] if variant != "raw" else X_ft
    p_ft, p_zs = predict(ft, X_ft), predict(zs, X_zs)
    pred = p_ft >= thr
    cls = meta["aami_class"].to_numpy()
    outcome = np.where(y == 1, np.where(pred, "TP", "FN"), np.where(pred, "FP", "TN"))
    print(f"Fine-tuned model: {ft_run} (input '{variant}', threshold {thr:.3f}); zero-shot: w2_zeroshot_raw_sqrt")

    # ---- 15 cases
    rng = np.random.default_rng(7)
    chosen = []
    for c, o, n in CASES:
        cand = np.flatnonzero((cls == c) & ((outcome == o) if o != "any" else True))
        cand = np.setdiff1d(cand, chosen)
        take = rng.choice(cand, min(n, len(cand)), replace=False) if len(cand) else []
        chosen += list(take)
        if len(cand) < n:
            print(f"  only {len(cand)} test beats of class {c} with outcome {o}")
    while len(chosen) < 15:                                                 # top up with missed abnormal beats
        cand = np.setdiff1d(np.flatnonzero(outcome == "FN"), chosen)
        chosen.append(int(rng.choice(cand)))
    chosen = np.array(chosen[:15])

    cam = grad_cam(ft, X_ft[chosen])
    ig = integrated_gradients(ft, X_ft[chosen])
    ig_zs = integrated_gradients(zs, X_zs[chosen])
    shares = region_shares(ig)
    rows = []
    fig, axes = plt.subplots(5, 3, figsize=(15, 15.5), sharex=True)
    for k, (ax, i) in enumerate(zip(axes.flat, chosen)):
        beat = X_ft[i]
        ax.imshow(cam[k][None, :], aspect="auto", cmap="Reds", alpha=0.45, vmin=0, vmax=1,
                  extent=[T_MS[0], T_MS[-1], beat.min() - 0.5, beat.max() + 0.5])
        ax.plot(T_MS, beat, color="black", lw=1.1)
        a = ig[k] / (np.abs(ig[k]).max() + 1e-12) * (beat.max() - beat.min()) * 0.35
        ax.fill_between(T_MS, beat.min() - 0.5, beat.min() - 0.5 + np.clip(a, 0, None), color="#d62728", alpha=0.8, lw=0)
        ax.fill_between(T_MS, beat.min() - 0.5, beat.min() - 0.5 + np.clip(a, None, 0), color="#1f77b4", alpha=0.8, lw=0)
        for b in [-50, 60]:
            ax.axvline(b, color="gray", ls=":", lw=0.8)
        m = meta.iloc[i]
        prem = m["prematurity"]
        prem_txt = f"{prem:.2f}" if pd.notna(prem) else "n/a"
        ax.set_title(f"{k + 1}. {cls[i]} beat, {OUTCOME_LABEL[outcome[i]]} | P {p_ft[i]:.2f} (zero-shot {p_zs[i]:.2f})\n"
                     f"patient {int(m['patient'])} ({m['sex']}, {m['age']:.0f} y) | RR / local RR {prem_txt}",
                     fontsize=8.5, loc="left")
        ax.set_ylim(beat.min() - 0.6, beat.max() + 0.5)
        ax.grid(alpha=0.2)
        rows.append({"case": k + 1, "test index": int(i), "patient": int(m["patient"]), "sex": m["sex"], "age": m["age"],
                     "record": m["record_id"], "class": cls[i], "outcome": outcome[i],
                     "P(abnormal) fine-tuned": float(p_ft[i]), "P(abnormal) zero-shot": float(p_zs[i]),
                     "prematurity (RR / local RR)": float(prem) if pd.notna(prem) else np.nan,
                     "Grad-CAM peak (ms)": float(T_MS[np.argmax(cam[k])]),
                     **{f"IG share {r}": float(v[k]) for r, v in shares.items()},
                     **{f"IG share {r} (zero-shot)": float(v[k]) for r, v in region_shares(ig_zs).items()}})
    for ax in axes[-1]:
        ax.set_xlabel("ms from R-peak (dotted lines: QRS region)")
    fig.suptitle("INCART test beats: Grad-CAM (red background) and Integrated Gradients (bars at the bottom: "
                 "red pushes towards abnormal, blue towards normal)", fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(REPORTS / "interpretability_cases.png", dpi=170)
    plt.close(fig)
    cases = pd.DataFrame(rows)
    cases.to_csv(REPORTS / "interpretability_cases.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n15 cases (IG share = fraction of |attribution| in each waveform region):")
    print(cases[["case", "class", "outcome", "P(abnormal) fine-tuned", "P(abnormal) zero-shot",
                 "prematurity (RR / local RR)", "Grad-CAM peak (ms)", "IG share P wave / PR", "IG share QRS",
                 "IG share ST-T"]].round(2).to_string(index=False))

    # ---- population-level: 300 beats per class and outcome, both models
    sample = []
    for c in ["N", "S", "V", "F"]:
        idx = np.flatnonzero(cls == c)
        sample += list(rng.choice(idx, min(300, len(idx)), replace=False))
    sample = np.array(sample)
    region_rows, profiles = [], {}
    for name, net, X in [("zero-shot W2", zs, X_zs), ("fine-tuned", ft, X_ft)]:
        attr = integrated_gradients(net, X[sample])
        sh = region_shares(attr)
        profiles[name] = attr
        for c in ["N", "S", "V", "F"]:
            m = cls[sample] == c
            region_rows.append({"model": name, "class": c, "beats": int(m.sum()),
                                **{r: float(v[m].mean()) for r, v in sh.items()},
                                "mean P(abnormal)": float((p_ft if name == "fine-tuned" else p_zs)[sample][m].mean())})
        if name == "fine-tuned":
            for c, o in [("S", "FN"), ("V", "TP"), ("N", "FP")]:
                m = (cls[sample] == c) & (outcome[sample] == o)
                if m.sum() >= 5:
                    region_rows.append({"model": name, "class": f"{c} ({OUTCOME_LABEL[o]})", "beats": int(m.sum()),
                                        **{r: float(v[m].mean()) for r, v in sh.items()},
                                        "mean P(abnormal)": float(p_ft[sample][m].mean())})
    reg = pd.DataFrame(region_rows)
    reg.to_csv(REPORTS / "attribution_regions.csv", index=False)
    print("\nShare of |Integrated Gradients| per waveform region (mean over sampled test beats):")
    print(reg.round(3).to_string(index=False))

    # ---- faithfulness
    abn = sample[pred[sample]]
    faith = []
    for name, net, X in [("fine-tuned", ft, X_ft), ("zero-shot W2", zs, X_zs)]:
        attr = integrated_gradients(net, X[abn])
        for frac in [0.05, 0.10, 0.20]:
            faith.append({"model": name, "flattened samples (%)": int(frac * 100), "beats": len(abn),
                          **{f"mean drop of P(abnormal), {k}": v for k, v in deletion_test(net, X[abn], attr, frac).items()}})
    faith = pd.DataFrame(faith)
    faith.to_csv(REPORTS / "faithfulness.csv", index=False)
    print("\nDeletion test on beats flagged as abnormal (larger drop for top-attributed = faithful attributions):")
    print(faith.round(3).to_string(index=False))

    # ---- average attribution profile per class
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharex=True)
    for ax, c in zip(axes, ["N", "S", "V", "F"]):
        m = cls[sample] == c
        mean_beat = X_ft[sample][m].mean(0)
        ax2 = ax.twinx()
        ax2.plot(T_MS, mean_beat, color="black", lw=1, alpha=0.6)
        ax2.set_yticks([])
        for name, col in [("zero-shot W2", "#8d99ae"), ("fine-tuned", "#d62728")]:
            a = np.abs(profiles[name][m])
            a = a / (a.sum(1, keepdims=True) + 1e-12)
            ax.plot(T_MS, a.mean(0), color=col, lw=1.6, label=name)
        for b in [-50, 60]:
            ax.axvline(b, color="gray", ls=":", lw=0.8)
        ax.set_title(f"{c} beats (n = {int(m.sum())}); black: mean beat", fontsize=9.5)
        ax.set_xlabel("ms from R-peak")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean share of |IG| per sample")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "attribution_profiles.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved figures and tables to {REPORTS}")


if __name__ == "__main__":
    main()
