"""
Clinical evaluation of the transferred models on the INCART test patients
(run transfer.py first).

1. Transfer strategies and ablations: summary over seeds, transfer-vs-forgetting
   trade-off (INCART vs MIT-BIH), label efficiency.
2. Clinical-knowledge hybrid: the beat-morphology CNN only sees one beat, but
   cardiologists recognise supraventricular (S) beats mainly by their TIMING
   (premature beat, RR shorter than the preceding rhythm). A logistic model
   combines the CNN logit with RR-interval features (prematurity, RR ratio,
   RR before/after); its 6 parameters are fitted on the INCART training
   patients on top of a ZERO-SHOT CNN (whose outputs on those patients are
   therefore out-of-sample).
3. Clinical operating points (chosen on validation patients): the threshold
   shipped with the source model, max-F1, and sensitivity >= 90% (screening).
   Sensitivity, specificity, PPV, NPV, F1, false alarms per hour, per-class
   detection, with Wilson and patient-bootstrap 95% CIs.
4. Calibration (ECE, Brier, reliability diagram, Platt recalibration on
   validation) and decision curve analysis.
5. Subgroup / fairness audit: sex, age group, diagnosis, signal quality and
   each test patient (hidden stratification); also MIT-BIH test patients.

Usage (from workshop_6/):  python src/evaluate_medical.py
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import medical_metrics as mm
from medical_preprocessing import PROC, load_incart, load_mitbih
from transfer import CKPT, REPORTS, RUNS, ECGResNet1D, predict

INK = "#222222"
COLORS = {"Zero-shot W2": "#9aa1ab", "Zero-shot W5-GAN": "#5c6f82", "Fine-tuned (best val)": "#1f77b4",
          "Hybrid CNN + RR (clinical knowledge)": "#d62728"}
STRATEGY_LABEL = {"zeroshot": "zero-shot", "adabn": "AdaBN", "head": "head only", "partial": "partial FT",
                  "full": "full FT", "scratch": "from scratch"}


def load_model(run):
    ck = torch.load(CKPT / f"{run}.pt", map_location="cpu")
    net = ECGResNet1D(**ck["model_kwargs"])
    net.load_state_dict(ck["model_state"])
    net.eval()
    return net, ck


def probs(run):
    z = np.load(RUNS / f"{run}_probs.npz")
    return z["val"], z["test"], z["mitbih_test"]


def rr_features(meta):
    prem = meta["prematurity"].fillna(1.0).clip(0.2, 3).to_numpy()
    rr_prev = meta["rr_prev"].fillna(meta["rr_prev"].median()).clip(0.2, 3).to_numpy()
    rr_next = meta["rr_next"].fillna(meta["rr_next"].median()).clip(0.2, 3).to_numpy()
    return np.column_stack([prem, rr_next / rr_prev, rr_prev, rr_next])


def diagnosis_group(d):
    d = str(d).lower()
    if "acute mi" in d:
        return "Acute MI"
    if "earlier mi" in d:
        return "Earlier MI"
    if "transient ischemic" in d:
        return "Transient ischemic attack"
    if "coronary" in d:
        return "CAD / hypertension"
    if "sinus node" in d:
        return "Sinus node dysfunction"
    return "Not reported"


def age_group(a):
    if pd.isna(a):
        return np.nan
    return "< 50" if a < 50 else ("50-64" if a < 65 else ">= 65")


# ---------------------------------------------------------------- 1. strategies
def strategy_tables(runs):
    keys = ["source", "strategy", "input", "balance", "n_patients"]
    runs = runs.copy()
    runs["n_patients"] = runs["n_patients"].fillna(0).astype(int)
    metrics = ["val PR-AUC", "test PR-AUC", "test ROC-AUC", "test sensitivity", "test specificity", "test PPV",
               "detected S (%)", "detected V (%)", "MIT-BIH test PR-AUC"]
    g = runs.groupby(keys)[metrics]
    summary = g.mean().round(4)
    summary.insert(0, "runs", g.size())
    g_pr = runs.groupby(keys)["test PR-AUC"]
    summary["test PR-AUC min"], summary["test PR-AUC max"] = g_pr.min(), g_pr.max()
    summary.to_csv(REPORTS / "strategy_summary.csv")
    print("Transfer strategies and ablations (mean over seeds):")
    print(summary[["runs", "val PR-AUC", "test PR-AUC", "test PR-AUC min", "test PR-AUC max", "test sensitivity",
                   "test specificity", "detected S (%)", "detected V (%)", "MIT-BIH test PR-AUC"]].to_string())

    # transfer vs forgetting
    main = runs[(runs.source == "w2") & (runs.input == "raw") & (runs.balance == "sqrt") & (runs.n_patients == 0)]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for k, (strategy, d) in enumerate(main.groupby("strategy", sort=False)):
        ax.scatter(d["test PR-AUC"], d["MIT-BIH test PR-AUC"], s=46, color=f"C{k}", label=STRATEGY_LABEL[strategy],
                   edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(0.8266, color="gray", ls=":", lw=1)
    ax.text(0.722, 0.835, "source model on MIT-BIH (W2)", fontsize=8, color=INK)
    ax.set_xlabel("INCART test PR-AUC (target hospital)")
    ax.set_ylabel("MIT-BIH test PR-AUC (source hospital)")
    ax.set_title("Adaptation vs. forgetting (one point per seed)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "transfer_tradeoff.png", dpi=200)
    plt.close(fig)

    # label efficiency
    base = runs[(runs.source == "w2") & (runs.input == "raw") & (runs.balance == "sqrt")]
    zs = base[base.strategy == "zeroshot"]["test PR-AUC"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for strategy, c in [("full", "C0"), ("scratch", "C3")]:
        d = base[base.strategy == strategy].copy()
        d["n"] = d["n_patients"].replace(0, 14)
        m = d.groupby("n")["test PR-AUC"].agg(["mean", "min", "max"])
        ax.plot(m.index, m["mean"], "o-", color=c, label=STRATEGY_LABEL[strategy])
        ax.vlines(m.index, m["min"], m["max"], color=c, lw=1)
    ax.axhline(zs, color="gray", ls="--", lw=1, label="zero-shot (no INCART labels)")
    ax.set_xticks([2, 4, 8, 14])
    ax.set_xlabel("INCART patients with labels used for training")
    ax.set_ylabel("INCART test PR-AUC")
    ax.set_title("Label efficiency (14 patients: mean and range of 2 seeds)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "label_efficiency.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. hybrid
def fit_hybrid(base_run, data):
    """Logistic model on [CNN logit, RR features], fitted on the INCART training patients."""
    net, _ = load_model(base_run)
    (X_tr, y_tr, m_tr), (_, _, m_va), (_, _, m_te) = data["train"], data["val"], data["test"]
    p_tr = predict(net, X_tr)
    p_va, p_te, _ = probs(base_run)
    feats = lambda p, m: np.column_stack([mm.logit(p), rr_features(m)])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(feats(p_tr, m_tr), y_tr)
    coef = dict(zip(["CNN logit", "prematurity", "RR next / RR prev", "RR prev", "RR next"],
                    model[-1].coef_[0].round(3)))
    print(f"\nHybrid CNN + RR (base {base_run}), standardized coefficients: {coef}")
    return model.predict_proba(feats(p_va, m_va))[:, 1], model.predict_proba(feats(p_te, m_te))[:, 1], coef


# ---------------------------------------------------------------- threshold analysis
def threshold_sweep(models, y_te, meta_te):
    """Sensitivity / specificity / PPV / NPV / alarms per hour over a grid of thresholds (INCART test)."""
    hours = meta_te["record_id"].nunique() * 0.5
    grid = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]
    rows = []
    for name, m in models.items():
        if name.startswith("_"):
            continue
        for t in grid:
            c = mm.clinical_metrics(y_te, m["test"], t, hours)
            det = mm.per_class_detection(m["test"] >= t, meta_te["aami_class"])
            rows.append({"model": name, "threshold": t, "sensitivity": c["sensitivity"],
                         "specificity": c["specificity"], "PPV": c["PPV"], "NPV": c["NPV"],
                         "false alarms / h": c["false alarms / h"], "detected S (%)": 100 * det["S"],
                         "detected V (%)": 100 * det["V"]})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(REPORTS / "threshold_sweep.csv", index=False)
    print("\nThreshold analysis on the INCART test patients:")
    print(sweep.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, len(models) - ("_runs" in models), figsize=(17, 3.8), sharey=True)
    for ax, (name, d) in zip(axes, sweep.groupby("model", sort=False)):
        ax.plot(d.threshold, d.sensitivity, "o-", ms=3, color="#d62728", label="sensitivity")
        ax.plot(d.threshold, d.specificity, "o-", ms=3, color="#1f77b4", label="specificity")
        ax.plot(d.threshold, d.PPV, "o-", ms=3, color="#555555", label="PPV")
        ax.set_xscale("logit")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("decision threshold (logit scale)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "threshold_sweep.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- master table (W1-W6 on INCART)
def master_table(models, data_raw):
    """Every model of the project on the INCART test patients; thresholds re-tuned on INCART validation."""
    import sys

    import joblib
    from medical_preprocessing import REPO
    (_, y_va, _), (X_te_z, y_te, meta_te) = data_raw["val"], data_raw["test"]
    X_va_z = data_raw["val"][0]
    meta_all = pd.read_csv(PROC / "incart_meta.csv", dtype={"record_id": str})
    raw = np.load(PROC / "incart_X_raw.npy", mmap_mode="r")
    iv, it = np.flatnonzero(meta_all.split == "val"), np.flatnonzero(meta_all.split == "test")
    hours = meta_te["record_id"].nunique() * 0.5
    entries = []

    rf = joblib.load(REPO / "workshop_1" / "models" / "final_random_forest.joblib")      # raw mV samples
    rf_va, rf_te = rf.predict_proba(np.asarray(raw[iv]))[:, 1], rf.predict_proba(np.asarray(raw[it]))[:, 1]
    entries += [("W1 Random Forest, as shipped (threshold 0.60)", rf_va, rf_te, 0.6),
                ("W1 Random Forest, threshold re-tuned", rf_va, rf_te, None)]
    m = models["Zero-shot W2"]
    entries += [("W2 ResNet1D, as shipped (MIT-BIH threshold)", m["val"], m["test"], m["source_thr"]),
                ("W2 ResNet1D, threshold re-tuned", m["val"], m["test"], None)]
    try:
        sys.path.append(str(REPO / "workshop_4" / "src"))
        from autoencoder import build_model, kl_divergence, recon_error
        ck = torch.load(REPO / "workshop_4" / "checkpoints" / "vae_best.pt", map_location="cpu")
        vae = build_model(ck["model_kwargs"]["kind"], ck["model_kwargs"]["z_dim"])
        vae.load_state_dict(ck["model_state"])
        vae.eval()

        @torch.no_grad()
        def vae_score(X):
            out = []
            for i in range(0, len(X), 2048):
                x = torch.from_numpy(X[i:i + 2048]).unsqueeze(1)
                o = vae(x, sample=False)
                out.append((recon_error(o["recon"], x) * x.shape[-1] + kl_divergence(o["mu"], o["logvar"])).numpy())
            return np.concatenate(out)
        entries.append(("W4 VAE reconstruction + KL (unsupervised)", vae_score(X_va_z), vae_score(X_te_z), None))
    except Exception as e:                                       # noqa: BLE001
        print(f"W4 VAE skipped: {e}")
    m = models["Zero-shot W5-GAN"]
    entries.append(("W5 ResNet1D + GAN beats, threshold re-tuned", m["val"], m["test"], None))
    if "w2_adabn_raw_sqrt" in models.get("_runs", []):
        pv, pt, _ = probs("w2_adabn_raw_sqrt")
        entries.append(("W6 AdaBN (unsupervised adaptation)", pv, pt, None))
    m = models["Fine-tuned (best val)"]
    entries.append((f"W6 fine-tuned ({m['run']})", m["val"], m["test"], None))
    m = models["Hybrid CNN + RR (clinical knowledge)"]
    entries.append(("W6 hybrid CNN + RR features", m["val"], m["test"], None))

    rows = []
    for name, sv, st, thr in entries:
        thr = mm.threshold_max_f1(y_va, sv) if thr is None else thr
        c = mm.clinical_metrics(y_te, st, thr, hours)
        det = mm.per_class_detection(st >= thr, meta_te["aami_class"])
        rows.append({"method": name, "ROC-AUC": mm.roc_auc(y_te, st), "PR-AUC": mm.pr_auc(y_te, st),
                     "sensitivity": c["sensitivity"], "specificity": c["specificity"], "PPV": c["PPV"],
                     "F1": c["F1"], "detected S (%)": 100 * det["S"], "detected V (%)": 100 * det["V"],
                     "false alarms / h": c["false alarms / h"]})
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "master_table_incart.csv", index=False)
    print("\nMaster table: all methods on the INCART test patients (thresholds from INCART validation "
          "unless 'as shipped'):")
    print(table.round(3).to_string(index=False))
    return table


# ---------------------------------------------------------------- 3-4. clinical evaluation
def evaluate_model(name, y_va, p_va, y_te, p_te, meta_te, source_thr=None, n_boot=1000):
    hours = meta_te["record_id"].nunique() * 0.5                  # INCART records last 30 minutes
    points = {}
    if source_thr is not None:
        points["source threshold (no local tuning)"] = source_thr
    points["max F1 on validation"] = mm.threshold_max_f1(y_va, p_va)
    points["sensitivity >= 90% on validation"] = mm.threshold_for_sensitivity(y_va, p_va, 0.90)
    pats = meta_te["patient"].to_numpy()
    rows = []
    _, pr_lo, pr_hi = mm.patient_bootstrap(y_te, p_te, pats, mm.pr_auc, n_boot)
    _, roc_lo, roc_hi = mm.patient_bootstrap(y_te, p_te, pats, mm.roc_auc, n_boot)
    for op, thr in points.items():
        m = mm.clinical_metrics(y_te, p_te, thr, hours)
        det = mm.per_class_detection(p_te >= thr, meta_te["aami_class"])
        row = {"model": name, "operating point": op, "threshold": thr,
               "PR-AUC": mm.pr_auc(y_te, p_te), "PR-AUC CI": f"{pr_lo:.3f}-{pr_hi:.3f}",
               "ROC-AUC": mm.roc_auc(y_te, p_te), "ROC-AUC CI": f"{roc_lo:.3f}-{roc_hi:.3f}"}
        for k in ["sensitivity", "specificity", "PPV", "NPV"]:
            _, lo, hi = mm.patient_bootstrap(y_te, p_te, pats, {"sensitivity": mm.sens_at, "specificity": mm.spec_at,
                                                                 "PPV": mm.ppv_at, "NPV": None}[k](thr), n_boot) \
                if k != "NPV" else (None, *m["NPV CI"])
            row[k], row[f"{k} CI"] = m[k], f"{lo:.3f}-{hi:.3f}"
        row.update({"F1": m["F1"], "LR+": m["LR+"], "false alarms / h": m["false alarms / h"],
                    "detected S (%)": 100 * det["S"], "detected V (%)": 100 * det["V"],
                    "detected F (%)": 100 * det["F"], "N flagged (%)": 100 * det["N"]})
        rows.append(row)
    return rows


def calibration_rows(name, y_va, p_va, y_te, p_te):
    recal = mm.platt_recalibrate(y_va, p_va)
    q = recal(p_te)
    return {"model": name, "ECE": mm.expected_calibration_error(y_te, p_te), "Brier": mm.brier(y_te, p_te),
            "ECE after Platt": mm.expected_calibration_error(y_te, q), "Brier after Platt": mm.brier(y_te, q)}, q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    runs = pd.read_csv(REPORTS / "transfer_runs.csv")
    runs = runs[~runs["run"].str.endswith("_smoke")]
    strategy_tables(runs)

    # ---- model selection on VALIDATION patients only
    trained = runs[~runs.strategy.isin(["zeroshot", "adabn"]) & runs["n_patients"].isna()]
    best_ft = trained.loc[trained["val PR-AUC"].idxmax()]
    zs = runs[(runs.strategy == "zeroshot") & (runs.input == "raw")]
    best_zs = zs.loc[zs["val PR-AUC"].idxmax()]
    print(f"\nSelected on validation: fine-tuned = {best_ft.run} (val PR-AUC {best_ft['val PR-AUC']:.4f}); "
          f"hybrid base = {best_zs.run} (val PR-AUC {best_zs['val PR-AUC']:.4f})")
    data = {v: load_incart(v) for v in {"raw", best_ft.input}}
    y_va, meta_va = data["raw"]["val"][1], data["raw"]["val"][2]
    y_te, meta_te = data["raw"]["test"][1], data["raw"]["test"][2]

    models = {}
    for name, run in [("Zero-shot W2", "w2_zeroshot_raw_sqrt"), ("Zero-shot W5-GAN", "w5gan_zeroshot_raw_sqrt"),
                      ("Fine-tuned (best val)", best_ft.run)]:
        pv, pt, pm = probs(run)
        src = torch.load(CKPT / f"{run}.pt", map_location="cpu")["source_threshold"] if "zeroshot" in run else None
        models[name] = {"val": pv, "test": pt, "mitbih": pm, "source_thr": src, "run": run}
    hv, ht, coef = fit_hybrid(best_zs.run, data["raw"])
    models["Hybrid CNN + RR (clinical knowledge)"] = {"val": hv, "test": ht, "source_thr": None,
                                                    "run": f"hybrid on {best_zs.run}"}

    rows, cal_rows, recal = [], [], {}
    for name, m in models.items():
        rows += evaluate_model(name, y_va, m["val"], y_te, m["test"], meta_te, m["source_thr"], args.n_boot)
        c, recal[name] = calibration_rows(name, y_va, m["val"], y_te, m["test"])
        cal_rows.append(c)
    clin = pd.DataFrame(rows)
    clin.to_csv(REPORTS / "clinical_evaluation.csv", index=False)
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(REPORTS / "calibration.csv", index=False)
    pd.Series(coef).to_csv(REPORTS / "hybrid_coefficients.csv")
    show = ["model", "operating point", "PR-AUC", "PR-AUC CI", "sensitivity", "sensitivity CI", "specificity",
            "PPV", "NPV", "F1", "false alarms / h", "detected S (%)", "detected V (%)"]
    pd.set_option("display.width", 250)
    print("\nClinical evaluation on the 12 INCART test patients (95% CI: patient bootstrap):")
    print(clin[show].round(3).to_string(index=False))
    print("\nCalibration on INCART test (Platt scaling fitted on validation patients):")
    print(cal.round(4).to_string(index=False))

    # ---- curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, m in models.items():
        fpr, tpr, _ = roc_curve(y_te, m["test"])
        prec, rec, _ = precision_recall_curve(y_te, m["test"])
        axes[0].plot(fpr, tpr, color=COLORS[name], lw=1.6, label=name)
        axes[1].plot(rec, prec, color=COLORS[name], lw=1.6, label=name)
        thr = mm.threshold_max_f1(y_va, m["val"])
        pred = m["test"] >= thr
        axes[0].scatter([pred[y_te == 0].mean()], [pred[y_te == 1].mean()], color=COLORS[name], s=40, zorder=3,
                        edgecolor="white")
        axes[1].scatter([pred[y_te == 1].mean()], [y_te[pred].mean()], color=COLORS[name], s=40, zorder=3,
                        edgecolor="white")
    axes[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (dots: max-F1 threshold from validation)",
                xlim=(-0.01, 0.3))
    axes[1].set(xlabel="sensitivity (recall)", ylabel="PPV (precision)", title="Precision-recall")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_pr_curves.png", dpi=200)
    plt.close(fig)

    # ---- calibration + decision curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    for name, m in models.items():
        r = mm.reliability_curve(y_te, m["test"])
        axes[0].plot(r.mean_predicted, r.observed, "o-", ms=4, color=COLORS[name], label=name)
    axes[0].set(xlabel="predicted probability", ylabel="observed frequency of abnormal beats",
                title="Reliability diagram (INCART test, before recalibration)")
    pts = np.linspace(0.01, 0.6, 60)
    axes[1].plot(pts, mm.net_benefit_treat_all(y_te, pts), color="gray", ls="--", lw=1, label="flag every beat")
    axes[1].axhline(0, color="black", lw=0.8, label="flag no beat")
    for name, m in models.items():
        axes[1].plot(pts, mm.net_benefit(y_te, recal[name], pts), color=COLORS[name], lw=1.6, label=name)
    axes[1].set(xlabel="threshold probability (accepted false alarms per hit = p/(1-p))", ylabel="net benefit",
                title="Decision curve (recalibrated probabilities)", ylim=(-0.02, y_te.mean() + 0.02))
    for a in axes:
        a.grid(alpha=0.3)
        a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration_decision_curve.png", dpi=200)
    plt.close(fig)

    # ---- subgroups / fairness on INCART test
    groups = {"sex": meta_te["sex"].to_numpy(), "age group": meta_te["age"].map(age_group).to_numpy(),
              "diagnosis": meta_te["diagnosis"].map(diagnosis_group).to_numpy(),
              "signal quality": pd.qcut(meta_te["hf_noise"], 3, labels=["clean", "medium", "noisy"]).astype(str)
              .to_numpy(),
              "patient": meta_te["patient"].map(lambda q: f"P{int(q):02d}").to_numpy()}
    sub_rows, gaps = [], []
    for name, m in models.items():
        thr = mm.threshold_max_f1(y_va, m["val"])
        t = mm.subgroup_table(y_te, m["test"], thr, groups, meta_te["patient"].to_numpy())
        t.insert(0, "model", name)
        sub_rows.append(t)
        for g in ["sex", "age group", "diagnosis", "signal quality", "patient"]:
            gaps.append({"model": name, "group": g, **mm.equalized_odds_gap(t, g)})
    sub = pd.concat(sub_rows, ignore_index=True)
    sub.to_csv(REPORTS / "subgroups_incart.csv", index=False)
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(REPORTS / "fairness_gaps.csv", index=False)
    print("\nSubgroups (INCART test, max-F1 threshold from validation):")
    print(sub[sub.group != "patient"].round(3).to_string(index=False))
    print("\nEqualized-odds gaps (max - min across subgroup values):")
    print(gaps.round(3).to_string(index=False))

    # per-patient figure (hidden stratification) for the selected models
    pat_info = meta_te.groupby("patient").agg(sex=("sex", "first"), age=("age", "first"),
                                              abn=("label", "sum"), S=("aami_class", lambda c: (c == "S").sum()))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    names = list(models)
    width = 0.8 / len(names)
    order = pat_info.sort_values("abn").index
    for k, name in enumerate(names):
        t = sub[(sub.model == name) & (sub.group == "patient")].set_index("value")
        lab = [f"P{int(q):02d}" for q in order]
        x = np.arange(len(order)) + (k - (len(names) - 1) / 2) * width
        axes[0].bar(x, t.loc[lab, "sensitivity"], width, color=COLORS[name], label=name, edgecolor="white", lw=0.5)
        axes[1].bar(x, 100 * (1 - t.loc[lab, "specificity"]), width, color=COLORS[name], edgecolor="white", lw=0.5)
    axes[0].set_ylabel("sensitivity")
    axes[1].set_ylabel("false-positive rate (%)")
    axes[1].set_xticks(np.arange(len(order)), [f"P{int(q):02d}\n{pat_info.loc[q, 'sex']} {pat_info.loc[q, 'age']:.0f}"
                                              f"\n{pat_info.loc[q, 'abn']} abn\n{pat_info.loc[q, 'S']} S"
                                              for q in order], fontsize=7.5)
    axes[0].legend(fontsize=7.5, frameon=False, ncol=4, loc="upper left")
    for a in axes:
        a.grid(axis="y", alpha=0.3)
    axes[0].set_title("Per-patient performance on the INCART test patients (sorted by number of abnormal beats)",
                      fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORTS / "patient_performance.png", dpi=200)
    plt.close(fig)

    # ---- source hospital: MIT-BIH test subgroups for the zero-shot W2 model (its own threshold)
    mit = load_mitbih("raw")["test"]
    y_m, meta_m = mit[1], mit[2]
    if "sex" in meta_m:
        p_m = models["Zero-shot W2"]["mitbih"]
        tm = mm.subgroup_table(y_m, p_m, models["Zero-shot W2"]["source_thr"],
                               {"sex": meta_m["sex"].to_numpy(), "age group": meta_m["age"].map(age_group).to_numpy(),
                                "patient": meta_m["record_id"].astype(str).to_numpy()},
                               meta_m["record_id"].to_numpy())
        tm.to_csv(REPORTS / "subgroups_mitbih.csv", index=False)
        print("\nMIT-BIH test patients (source hospital), W2 model at its own threshold:")
        print(tm.round(3).to_string(index=False))

    threshold_sweep(models, y_te, meta_te)
    models["_runs"] = list(runs["run"])
    master_table(models, data["raw"])
    models.pop("_runs")

    summary = {"fine_tuned_run": best_ft.run, "hybrid_base_run": best_zs.run, "hybrid_coefficients": coef,
               "test_patients": int(meta_te.patient.nunique()), "test_hours": float(meta_te.record_id.nunique() * 0.5)}
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nSaved tables and figures to {REPORTS}")


if __name__ == "__main__":
    main()
