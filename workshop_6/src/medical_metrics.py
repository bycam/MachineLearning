"""
Clinical evaluation metrics for beat-level arrhythmia detection.

Positive class = abnormal beat (S, V or F): the beats a clinician must review.
  sensitivity  share of abnormal beats detected            -> missed arrhythmias
  specificity  share of normal beats not flagged           -> alarm burden
  PPV          share of alarms that are real abnormal beats -> trust in the alarms
  NPV          share of "normal" calls that are correct
  LR+          sensitivity / (1 - specificity): how much an alarm raises the odds
  false alarms per hour of recording (alarm fatigue in monitoring)

Uncertainty:
  - Wilson 95% intervals (beats treated as independent: optimistic), and
  - PATIENT-LEVEL bootstrap 95% intervals: patients are resampled with
    replacement together with all their beats. Beats of the same patient are
    strongly correlated, so this is the honest interval with 12 test patients.

Also: operating points chosen on validation, calibration (ECE, Brier,
reliability curve, Platt recalibration), decision-curve analysis (net
benefit; Vickers & Elkin, 2006) and subgroup metrics for the fairness audit.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

CLASSES = ["N", "S", "V", "F"]


# ---------------------------------------------------------------- basics
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pr_auc(y, p):
    return float(average_precision_score(y, p)) if 0 < np.mean(y) < 1 else np.nan


def roc_auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < np.mean(y) < 1 else np.nan


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    den = 1 + z ** 2 / n
    centre = (ph + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return (float(centre - half), float(centre + half))


def _div(a, b):
    return a / b if b > 0 else np.nan


def clinical_metrics(y, p, threshold, hours=None):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= threshold
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    tn, fn = int((~y & ~pred).sum()), int((y & ~pred).sum())
    se, sp = _div(tp, tp + fn), _div(tn, tn + fp)
    out = {"sensitivity": se, "specificity": sp, "PPV": _div(tp, tp + fp), "NPV": _div(tn, tn + fn),
           "F1": _div(2 * tp, 2 * tp + fp + fn), "LR+": _div(se, 1 - sp) if sp < 1 else np.inf,
           "TP": tp, "FP": fp, "TN": tn, "FN": fn,
           "sensitivity CI": wilson(tp, tp + fn), "specificity CI": wilson(tn, tn + fp),
           "PPV CI": wilson(tp, tp + fp), "NPV CI": wilson(tn, tn + fn)}
    out["false alarms / h"] = fp / hours if hours else np.nan
    return out


def per_class_detection(pred, classes):
    """Share of beats flagged as abnormal within each AAMI class (N: false-positive rate)."""
    pred, classes = np.asarray(pred).astype(bool), np.asarray(classes)
    return {c: float(pred[classes == c].mean()) if (classes == c).any() else np.nan for c in CLASSES}


# statistic factories for the bootstrap
def sens_at(thr):
    return lambda y, p: clinical_metrics(y, p, thr)["sensitivity"]


def spec_at(thr):
    return lambda y, p: clinical_metrics(y, p, thr)["specificity"]


def ppv_at(thr):
    return lambda y, p: clinical_metrics(y, p, thr)["PPV"]


def patient_bootstrap(y, p, patients, statistic, n_boot=1000, seed=0):
    """(point estimate, 2.5th percentile, 97.5th percentile), resampling patients with replacement."""
    y, p, patients = np.asarray(y), np.asarray(p), np.asarray(patients)
    groups = [np.flatnonzero(patients == g) for g in np.unique(patients)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < y[idx].mean() < 1:
            vals.append(statistic(y[idx], p[idx]))
    vals = np.asarray(vals, dtype=float)
    return float(statistic(y, p)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


# ---------------------------------------------------------------- operating points (validation data)
def threshold_max_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def threshold_for_sensitivity(y, p, target):
    """Highest threshold whose sensitivity on the given (validation) data is >= target."""
    p_pos = np.sort(np.asarray(p)[np.asarray(y) == 1])
    k = int(np.floor((1 - target) * len(p_pos)))
    return float(p_pos[min(max(k, 0), len(p_pos) - 1)])


# ---------------------------------------------------------------- calibration
def expected_calibration_error(y, p, n_bins=10):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def reliability_curve(y, p, n_bins=10):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return pd.DataFrame([{"mean_predicted": p[bins == b].mean(), "observed": y[bins == b].mean(),
                          "n": int((bins == b).sum())} for b in range(n_bins) if (bins == b).any()])


def platt_recalibrate(y_val, p_val):
    """p' = sigmoid(a * logit(p) + b), fitted on validation patients; returns a function."""
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p_val)[:, None], y_val)
    return lambda q: lr.predict_proba(logit(q)[:, None])[:, 1]


# ---------------------------------------------------------------- decision curve analysis
def net_benefit(y, p, thresholds):
    """
    Net benefit = TP/n - FP/n * pt/(1 - pt). pt is the probability at which a
    clinician is indifferent between reviewing a beat and ignoring it, so
    pt/(1 - pt) is the number of false alarms one true detection is worth.
    """
    y, p, n = np.asarray(y), np.asarray(p), len(y)
    out = []
    for pt in thresholds:
        pred = p >= pt
        out.append(((pred & (y == 1)).sum() - (pred & (y == 0)).sum() * pt / (1 - pt)) / n)
    return np.asarray(out)


def net_benefit_treat_all(y, thresholds):
    prev = float(np.mean(y))
    return np.asarray([prev - (1 - prev) * pt / (1 - pt) for pt in thresholds])


# ---------------------------------------------------------------- subgroups / fairness
def subgroup_table(y, p, threshold, groups, patients):
    """
    Metrics per value of each grouping variable. groups = {name: array of values}.
    Sensitivity is reported only with >= 20 abnormal beats in the subgroup
    (otherwise NaN), because a handful of beats gives meaningless rates.
    """
    y, p, patients = np.asarray(y), np.asarray(p), np.asarray(patients)
    pred = p >= threshold
    rows = []
    for gname, values in groups.items():
        values = np.asarray(values, dtype=object)
        for v in pd.unique(values[pd.notna(values)]):
            m = values == v
            yy, pp, pr = y[m], p[m], pred[m]
            n_abn = int(yy.sum())
            rows.append({"group": gname, "value": v, "patients": len(np.unique(patients[m])), "beats": int(m.sum()),
                         "abnormal": n_abn,
                         "sensitivity": pr[yy == 1].mean() if n_abn >= 20 else np.nan,
                         "specificity": 1 - pr[yy == 0].mean() if (yy == 0).any() else np.nan,
                         "FPR (%)": 100 * pr[yy == 0].mean() if (yy == 0).any() else np.nan,
                         "PPV": yy[pr].mean() if pr.any() else np.nan,
                         "PR-AUC": pr_auc(yy, pp) if n_abn >= 20 else np.nan})
    return pd.DataFrame(rows)


def equalized_odds_gap(table, group):
    """Largest difference in sensitivity and in false-positive rate between values of one grouping variable."""
    t = table[table.group == group]
    s, f = t.dropna(subset=["sensitivity"]), t.dropna(subset=["FPR (%)"])
    return {"values compared": len(s),
            "sensitivity gap": float(s.sensitivity.max() - s.sensitivity.min()) if len(s) > 1 else np.nan,
            "lowest sensitivity": f"{s.loc[s.sensitivity.idxmin(), 'value']}" if len(s) else "",
            "FPR gap (pp)": float(f["FPR (%)"].max() - f["FPR (%)"].min()) if len(f) > 1 else np.nan,
            "highest FPR": f"{f.loc[f['FPR (%)'].idxmax(), 'value']}" if len(f) else ""}
