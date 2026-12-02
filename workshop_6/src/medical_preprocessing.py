"""
Medical data handling for Workshop 6: transfer from MIT-BIH (source hospital)
to the St Petersburg INCART 12-lead Arrhythmia Database (target hospital).

Why INCART: a different hospital, country, recording device and patient
population (32 Holter patients, many with coronary artery disease), recorded at
257 Hz instead of 360 Hz, annotated with the same beat labels, and with age,
sex and diagnosis per patient (needed for the fairness audit).

What this script does
  1. Downloads INCART from PhysioNet (~800 MB) if it is not there yet.
  2. Reads lead II (the lead closest to the MIT-BIH modified lead II).
  3. Modality-specific preprocessing of the continuous signal:
       - resolution normalization: polyphase resampling 257 Hz -> 360 Hz,
         so that one beat window covers the same 0.6 s as in MIT-BIH;
       - optional band-pass filter 0.5-40 Hz (removes baseline wander from
         breathing and electrode motion, powerline and muscle noise) -- kept as
         a separate variant for the preprocessing ablation, because the
         Workshop 2 model was trained on unfiltered MIT-BIH beats.
  4. Extracts the same beat window as Workshops 1-5 (0.2 s before and 0.4 s
     after the R-peak = 216 samples) and maps beat symbols to AAMI classes.
  5. Computes clinically useful side information per beat: RR intervals and
     prematurity (an S beat is premature), a simple signal-quality index,
     patient, age, sex and diagnosis.
  6. Splits INCART BY PATIENT (75 records come from 32 patients; records of
     the same patient never go to different splits) into
     adaptation-train / adaptation-validation / test.
  7. Adds the same side information (RR, age, sex) to the MIT-BIH beats in the
     exact Workshop 1 order, for the fairness audit in the source hospital.

Outputs (workshop_6/data/):
  processed/incart_X_raw.npy     (n, 216) resampled to 360 Hz, unfiltered
  processed/incart_X_filt.npy    (n, 216) resampled + band-pass 0.5-40 Hz
  processed/incart_X_native.npy  (n, 216) NOT resampled (257 Hz), ablation only
  processed/incart_meta.csv      one row per beat
  processed/mitbih_X_filt.npy    MIT-BIH beats band-passed (Workshop 1 order)
  processed/mitbih_meta.csv      MIT-BIH metadata + RR, age, sex
  incart_splits.json             patient-grouped split (committed to git)
  incart_patients.csv            age / sex / diagnosis / beats per patient
  ../reports/preprocessing_examples.png

Usage (from workshop_6/):
  python src/medical_preprocessing.py
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

W6_DIR = Path(__file__).resolve().parents[1]
REPO = W6_DIR.parent
DATA = W6_DIR / "data"
RAW = DATA / "raw" / "incartdb"
PROC = DATA / "processed"
REPORTS = W6_DIR / "reports"
SPLITS_PATH = DATA / "incart_splits.json"
W1_DATA = REPO / "workshop_1" / "data"
MITDB_RAW = W1_DATA / "raw" / "mitdb"

FS = 360                     # sampling rate the models were trained on
BEFORE, AFTER = 72, 144      # 0.2 s and 0.4 s at 360 Hz -> 216 samples
EXTRA_FILES = ["files-patients-diagnoses.txt", "record-descriptions.txt"]

AAMI_CLASSES = {"N": ["N", "L", "R", "e", "j"], "S": ["A", "a", "J", "S"],
                "V": ["V", "E"], "F": ["F"], "Q": ["/", "f", "Q", "?"]}
SYMBOL_TO_CLASS = {s: c for c, symbols in AAMI_CLASSES.items() for s in symbols}
BINARY = {"N": 0, "S": 1, "V": 1, "F": 1}          # Q beats excluded, as in W1


# ---------------------------------------------------------------- signal tools
def bandpass(signal, fs, low=0.5, high=40.0, order=2):
    """Zero-phase Butterworth band-pass (no shift of the R-peak)."""
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def resample_signal(signal, fs_in, fs_out=FS):
    """Polyphase resampling with an anti-aliasing filter (exact rational ratio)."""
    if fs_in == fs_out:
        return np.asarray(signal, dtype=np.float64)
    g = np.gcd(int(fs_out), int(fs_in))
    return resample_poly(signal, int(fs_out) // g, int(fs_in) // g)


def rr_features(samples, fs, n_local=10):
    """RR before/after each beat (s) and prematurity = RR_prev / mean of the previous n_local RR."""
    s = np.asarray(samples, dtype=np.float64)
    rr = np.diff(s) / fs
    rr_prev = np.concatenate([[np.nan], rr])
    rr_next = np.concatenate([rr, [np.nan]])
    local = pd.Series(rr_prev).rolling(n_local, min_periods=3).mean().shift(1).to_numpy()
    return rr_prev, rr_next, rr_prev / local


def extract_windows(signal, r_samples, before=BEFORE, after=AFTER):
    """Windows [r - before, r + after) for every R-peak; returns windows and a validity mask."""
    n = len(signal)
    ok = (r_samples - before >= 0) & (r_samples + after <= n)
    idx = r_samples[ok][:, None] + np.arange(-before, after)[None, :]
    return signal[idx].astype(np.float32), ok


def quality_index(raw, filtered, r_samples, ok, fs=FS):
    """
    Simple per-beat signal-quality indices (higher = noisier):
      hf_noise  = std of the >40 Hz residual / peak-to-peak of the filtered beat
      baseline  = peak-to-peak of the <0.5 Hz component within the beat (mV)
    """
    hf, _ = extract_windows(raw - bandpass(raw, fs, 0.5, 40.0) - _lowpass(raw, fs), r_samples[ok])
    base, _ = extract_windows(_lowpass(raw, fs), r_samples[ok])
    filt, _ = extract_windows(filtered, r_samples[ok])
    ptp = np.ptp(filt, axis=1) + 1e-6
    return hf.std(axis=1) / ptp, np.ptp(base, axis=1)


def _lowpass(signal, fs, cut=0.5):
    sos = butter(2, cut, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def beats_from_record(signal, fs, ann_samples, ann_symbols):
    """
    All modality-specific steps for one record. Returns a dict of arrays for
    the beats that belong to the N/S/V/F classes and fit in the signal.
    """
    ann_samples = np.asarray(ann_samples)
    ann_symbols = np.asarray(ann_symbols)
    is_beat = np.array([s in SYMBOL_TO_CLASS for s in ann_symbols])
    beat_samples, beat_symbols = ann_samples[is_beat], ann_symbols[is_beat]
    rr_prev, rr_next, prem = rr_features(beat_samples, fs)      # RR uses ALL beats (incl. Q)

    keep = np.array([SYMBOL_TO_CLASS[s] in BINARY for s in beat_symbols])
    r_native = beat_samples[keep]
    r360 = np.round(r_native * FS / fs).astype(np.int64)

    x_raw = resample_signal(signal, fs)
    x_filt = resample_signal(bandpass(signal, fs), fs)
    win_raw, ok = extract_windows(x_raw, r360)
    win_filt, _ = extract_windows(x_filt, r360)
    hf_noise, baseline = quality_index(x_raw, x_filt, r360, ok)

    # Ablation only: windows taken directly at the native rate (no resampling)
    win_native, ok_native = extract_windows(np.asarray(signal, dtype=np.float64), r_native)
    both = ok & ok_native
    sel_native = both[ok]                       # positions within the 'ok' subset

    symbols = beat_symbols[keep][ok][sel_native]
    classes = np.array([SYMBOL_TO_CLASS[s] for s in symbols])
    return {
        "X_raw": win_raw[sel_native], "X_filt": win_filt[sel_native],
        "X_native": win_native[both[ok_native]],
        "sample": r_native[ok][sel_native], "symbol": symbols, "aami_class": classes,
        "label": np.array([BINARY[c] for c in classes], dtype=np.int64),
        "rr_prev": rr_prev[keep][ok][sel_native], "rr_next": rr_next[keep][ok][sel_native],
        "prematurity": prem[keep][ok][sel_native],
        "hf_noise": hf_noise[sel_native], "baseline_mv": baseline[sel_native],
    }


# ---------------------------------------------------------------- metadata
def parse_age_sex(comments):
    """Age and sex from WFDB header comments ('<age>: 65 <sex>: M ...' or '69 M ...')."""
    text = " ".join(comments)
    age = re.search(r"<age>:\s*(\d+)", text)
    sex = re.search(r"<sex>:\s*([MFmf])", text)
    if age and sex:
        return int(age.group(1)), sex.group(1).upper()
    m = re.search(r"(?<![\d.])(-?\d{1,3})\s+([MFmf])\b", text)
    if m:
        age_val = int(m.group(1))
        return (age_val if age_val > 0 else np.nan), m.group(2).upper()      # -1 = unknown
    return (int(age.group(1)) if age else np.nan), (sex.group(1).upper() if sex else "?")


def parse_patients(path):
    """files-patients-diagnoses.txt -> {record: (patient number, diagnosis)}."""
    lines = Path(path).read_text().splitlines() + [""]
    out, i = {}, 0
    while i < len(lines):
        m = re.match(r"\s*patient\s+(\d+)", lines[i])
        if m:
            patient = int(m.group(1))
            records = lines[i + 1].split()
            diagnosis = lines[i + 2].strip() if i + 2 < len(lines) and not \
                re.match(r"\s*patient\s+\d+", lines[i + 2]) else ""
            for r in records:
                out[r] = (patient, diagnosis or "not reported")
            i += 3 if diagnosis else 2
        else:
            i += 1
    return out


# ---------------------------------------------------------------- split
def patient_split(meta, n_test=12, n_val=6, seed_start=0):
    """
    Random patient-grouped split that keeps every split clinically usable:
    enough S and V beats in each split and both sexes in the test set.
    The first seed that satisfies the constraints is used (reproducible).
    """
    per_patient = meta.groupby("patient").agg(
        S=("aami_class", lambda c: (c == "S").sum()), V=("aami_class", lambda c: (c == "V").sum()),
        sex=("sex", "first"))
    patients = per_patient.index.to_numpy()
    mins = {"train": (100, 500), "val": (20, 200), "test": (100, 500)}
    for seed in range(seed_start, seed_start + 5000):
        perm = np.random.default_rng(seed).permutation(patients)
        groups = {"test": perm[:n_test], "val": perm[n_test:n_test + n_val], "train": perm[n_test + n_val:]}
        ok = all(per_patient.loc[g, "S"].sum() >= mins[k][0] and per_patient.loc[g, "V"].sum() >= mins[k][1]
                 for k, g in groups.items())
        sexes = per_patient.loc[groups["test"], "sex"]
        sex_ok = (per_patient.sex == "?").all() or ((sexes == "M").sum() >= 4 and (sexes == "F").sum() >= 4)
        if ok and sex_ok:
            return {k: sorted(int(p) for p in g) for k, g in groups.items()}, seed
    raise RuntimeError("No split satisfies the constraints; relax the minimum counts.")


# ---------------------------------------------------------------- loaders (used by the other scripts)
def zscore(X):
    """Per-beat z-score, identical to Workshop 2 (shape, not amplitude, matters)."""
    X = np.asarray(X, dtype=np.float32)
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def load_incart(variant="raw"):
    """{split: (X z-scored, y, meta)} for INCART; variant = raw | filt | native."""
    X = zscore(np.load(PROC / f"incart_X_{variant}.npy"))
    meta = pd.read_csv(PROC / "incart_meta.csv", dtype={"record_id": str})
    y = meta["label"].to_numpy().astype(np.int64)
    out = {}
    for split in ["train", "val", "test"]:
        idx = np.flatnonzero(meta["split"].to_numpy() == split)
        out[split] = (X[idx], y[idx], meta.iloc[idx].reset_index(drop=True))
    return out


def load_mitbih(variant="raw"):
    """{split: (X z-scored, y, meta)} for MIT-BIH with the Workshop 1 patient split."""
    X = np.load(W1_DATA / "processed" / "X.npy") if variant == "raw" else np.load(PROC / "mitbih_X_filt.npy")
    meta_path = PROC / "mitbih_meta.csv"
    meta = pd.read_csv(meta_path if meta_path.exists() else W1_DATA / "processed" / "metadata.csv",
                       dtype={"record_id": str}, low_memory=False)
    splits = json.loads((W1_DATA / "splits.json").read_text())
    X, y = zscore(X), meta["label"].to_numpy().astype(np.int64)
    out = {}
    for split, key in [("train", "train_indices"), ("val", "validation_indices"), ("test", "test_indices")]:
        idx = np.array(splits[key])
        out[split] = (X[idx], y[idx], meta.iloc[idx].reset_index(drop=True))
    return out


def medical_augment(beat, rng=np.random):
    """
    ECG-specific augmentation for fine-tuning (training only, z-scored beat).
    Every transformation mimics a real source of variability between devices,
    hospitals and patients and keeps the beat type unchanged:
      - gain change (electrode contact, body habitus)               x U(0.85, 1.15)
      - R-peak annotation jitter                                    +/- 3 samples (8 ms)
      - mild time warp around the R-peak (heart-rate dependent      x U(0.95, 1.05)
        QRS/QT duration, device timing)
      - baseline wander (respiration, < 0.5 Hz)
      - powerline interference: 50 Hz (Europe/Russia) or 60 Hz (USA)
      - EMG / electrode noise (white noise)
    Deliberately NOT used: polarity inversion, large shifts, cropping or
    flips -- an inverted or shifted QRS is clinically a different finding.
    """
    n = len(beat)
    t = np.arange(n, dtype=np.float64)
    warp = rng.uniform(0.95, 1.05)
    src = BEFORE + (t - BEFORE) / warp + rng.randint(-3, 4)
    beat = np.interp(src, t, beat) * rng.uniform(0.85, 1.15)
    sec = t / FS
    beat = beat + 0.1 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * sec + rng.uniform(0, 2 * np.pi))
    beat = beat + rng.uniform(0, 0.05) * np.sin(2 * np.pi * rng.choice([50.0, 60.0]) * sec
                                                + rng.uniform(0, 2 * np.pi))
    beat = beat + rng.normal(0, rng.uniform(0, 0.05), n)
    return beat.astype(np.float32)


# ---------------------------------------------------------------- main steps
def download():
    import wfdb
    if not list(RAW.glob("*.hea")):
        print("Downloading INCART from PhysioNet (~800 MB, may take 10-20 minutes)...")
        RAW.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database("incartdb", str(RAW))
    missing = [f for f in EXTRA_FILES if not (RAW / f).exists()]
    if missing:
        wfdb.dl_files("incartdb", str(RAW), missing)


def build_incart():
    import wfdb
    patients = parse_patients(RAW / "files-patients-diagnoses.txt")
    records = sorted(p.stem for p in RAW.glob("*.hea"))
    parts, meta_rows, skipped = {"X_raw": [], "X_filt": [], "X_native": []}, [], {}
    for k, rec_id in enumerate(records):
        header = wfdb.rdheader(str(RAW / rec_id))
        lead = header.sig_name.index("II")
        rec = wfdb.rdrecord(str(RAW / rec_id), channels=[lead])
        ann = wfdb.rdann(str(RAW / rec_id), "atr")
        for s in ann.symbol:
            if s not in SYMBOL_TO_CLASS or SYMBOL_TO_CLASS[s] not in BINARY:
                skipped[s] = skipped.get(s, 0) + 1
        b = beats_from_record(rec.p_signal[:, 0], rec.fs, ann.sample, ann.symbol)
        age, sex = parse_age_sex(header.comments or [])
        patient, diagnosis = patients.get(rec_id, (np.nan, "not reported"))
        for key in parts:
            parts[key].append(b[key])
        n = len(b["label"])
        meta_rows.append(pd.DataFrame({
            "record_id": rec_id, "patient": patient, "age": age, "sex": sex, "diagnosis": diagnosis,
            "sample": b["sample"], "symbol": b["symbol"], "aami_class": b["aami_class"],
            "label": b["label"], "rr_prev": b["rr_prev"], "rr_next": b["rr_next"],
            "prematurity": b["prematurity"], "hf_noise": b["hf_noise"], "baseline_mv": b["baseline_mv"]}))
        print(f"\r  {k + 1}/{len(records)} records ({rec_id}: {n:,} beats, fs {rec.fs} Hz, "
              f"age {age}, sex {sex}, patient {patient})   ", end="")
    print()
    meta = pd.concat(meta_rows, ignore_index=True)
    PROC.mkdir(parents=True, exist_ok=True)
    for key, arrs in parts.items():
        np.save(PROC / f"incart_{key}.npy", np.concatenate(arrs))
    meta.to_csv(PROC / "incart_meta.csv", index=False)
    print("Annotations not used (non-beat or Q):", dict(sorted(skipped.items(), key=lambda t: -t[1])))
    return meta


def build_mitbih():
    """RR, age and sex for the MIT-BIH beats, in the exact Workshop 1 order; band-passed copy."""
    import wfdb
    meta = pd.read_csv(W1_DATA / "processed" / "metadata.csv", dtype={"record_id": str})
    X_w1 = np.load(W1_DATA / "processed" / "X.npy", mmap_mode="r")
    if not list(MITDB_RAW.glob("*.hea")):
        print("Downloading MIT-BIH (~90 MB)...")
        MITDB_RAW.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database("mitdb", str(MITDB_RAW))
    X_filt = np.zeros(X_w1.shape, dtype=np.float32)
    extra = {c: np.full(len(meta), np.nan) for c in ["rr_prev", "rr_next", "prematurity", "age"]}
    sex = np.full(len(meta), "?", dtype=object)
    max_diff = 0.0
    for rec_id, rows in meta.groupby("record_id").groups.items():
        rec = wfdb.rdrecord(str(MITDB_RAW / rec_id))
        ann = wfdb.rdann(str(MITDB_RAW / rec_id), "atr")
        sig = rec.p_signal[:, 0]
        is_beat = np.array([s in SYMBOL_TO_CLASS for s in ann.symbol])
        bs = np.asarray(ann.sample)[is_beat]
        rr_prev, rr_next, prem = rr_features(bs, rec.fs)
        pos = {s: i for i, s in enumerate(bs)}
        rows = np.asarray(rows)
        r = meta.loc[rows, "sample"].to_numpy()
        j = np.array([pos[s] for s in r])
        extra["rr_prev"][rows], extra["rr_next"][rows], extra["prematurity"][rows] = rr_prev[j], rr_next[j], prem[j]
        a, s = parse_age_sex(rec.comments or [])
        extra["age"][rows], sex[rows] = a, s
        win_raw, _ = extract_windows(sig, r)
        win_f, _ = extract_windows(bandpass(sig, rec.fs), r)
        max_diff = max(max_diff, float(np.abs(win_raw - X_w1[rows]).max()))
        X_filt[rows] = win_f
    assert max_diff < 1e-4, f"Re-extracted MIT-BIH beats differ from Workshop 1 (max diff {max_diff})"
    for c, v in extra.items():
        meta[c] = v
    meta["sex"] = sex
    np.save(PROC / "mitbih_X_filt.npy", X_filt)
    meta.to_csv(PROC / "mitbih_meta.csv", index=False)
    print(f"MIT-BIH: {len(meta):,} beats re-extracted (identical to Workshop 1, max diff {max_diff:.1e}); "
          f"ages {np.nanmin(extra['age']):.0f}-{np.nanmax(extra['age']):.0f}, "
          f"{(sex == 'M').mean():.0%} of beats from men")


def plot_examples(meta):
    X = {k: np.load(PROC / f"incart_{k}.npy", mmap_mode="r") for k in ["X_raw", "X_filt", "X_native"]}
    mit = np.load(W1_DATA / "processed" / "X.npy", mmap_mode="r")
    mit_meta = pd.read_csv(W1_DATA / "processed" / "metadata.csv")
    t = (np.arange(216) - BEFORE) / FS * 1000
    fig, axes = plt.subplots(2, 4, figsize=(16, 6), sharex=True)
    for row, cls in enumerate(["N", "V"]):
        i_mit = np.flatnonzero(mit_meta.aami_class.to_numpy() == cls)[100]
        noisy = meta[(meta.aami_class == cls)].sort_values("baseline_mv").index[-200]
        panels = [(mit[i_mit], f"MIT-BIH (source), {cls} beat, 360 Hz"),
                  (X["X_native"][noisy], f"INCART {cls}, native 257 Hz (no resampling)"),
                  (X["X_raw"][noisy], f"INCART {cls}, resampled to 360 Hz"),
                  (X["X_filt"][noisy], f"INCART {cls}, resampled + band-pass 0.5-40 Hz")]
        for ax, (beat, title) in zip(axes[row], panels):
            ax.plot(t, beat, color="black", lw=1)
            ax.axvline(0, color="gray", ls=":", lw=0.8)
            ax.set_title(title, fontsize=9)
            ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("ms from R-peak")
    for ax in axes[:, 0]:
        ax.set_ylabel("mV")
    fig.tight_layout()
    fig.savefig(REPORTS / "preprocessing_examples.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-mitbih", action="store_true")
    p.add_argument("--only-mitbih", action="store_true", help="redo only the MIT-BIH metadata")
    args = p.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.only_mitbih:
        build_mitbih()
        return

    download()
    meta = build_incart()
    if meta["patient"].isna().any():
        raise RuntimeError("Some records have no patient number (check files-patients-diagnoses.txt)")

    splits, seed = patient_split(meta)
    meta["split"] = meta["patient"].map({p: k for k, ps in splits.items() for p in ps})
    meta.to_csv(PROC / "incart_meta.csv", index=False)
    rec_by_split = {k: sorted(meta.loc[meta.split == k, "record_id"].unique()) for k in splits}
    SPLITS_PATH.write_text(json.dumps({"seed": seed, "patients": splits, "records": rec_by_split},
                                      indent=1))

    pat = meta.groupby("patient").agg(records=("record_id", lambda r: " ".join(sorted(set(r)))),
                                      age=("age", "first"), sex=("sex", "first"),
                                      diagnosis=("diagnosis", "first"), split=("split", "first"),
                                      beats=("label", "size"), abnormal=("label", "sum"),
                                      S=("aami_class", lambda c: (c == "S").sum()),
                                      V=("aami_class", lambda c: (c == "V").sum()),
                                      F=("aami_class", lambda c: (c == "F").sum()))
    pat.to_csv(DATA / "incart_patients.csv")

    print(f"\nINCART: {len(meta):,} beats from {meta.patient.nunique()} patients "
          f"({meta.record_id.nunique()} records)")
    print(meta.aami_class.value_counts().reindex(["N", "S", "V", "F"]).to_string())
    print(f"\nPatient split (seed {seed}):")
    summary = meta.groupby("split").agg(patients=("patient", "nunique"), beats=("label", "size"),
                                        abnormal_pct=("label", lambda y: 100 * y.mean()),
                                        S=("aami_class", lambda c: (c == "S").sum()),
                                        V=("aami_class", lambda c: (c == "V").sum()),
                                        F=("aami_class", lambda c: (c == "F").sum()),
                                        men_pct=("sex", lambda s: 100 * (s == "M").mean()),
                                        mean_age=("age", "mean"))
    print(summary.reindex(["train", "val", "test"]).round(1).to_string())
    print(f"\nPatients: {(pat.sex == 'M').sum()} men, {(pat.sex == 'F').sum()} women, "
          f"{(pat.sex == '?').sum()} unknown; age {pat.age.min()}-{pat.age.max()}")

    if not args.skip_mitbih:
        build_mitbih()
    plot_examples(meta)
    print(f"\nSaved data to {PROC} and split to {SPLITS_PATH}")


if __name__ == "__main__":
    main()
