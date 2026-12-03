# Team 6 — ECG Anomaly Detection

## Workshop 6: Medical Domain Adaptation and Clinical Integration (final)

Final report: [group6_medical_final_report.pdf](group6_medical_final_report.pdf) · Repository tag: `v1.0-medical-final`

### 1. What this workshop does

Our project has always worked on a medical task: detecting abnormal heartbeats (AAMI classes S, V and F)
in ambulatory ECGs from the MIT-BIH Arrhythmia Database. For the final workshop, the medical adaptation
is the one every clinical model faces at deployment: **moving to another hospital**. The Workshop 1–5
models are transferred to the **St Petersburg INCART 12-lead Arrhythmia Database**, which differs from
MIT-BIH in country, recorder, sampling rate (257 Hz vs. 360 Hz), lead and patient population. Then they are
evaluated with clinical metrics, explained, audited by subgroup and assessed for deployment.

| | Source: MIT-BIH Arrhythmia | Target: INCART |
|---|---|---|
| Link | https://physionet.org/content/mitdb/ | https://physionet.org/content/incartdb/ |
| Records / patients | 48 / 47 | 75 / 32 (age 18–80, 18 men / 14 women) |
| Sampling, lead | 360 Hz, modified lead II | 257 Hz → resampled to 360 Hz, lead II |
| Beats (N/S/V/F) | 101,418 | 175,790 (153,607 / 1,958 / 20,006 / 219) |
| Split | Workshop 1 patient split | 14 adaptation / 6 validation / 12 test patients |

### 2. Main results (12 INCART test patients, 65,293 beats)

| Method | ROC AUC | PR AUC | Sensitivity | Specificity | PPV | S detected | V detected | False alarms / h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 random forest (as shipped) | 0.637 | 0.215 | 0.448 | 0.734 | 0.169 | 6.3% | 52.7% | 1,108 |
| W2 ResNet1D, as shipped (MIT-BIH threshold) | 0.844 | 0.726 | 0.692 | 0.925 | 0.528 | 2.4% | 83.4% | 311 |
| W2 ResNet1D, threshold re-tuned | 0.844 | 0.726 | 0.602 | 0.987 | 0.851 | 0.4% | 73.1% | 53 |
| W4 VAE (unsupervised) | 0.379 | 0.080 | 0.959 | 0.188 | 0.125 | 82.0% | 98.7% | 3,379 |
| W5 GAN-augmented ResNet1D | 0.861 | 0.761 | 0.565 | 0.998 | 0.976 | 0.0% | 68.6% | 7 |
| W6 fine-tuned (band-pass input) | 0.867 | 0.778 | 0.676 | 0.984 | 0.835 | 0.7% | 81.5% | 67 |
| **W6 hybrid CNN + RR features** | **0.986** | **0.947** | **0.863** | **0.992** | **0.926** | **93.6%** | **85.4%** | **34** |

Key findings:
- **Domain shift:** the source model drops from PR-AUC 0.827 (MIT-BIH test) to 0.726 (INCART test).
  The MIT-BIH threshold produces 311 false alarms per hour.
- **Preprocessing:** resampling 257 → 360 Hz is essential (0.609 without it). The 0.5–40 Hz band-pass filter
  helps after fine-tuning (+0.016).
- **Transfer strategies** (mean of 2 seeds): zero-shot 0.726, AdaBN 0.731, head only 0.732, partial
  fine-tuning 0.762, full fine-tuning 0.763, from scratch 0.761.
  - Fine-tuning causes **catastrophic forgetting**: MIT-BIH PR-AUC falls 0.827 → 0.55.
  - With only 2 labelled patients, adaptation is worse than doing nothing.
- **Hidden stratification:** every beat-morphology model misses more than 99% of supraventricular beats.
  Adding the cardiologist's timing criterion (prematurity and compensatory pause from RR intervals) in a
  6-parameter hybrid fixes it. The hybrid is also the best calibrated model (ECE 0.005) and has the highest
  net benefit.
- **Interpretability:** Integrated Gradients and Grad-CAM show that the network looks at the QRS complex,
  which is correct for V beats and explains its blindness to S beats. The attributions pass a deletion
  faithfulness test for the adapted model, but not for the zero-shot model.
- **Limitations:** only 12 test patients, so the confidence intervals are wide (hybrid sensitivity 0.64–0.99).
  The ventricular beats of one acute-MI patient are missed by every model. This is an academic project and is
  not for clinical use.

### 3. Structure

```text
workshop_6/
├── group6_medical_final_report.pdf
├── src/
│   ├── medical_preprocessing.py  # INCART download, lead II, resampling, band-pass, beats, RR, patient split, ECG augmentation
│   ├── transfer.py               # zero-shot, AdaBN, head-only, partial / full fine-tuning, scratch; suites main | ablations | extra
│   ├── medical_metrics.py        # Se, Sp, PPV, NPV, LR+, alarms/h, patient bootstrap, calibration, decision curves, subgroups
│   ├── evaluate_medical.py       # strategy tables, hybrid CNN + RR, operating points, threshold sweep, fairness, master table W1-W6
│   └── interpretability.py       # Grad-CAM 1D, Integrated Gradients, waveform-region analysis, deletion test, 15 cases
├── data/
│   ├── incart_splits.json        # patient-grouped split (raw/ and processed/ are not versioned)
│   └── incart_patients.csv       # age, sex, diagnosis, split and beat counts per patient
├── checkpoints/                  # 31 transferred models (*.pt)
├── runs/workshop6/               # probabilities (val, test, MIT-BIH test) and training histories per run
└── reports/                      # all tables (.csv) and figures (.png) of the report
```

### 4. How to reproduce

Use the same environment as Workshops 2–5 (`pip install -r requirements.txt`). You need
`workshop_1/data/processed` (MIT-BIH beats, created in Workshop 2) and the Workshop 2/4/5 checkpoints.
From `workshop_6`:

```powershell
python src\medical_preprocessing.py                     # downloads INCART (~800 MB), builds beats and split (~15 min)
python src\transfer.py --suite main --epochs 4          # 10 runs (~1 h 50 min on CPU)
python src\transfer.py --suite ablations --epochs 4     # 14 runs (~1 h 40 min)
python src\transfer.py --suite extra --epochs 4         # 7 runs (~40 min)
python src\evaluate_medical.py                          # clinical evaluation (~8 min)
python src\interpretability.py                          # explanations (~5 min)
```

A quick test: `python src\transfer.py --strategy full --smoke`. If a suite is interrupted, run it again:
the runs that already finished are skipped.

### 5. References for the data

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE EMB Mag. 2001;20(3):45–50.
- Tihonenko V, et al. St Petersburg INCART 12-lead Arrhythmia Database. PhysioNet; 2008. doi:10.13026/C2V88N.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation. 2000;101(23):e215–e220.
