# Machine Learning 2026-III â€” Team 6: ECG Heartbeat Anomaly Detection

Universidad Distrital Francisco JosÃ© de Caldas Â· Prof. Carlos A. Sierra

**Team:** Brayan Javier RamÃ­rez Mendoza (20222020139) Â· AndrÃ©s NicolÃ¡s Mendoza Silva (20222020152) Â·
Juliana Camila RincÃ³n Rojas (20231020013)

We detect abnormal heartbeats (supraventricular S, ventricular V and fusion F, AAMI EC57 classes) in
ambulatory ECGs. The model is trained on the MIT-BIH Arrhythmia Database with patient-grouped splits, and
in Workshop 6 it is transferred to a second hospital (St Petersburg INCART database).

| Workshop | Topic | Folder | Main result (test patients) |
|---|---|---|---|
| 1 | Data, EDA, classical baselines | [workshop_1](workshop_1) | Random forest F1 0.700, PR-AUC 0.770 |
| 2 | Deep learning: ResNet1D | [workshop_2](workshop_2) | F1 0.790, PR-AUC 0.827 |
| 3 | Reinforcement learning: adaptive alarm threshold (DQN) | [workshop_3](workshop_3) | F1 0.867, false alarms 16/h vs. 65/h |
| 4 | Autoencoders and VAEs (unsupervised) | [workshop_4](workshop_4) | VAE + KL ROC-AUC 0.801 |
| 5 | GANs and synthetic data augmentation | [workshop_5](workshop_5) | PR-AUC 0.852 with vanilla-GAN beats |
| 6 | Medical domain transfer and clinical integration | [workshop_6](workshop_6) | INCART: hybrid CNN + RR PR-AUC 0.947, Se 0.863, Sp 0.992 |
| Final | Multi-agent distributed anomaly detection (Ward Monitor) | [final_project](final_project) | Learned coordinator: reward 0.088 / 0.093 (new patients / new hospital) |

**Final report:** [workshop_6/group6_medical_final_report.pdf](workshop_6/group6_medical_final_report.pdf) Â·
**Final tag:** `v1.0-medical-final`

**Datasets (PhysioNet):**
- MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/
- St Petersburg INCART 12-lead Arrhythmia Database: https://physionet.org/content/incartdb/

**Reproduction:** each workshop folder has its own README, `requirements.txt` and `src/` scripts. The data
are downloaded automatically with `wfdb` (Workshop 2 `prepare_data.py` for MIT-BIH, Workshop 6
`medical_preprocessing.py` for INCART). Downloaded data are not versioned. Checkpoints, tables and figures are.

This is an academic project and is not intended for clinical use.
