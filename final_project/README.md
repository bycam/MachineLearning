# Final project â€” Ward Monitor: multi-agent distributed heartbeat anomaly detection

**Team 6** Â· Machine Learning 2026-III Â· Universidad Distrital Francisco JosÃ© de Caldas
Brayan Javier RamÃ­rez Mendoza (20222020139) Â· AndrÃ©s NicolÃ¡s Mendoza Silva (20222020152) Â· Juliana Camila RincÃ³n Rojas (20231020013)

Deliverables (in `deliverables/`):
1. [System Design Document](deliverables/group6_1_system_design_document.pdf)
2. [Experimental Results and Analysis](deliverables/group6_2_experimental_results_and_analysis.pdf)
3. [Multi-Agent Analysis Report](deliverables/group6_3_multi_agent_analysis_report.pdf)
4. [Domain Integration and Validation](deliverables/group6_4_domain_integration_and_validation.pdf)
5. [Final Report (combined PDF)](deliverables/group6_final_project.pdf)

The demonstration video is [video/ward_monitor_demo.mp4](video/ward_monitor_demo.mp4) (5.8 min) and its narration
script is [docs/video_script.md](docs/video_script.md).

## The system

A simulated cardiac ward replays real, cardiologist-annotated heartbeats of K = 8 patients from MIT-BIH
(training, validation and test patients) or INCART (a second hospital, test only). Five learning agents run
on it:

| Agent | Sees | Decides | Learns with |
|---|---|---|---|
| Morphology detector | W2 ResNet1D logit + W4 VAE latent | alert / silent for each patient | DQN (numpy MLP 64-64) |
| Rhythm detector | RR features: prematurity, RR ratio (W6) | alert / silent | DQN |
| Novelty detector | W4 VAE anomaly score | alert / silent | DQN |
| Coordinator | alerts, confidences, patient risk, nurse fatigue | which beats (at most B = 2 per step) reach the nurse | DQN, Î³ = 0.8, target network |
| Learner | drift, precision, alert rate | none / recalibrate / ask labels / inject W5 GAN beats | DQN |

Baselines from W1: fixed-threshold rules (any alert, majority vote) and a centralized random forest.

## Main results (team reward per beat, held-out patients)

| System | MIT-BIH test (new patients) | INCART test (new hospital) |
|---|---:|---:|
| W1 rules: any alert | 0.039 | âˆ’0.086 |
| W1 centralized random forest | 0.072 | 0.094 |
| Full multi-agent system (3 seeds) | 0.042 (0.016â€“0.063) | âˆ’0.002 (âˆ’0.052â€“0.045) |
| **Rule detectors + learned coordinator** | **0.088** | **0.093** |
| Full system, adversarial training | 0.076 | 0.063 |

Emergent behaviour:
- **Graded trust.** Beats are escalated 2% of the time with no alert, 22% with one morphology or rhythm alert
  and 86% when all three detectors agree.
- **Specialization.** The rhythm detector learns to ignore synthetic anomalies that have normal timing.
- **Game theory.** With shared credit, the Nash equilibrium equals the team optimum (price of anarchy 0).

See the report for the ablations, scalability (4â€“16 beds), robustness (rogue sensors, device shift, GAN edge
cases) and limitations.

## Structure

```text
final_project/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ build_observations.py   # step 1: W2/W4/W5 models -> per-beat observations (PyTorch, run once)
â”‚   â”œâ”€â”€ nn.py                   # numpy MLP Q-network, Adam, replay buffer
â”‚   â”œâ”€â”€ agents/                 # detector.py, coordinator.py, learner.py, heuristics.py (W1 baselines)
â”‚   â”œâ”€â”€ environment/ward.py     # the monitoring ward (hospitals, device shift, GAN injection)
â”‚   â”œâ”€â”€ system.py               # interaction loop, rewards, metrics
â”‚   â”œâ”€â”€ train.py                # experiments: main, ablations, scalability, robustness
â”‚   â”œâ”€â”€ evaluate.py             # held-out scenarios, emergent-behaviour indices, game theory
â”‚   â”œâ”€â”€ report_figures.py       # figures of the report
â”‚   â””â”€â”€ make_video.py           # demonstration video (needs ffmpeg)
â”œâ”€â”€ data/                       # obs_mitbih.npz, obs_incart.npz, obs_gan.npz
â”œâ”€â”€ runs/                       # training histories (history.csv) and configurations
â”œâ”€â”€ checkpoints/                # trained agents (.npz)
â”œâ”€â”€ reports/                    # evaluation tables (.csv) and figures (.png)
â”œâ”€â”€ video/ Â· docs/ Â· deliverables/
```

## How to reproduce

From `final_project/`:

```powershell
python src\build_observations.py                       # only if data\ is missing (needs Workshops 1-6 data)
python src\train.py --experiment main --seeds 42 43 44  # ~2 min per run, numpy only
python src\train.py --experiment ablations
python src\train.py --experiment scalability
python src\train.py --experiment robust_spam_train
python src\evaluate.py                                  # ~15 min
python src\report_figures.py
python src\make_video.py                                # needs ffmpeg
```

This is an academic project and is not intended for clinical use.
