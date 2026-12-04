# Ward Monitor — demonstration video script (5.8 min)

The video (video/ward_monitor_demo.mp4) has on-screen captions; the narration below can be recorded over it.

## 0:00 Title (8 s)
Hello, we are Team 6. This is Ward Monitor, a multi-agent system that learns to detect abnormal heartbeats across a whole hospital ward.

## 0:08 The problem: alarm fatigue (30 s)
Each monitored patient produces about 4,500 heartbeats per hour, and in intensive care most arrhythmia alarms are false. The evidence is distributed across sensors and patients, and nurse attention is a shared, limited resource. We asked whether learning agents can decide together when to call the nurse.

## 0:38 Five agents, six workshops (22 s)
Three detectors watch different sensors: beat morphology from our Workshop 2 network and Workshop 4 latent space, rhythm from RR intervals, and novelty from the VAE score. A coordinator can escalate at most two beats per step to a nurse who gets tired with false alarms. A learner maintains the models with recalibration, labels or GAN beats from Workshop 5. All agents learn with deep Q-learning, as in Workshop 3.

## 1:00 Learning curves (27 s)
In about forty episodes the team reward rises from strongly negative to positive in three independent seeds, and validation false escalations fall by more than half.

## 1:27 Emergent specialization (25 s)
Nobody tells the detectors what to watch. The rhythm detector stops alerting on normal beats and even on synthetic GAN anomalies, which have normal timing, while the morphology detector focuses on ventricular and synthetic beats.

## 1:52 Emergent trust (25 s)
The coordinator learns graded trust: it almost never escalates with no alert, rarely with a novelty-only alert, and escalates 86 percent of beats when all three sensors agree.

## 2:17 Strategy evolution (30 s)
Here are all strategies together: detectors and coordinator co-adapt around episode twenty-five, and the learner keeps switching between maintenance actions.

## 2:47 Live ward in a new hospital (45 s)
This is INCART, a Russian hospital never seen in training. Coloured ticks are alerts, black squares are escalations, red dots are truly abnormal beats. The coordinator escalates when the evidence agrees and the nurse's fatigue stays under control.

## 3:32 Results against baselines (30 s)
A learned coordinator on top of rule-based detectors is our best system, both for new patients and in the new hospital. The fully learned system varies a lot between seeds and does not beat a centralized random forest, which we analyse in the report.

## 4:02 Robustness (30 s)
Rules and single models collapse when a sensor spams or lies. Agents trained with a rogue sensor keep their reward, but they become dependent on the CNN sensor, a typical robustness trade-off.

## 4:32 Mutual adaptation (24 s)
When we let the agents keep learning while the novelty sensor spams, precision fluctuates but rises on average as they renegotiate whom to trust.

## 4:56 Game theory (25 s)
In the alert game between the two main detectors, with shared credit for detections, the Nash equilibrium coincides with the team optimum, so the price of anarchy is zero. This explains why we did not observe free-riding.

## 5:21 Lessons (30 s)
Coordination and specialization emerge from a shared reward; independent learners are unstable; adversarial training was the best regularizer; and the next step is centralized training with decentralized execution. Thank you.
