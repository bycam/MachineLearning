"""
Learner agent: maintains the anomaly models of the ward.

Every shift (default 200 beats) it looks at summary statistics of the ward
(input drift of the morphology and novelty sensors with respect to the
training hospital, precision of the escalations confirmed by the nurse, alert
rate, nurse fatigue) and chooses one maintenance action:
  none         keep the models as they are
  recalibrate  re-estimate the sensors' normalization from the last shift
               (unsupervised, like AdaBN in Workshop 6)
  labels       ask the nurse to label the last shift (costly) and give the
               detectors extra supervised updates
  gan          inject synthetic abnormal beats of the Workshop 5 GAN into the
               detectors' experience (cheap synthetic training data)
Its reward is the team reward of the following shift minus the cost of the
action; it learns with deep Q-learning (gamma = 0.5) across shifts and episodes.
"""
import numpy as np

from nn import MLP, Replay

LEARNER_ACTIONS = ["none", "recalibrate", "labels", "gan"]
ACTION_COST = {"none": 0.0, "recalibrate": 0.0, "labels": 0.01, "gan": 0.002}
N_LEARNER_OBS = 6


class LearnerAgent:
    def __init__(self, allowed=("none", "recalibrate", "labels", "gan"), hidden=(32,), lr=1e-3, gamma=0.5, seed=0):
        self.q = MLP(N_LEARNER_OBS, len(LEARNER_ACTIONS), hidden, lr, seed)
        self.buf = Replay(N_LEARNER_OBS, 20000, seed)
        self.allowed = np.array([a in allowed for a in LEARNER_ACTIONS])
        self.gamma = gamma
        self.rng = np.random.default_rng(seed + 13)
        self.losses = []

    def act(self, state, eps=0.0):
        if eps > 0 and self.rng.random() < eps:
            return int(self.rng.choice(np.flatnonzero(self.allowed)))
        q = self.q.forward(state[None])[0]
        return int(np.argmax(np.where(self.allowed, q, -np.inf)))

    def remember(self, s, a, r, s2):
        self.buf.add(s[None], np.array([a]), np.array([r], np.float32), s2[None], np.zeros(1, np.float32))

    def learn(self, batch=32, steps=4):
        if self.buf.n < batch:
            return
        for _ in range(steps):
            o, a, r, o2, d = self.buf.sample(batch)
            q2 = np.where(self.allowed[None], self.q.forward(o2), -np.inf).max(1)
            self.losses.append(self.q.train_step(o, a, r + self.gamma * q2))
