"""
Coordinator agent: the ward's alarm manager.

At every step it sees, for each patient, the alerts and confidences of the
detectors and the patient's recent history (confirmed abnormal rate,
escalation rate), plus the nurse's current alarm fatigue. A nurse can review at
most B beats per step (budget), so the coordinator ranks patients by the
advantage Q(escalate) - Q(hold) of its Q-network and escalates the top ones
with positive advantage. Because false escalations raise the nurse's fatigue,
which makes every later false alarm more costly, its decisions have delayed
consequences: it is trained with deep Q-learning (gamma = 0.8), experience
replay and a target network (W3).
"""
import numpy as np

from nn import MLP, Replay

N_COORD_OBS = 10


class CoordinatorAgent:
    def __init__(self, hidden=(64, 64), lr=1e-3, gamma=0.8, target_every=500, seed=0):
        self.q = MLP(N_COORD_OBS, 2, hidden, lr, seed)
        self.target = MLP(N_COORD_OBS, 2, hidden, lr, seed)
        self.target.copy_from(self.q)
        self.buf = Replay(N_COORD_OBS, 80000, seed)
        self.gamma, self.target_every, self.updates = gamma, target_every, 0
        self.rng = np.random.default_rng(seed + 11)
        self.losses = []

    def act(self, obs, budget, eps=0.0):
        q = self.q.forward(obs)
        adv = q[:, 1] - q[:, 0]
        a = np.zeros(len(obs), np.int64)
        if eps > 0 and self.rng.random() < eps:
            k = self.rng.integers(0, budget + 1)
            a[self.rng.permutation(len(obs))[:k]] = 1
        else:
            order = np.argsort(-adv)[:budget]
            a[order[adv[order] > 0]] = 1
        return a, adv

    def remember(self, obs, a, r, obs2):
        self.buf.add(obs, a, r, obs2, np.zeros(len(a), np.float32))

    def learn(self, batch=128, warmup=1000):
        if self.buf.n < warmup:
            return
        o, a, r, o2, d = self.buf.sample(batch)
        y = r + self.gamma * (1 - d) * self.target.forward(o2).max(1)
        self.losses.append(self.q.train_step(o, a, y))
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.copy_from(self.q)
