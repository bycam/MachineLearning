"""
Minimal deep-learning toolkit in numpy for the agents' Q-networks.

A multilayer perceptron (ReLU hidden layers, linear output = one Q-value per
action) trained with the Huber loss on the Q-value of the action taken and the
Adam optimizer, plus a target-network copy (Mnih et al., 2015). Written in
numpy so that the whole multi-agent system runs on any CPU without PyTorch and
is exactly reproducible from a seed. hidden=() gives a linear Q-function
(ablation "no deep learning in the agents").
"""
import numpy as np


class MLP:
    def __init__(self, n_in, n_out, hidden=(64, 64), lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= 0.1                                    # small initial Q-values
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]

    def forward(self, x, keep=False):
        acts = [np.asarray(x, np.float32)]
        h = acts[0]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        return (h, acts) if keep else h

    def train_step(self, x, actions, targets, huber=1.0):
        q, acts = self.forward(x, keep=True)
        n = len(x)
        err = q[np.arange(n), actions] - targets
        g_err = np.clip(err, -huber, huber) / n                # derivative of the Huber loss
        grad = np.zeros_like(q)
        grad[np.arange(n), actions] = g_err
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ grad
            gb[i] = grad.sum(0)
            if i > 0:
                grad = (grad @ self.W[i].T) * (acts[i] > 0)
        self._adam(gW + gb)
        a = np.abs(err)
        return float(np.mean(np.where(a < huber, 0.5 * err ** 2, huber * (a - 0.5 * huber))))

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for k, (p, g) in enumerate(zip(params, grads)):
            g = np.clip(g, -5, 5)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh, vh = self.m[k] / (1 - b1 ** self.t), self.v[k] / (1 - b2 ** self.t)
            p -= (self.lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def state(self, prefix):
        return {f"{prefix}W{i}": w for i, w in enumerate(self.W)} | {f"{prefix}b{i}": b for i, b in enumerate(self.b)}

    def load(self, d, prefix):
        self.W = [d[f"{prefix}W{i}"] for i in range(len(self.W))]
        self.b = [d[f"{prefix}b{i}"] for i in range(len(self.b))]

    @property
    def n_params(self):
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))


class Replay:
    """Fixed-size ring buffer of transitions (obs, action, reward, next_obs, done)."""

    def __init__(self, n_obs, capacity=60000, seed=0):
        self.o = np.zeros((capacity, n_obs), np.float32)
        self.o2 = np.zeros((capacity, n_obs), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.cap, self.n, self.i = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2=None, d=None):
        k = len(a)
        idx = (self.i + np.arange(k)) % self.cap
        self.o[idx], self.a[idx], self.r[idx] = o, a, r
        if o2 is not None:
            self.o2[idx] = o2
        self.d[idx] = 1.0 if d is None else d
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, batch):
        idx = self.rng.integers(0, self.n, batch)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]
