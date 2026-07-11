"""A minimal Elman RNN language model in pure NumPy.

The model is trained as a *generative* next-symbol predictor on positive
examples only (the setting of "soft automata"): given the prefix
BOS x_1 ... x_t it outputs a distribution over {0, 1, EOS}.

Everything is implemented from scratch (forward pass, backpropagation
through time, Adam) and validated against central finite differences
(`grad_check`).  The point is transparency: every gradient in this file
can be derived on paper.

  h_t = tanh(Wx[x_t] + Wh h_{t-1} + bh)          (h_0 = 0)
  z_t = Wo h_t + bo,   p_t = softmax(z_t)
  loss = mean over tokens of -log p_t[y_t]

Input vocabulary : 0, 1, BOS(=2).   Output vocabulary : 0, 1, EOS(=2).
"""

import numpy as np

IN_BOS = 2   # input-side beginning-of-string token
N_IN, N_OUT = 3, 3


class ElmanLM:
    def __init__(self, hidden=32, seed=0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        h = hidden
        self.h = h
        self.params = {
            "Wx": rng.normal(0, 0.4, (N_IN, h)).astype(dtype),
            "Wh": rng.normal(0, 1.0 / np.sqrt(h), (h, h)).astype(dtype),
            "bh": np.zeros(h, dtype=dtype),
            "Wo": rng.normal(0, 0.4, (N_OUT, h)).astype(dtype),
            "bo": np.zeros(N_OUT, dtype=dtype),
        }
        # Adam state
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    # ----- forward -----------------------------------------------------
    def forward(self, X):
        """X: int array [B, T] over {0,1,BOS}. Returns hidden states
        H [B, T, h] (state after reading each input) and logits [B, T, 3]."""
        p = self.params
        B, T = X.shape
        H = np.zeros((B, T, self.h), dtype=p["Wx"].dtype)
        hprev = np.zeros((B, self.h), dtype=p["Wx"].dtype)
        for t in range(T):
            a = p["Wx"][X[:, t]] + hprev @ p["Wh"].T + p["bh"]
            hprev = np.tanh(a)
            H[:, t] = hprev
        Z = H @ p["Wo"].T + p["bo"]
        return H, Z

    @staticmethod
    def softmax(Z):
        Z = Z - Z.max(axis=-1, keepdims=True)
        e = np.exp(Z)
        return e / e.sum(axis=-1, keepdims=True)

    def loss_and_grads(self, X, Y):
        """Cross-entropy per token + gradients via BPTT.
        X, Y: int arrays [B, T]  (inputs / next-symbol targets)."""
        p = self.params
        B, T = X.shape
        H, Z = self.forward(X)
        P = self.softmax(Z)
        idx = (np.arange(B)[:, None], np.arange(T)[None, :], Y)
        loss = -np.log(P[idx] + 1e-12).mean()

        # dL/dZ = (P - onehot(Y)) / (B*T)
        dZ = P.copy()
        dZ[idx] -= 1.0
        dZ /= B * T

        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = np.einsum("btk,bth->kh", dZ, H)
        g["bo"] = dZ.sum(axis=(0, 1))

        dH_out = dZ @ p["Wo"]              # gradient flowing into each h_t
        dh_next = np.zeros((B, self.h), dtype=p["Wx"].dtype)
        for t in range(T - 1, -1, -1):
            dh = dH_out[:, t] + dh_next
            da = dh * (1.0 - H[:, t] ** 2)          # tanh'
            hprev = H[:, t - 1] if t > 0 else np.zeros((B, self.h))
            g["Wh"] += da.T @ hprev
            g["bh"] += da.sum(axis=0)
            np.add.at(g["Wx"], X[:, t], da)
            dh_next = da @ p["Wh"]
        return loss, g

    # ----- Adam ---------------------------------------------------------
    def adam_step(self, grads, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for k in self.params:
            self._m[k] = b1 * self._m[k] + (1 - b1) * grads[k]
            self._v[k] = b2 * self._v[k] + (1 - b2) * grads[k] ** 2
            mhat = self._m[k] / (1 - b1 ** self._t)
            vhat = self._v[k] / (1 - b2 ** self._t)
            self.params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    # ----- inference ----------------------------------------------------
    def next_probs(self, prefix):
        """Distribution over {0,1,EOS} after reading BOS + prefix."""
        X = np.array([[IN_BOS] + list(prefix)])
        _, Z = self.forward(X)
        return self.softmax(Z)[0, -1]

    def hidden_after_prefixes(self, string):
        """h after BOS, after BOS x1, ..., after BOS x1..xL  ->  [L+1, h]."""
        X = np.array([[IN_BOS] + list(string)])
        H, _ = self.forward(X)
        return H[0]

    def sample(self, rng, max_len=40):
        """Sample a string; returns (list_of_symbols, terminated_bool)."""
        prefix = []
        for _ in range(max_len):
            probs = self.next_probs(prefix)
            tok = rng.choice(N_OUT, p=probs)
            if tok == 2:                      # EOS
                return prefix, True
            prefix.append(int(tok))
        return prefix, False


# --------------------------------------------------------------------------
# Gradient check: analytic BPTT vs central finite differences.
# --------------------------------------------------------------------------
def grad_check(seed=0, eps=1e-6, tol=1e-6):
    rng = np.random.default_rng(seed)
    model = ElmanLM(hidden=7, seed=seed)
    X = rng.integers(0, N_IN, size=(4, 6))
    X[:, 0] = IN_BOS
    Y = rng.integers(0, N_OUT, size=(4, 6))
    _, grads = model.loss_and_grads(X, Y)

    worst = 0.0
    for k, W in model.params.items():
        flat = W.ravel()
        for i in rng.choice(flat.size, size=min(25, flat.size), replace=False):
            orig = flat[i]
            flat[i] = orig + eps
            lp, _ = model.loss_and_grads(X, Y)
            flat[i] = orig - eps
            lm, _ = model.loss_and_grads(X, Y)
            flat[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[k].ravel()[i]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
    assert worst < tol, f"gradient check FAILED: max rel err = {worst:.2e}"
    print(f"grad_check passed: max relative error = {worst:.2e}")
    return worst


if __name__ == "__main__":
    grad_check()
