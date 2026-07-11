"""Train a generative RNN on a Tomita grammar and analyse its state space.

Pipeline for one grammar:
  1. sample positive strings (exact-uniform per length) from the DFA;
  2. train the NumPy Elman LM by next-symbol prediction (BOS x -> x EOS);
  3. evaluate it *as a language*:
       - illegal mass: probability assigned to DFA-illegal next tokens,
         averaged over held-out prefixes (0 = perfect);
       - sample validity: % of strings sampled from the model that are
         accepted by the DFA (and terminate);
  4. analyse the *geometry* of hidden states against the ground truth:
       - 2D PCA scatter of hidden states coloured by the true DFA state;
       - linear decodability: accuracy of a logistic regression that
         predicts the DFA state from the hidden state (Michalenko et al.);
       - cluster/state agreement: NMI between k-means clusters and states.

Usage:
  python3 experiment.py --grammars 3 4 5 6 7
"""

import argparse
import random
import numpy as np

from tomita import TOMITA, EOS
from rnn_lm import ElmanLM, IN_BOS


# ----------------------------------------------------------------------
def make_batches(strings):
    """Group strings by length -> list of (X, Y) int arrays.
    Inputs  X = [BOS, x1..xL], targets Y = [x1..xL, EOS]."""
    buckets = {}
    for s in strings:
        buckets.setdefault(len(s), []).append(s)
    batches = []
    for L, group in buckets.items():
        X = np.full((len(group), L + 1), IN_BOS, dtype=np.int64)
        Y = np.full((len(group), L + 1), EOS, dtype=np.int64)
        for i, s in enumerate(group):
            X[i, 1:] = s
            Y[i, :L] = s
        batches.append((X, Y))
    return batches


def train(model, strings, epochs, lr, log_every=50):
    batches = make_batches(strings)
    order = list(range(len(batches)))
    rng = random.Random(0)
    for ep in range(1, epochs + 1):
        rng.shuffle(order)
        total, ntok = 0.0, 0
        for i in order:
            X, Y = batches[i]
            loss, grads = model.loss_and_grads(X, Y)
            model.adam_step(grads, lr=lr)
            total += loss * X.size
            ntok += X.size
        if ep % log_every == 0 or ep == 1:
            print(f"  epoch {ep:4d}   train CE/token = {total / ntok:.4f}")


# ----------------------------------------------------------------------
def illegal_mass(model, dfa, strings):
    """Mean probability mass on DFA-illegal next tokens over all prefixes
    of the given held-out strings (including the empty prefix)."""
    masses = []
    for s in strings:
        X = np.array([[IN_BOS] + list(s)])
        _, Z = model.forward(X)
        P = model.softmax(Z)[0]                    # [L+1, 3]
        for t, q in enumerate(dfa.state_trace(s)):
            legal = dfa.legal_next(q)
            masses.append(sum(P[t, k] for k in range(3) if k not in legal))
    return float(np.mean(masses))


def sample_validity(model, dfa, n=500, max_len=40, seed=1):
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(n):
        s, terminated = model.sample(rng, max_len=max_len)
        ok += int(terminated and dfa.accepts(s))
    return ok / n


def geometry(model, dfa, strings, fig_path, grammar_id, max_points=4000):
    """PCA scatter + linear decodability + cluster/state NMI."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Hs, qs = [], []
    for s in strings:
        H = model.hidden_after_prefixes(s)         # [L+1, h]
        Hs.append(H)
        qs.extend(dfa.state_trace(s))
    H = np.concatenate(Hs)
    q = np.array(qs)
    if len(H) > max_points:
        keep = np.random.default_rng(0).choice(len(H), max_points, False)
        H, q = H[keep], q[keep]

    states = sorted(set(q.tolist()))
    # linear decodability (skip degenerate single-state case, e.g. Tomita 1)
    if len(states) >= 2:
        Xtr, Xte, ytr, yte = train_test_split(
            H, q, test_size=0.3, random_state=0, stratify=q)
        clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        decod = float(clf.score(Xte, yte))
        km = KMeans(n_clusters=len(states), n_init=10, random_state=0).fit(H)
        nmi = float(normalized_mutual_info_score(q, km.labels_))
    else:
        decod, nmi = float("nan"), float("nan")

    P2 = PCA(n_components=2).fit_transform(H)
    plt.figure(figsize=(5.2, 4.4))
    for st in states:
        m = q == st
        plt.scatter(P2[m, 0], P2[m, 1], s=6, alpha=0.6, label=f"state {st}")
    plt.legend(markerscale=2, fontsize=8)
    plt.title(f"{TOMITA[grammar_id].name}\nhidden states (PCA), "
              f"colour = true DFA state")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=140)
    plt.close()
    return decod, nmi, len(states)


# ----------------------------------------------------------------------
def run_grammar(g, hidden, epochs, lr, n_train, n_eval, max_len, seed):
    import pathlib
    dfa = TOMITA[g]
    print(f"\n=== {dfa.name} ===")
    rng = random.Random(seed)
    train_set = dfa.sample_dataset(n_train, max_len, rng)
    eval_set = dfa.sample_dataset(n_eval, max_len, rng)

    model = ElmanLM(hidden=hidden, seed=seed)
    train(model, train_set, epochs=epochs, lr=lr)

    im = illegal_mass(model, dfa, eval_set)
    sv = sample_validity(model, dfa)
    pathlib.Path("figures").mkdir(exist_ok=True)
    fig = f"figures/tomita{g}.png"
    decod, nmi, n_states = geometry(model, dfa, eval_set, fig, g)

    print(f"  illegal next-symbol mass : {im:.4f}")
    print(f"  sampled-string validity  : {sv:.1%}")
    print(f"  live DFA states observed : {n_states}")
    print(f"  linear decodability      : {decod:.3f}" if decod == decod
          else "  linear decodability      : n/a (single state)")
    print(f"  kmeans/state NMI         : {nmi:.3f}" if nmi == nmi
          else "  kmeans/state NMI         : n/a")
    return dict(g=g, name=dfa.name, illegal=im, validity=sv,
                states=n_states, decod=decod, nmi=nmi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grammars", type=int, nargs="+",
                    default=[3, 4, 5, 6, 7])
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [run_grammar(g, args.hidden, args.epochs, args.lr, args.n_train,
                        args.n_eval, args.max_len, args.seed)
            for g in args.grammars]

    with open("results.md", "w") as f:
        f.write("| grammar | live states | illegal mass | sample validity "
                "| linear decodability | NMI |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            d = "n/a" if r["decod"] != r["decod"] else f"{r['decod']:.3f}"
            n = "n/a" if r["nmi"] != r["nmi"] else f"{r['nmi']:.3f}"
            f.write(f"| T{r['g']} | {r['states']} | {r['illegal']:.4f} "
                    f"| {r['validity']:.1%} | {d} | {n} |\n")
    print("\nresults.md written.")


if __name__ == "__main__":
    main()
