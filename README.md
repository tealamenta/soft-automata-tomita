# Soft automata on the Tomita grammars — a minimal from-scratch study

A small, self-contained experiment on the question: *when a neural network
is trained as a generative predictor on the strings of a regular language,
what does its continuous state space learn about the underlying automaton?*

An Elman RNN language model is trained **on positive examples only**
(next-symbol prediction, the "soft automaton" setting — not a
classifier), on the classical Tomita grammars. The trained model is then
evaluated in two complementary ways:

1. **as a language model of the automaton** — how much probability mass
   does it put on continuations that the DFA forbids, and what fraction of
   the strings it generates are accepted by the DFA;
2. **as a geometric object** — how the hidden states relate to the true
   DFA states: 2-D PCA visualisations, linear decodability of the DFA
   state from the hidden state (in the spirit of Michalenko et al., 2019),
   and agreement between k-means clusters and DFA states (NMI).

The RNN, the backpropagation-through-time and the Adam optimizer are
implemented **from scratch in NumPy** and validated against central
finite differences (`python3 rnn_lm.py` runs the gradient check; max
relative error ≈ 1e-7). scikit-learn is used for the analysis probes and
matplotlib for the figures. No deep-learning framework is required; the
whole study runs in ~2 minutes on a laptop CPU.

## Quickstart

```bash
pip install -r requirements.txt
python3 tomita.py        # self-tests of the 7 DFAs and of the sampler
python3 rnn_lm.py        # gradient check of the hand-derived BPTT
python3 experiment.py    # full study on Tomita 3-7 (~2 min, CPU)
```

Figures are written to `figures/`, the summary table to `results.md`.

## Method

* **Grammars.** The seven Tomita languages are encoded as explicit DFAs
  (`tomita.py`), which provide membership, the ground-truth state after
  every prefix, and the set of legal continuations at every prefix
  (a symbol is legal iff it leads to a co-accessible state; `EOS` is legal
  iff the current state is accepting).
* **Data.** Training strings are sampled **exactly uniformly** among the
  accepted strings of each feasible length (dynamic programming on the
  number of accepting completions from each state) — no rejection
  sampling, no length bias.
* **Model.** Single-layer Elman RNN (hidden size 32), inputs
  `BOS x_1 … x_L`, targets `x_1 … x_L EOS`, cross-entropy loss, Adam.
* **Metrics.**
  * *illegal mass*: mean probability assigned to DFA-illegal next tokens
    over all prefixes of held-out positive strings (0 is perfect);
  * *sample validity*: share of strings sampled from the model that
    terminate and are accepted by the DFA;
  * *linear decodability*: test accuracy of a logistic regression
    predicting the DFA state from the hidden state;
  * *NMI*: normalized mutual information between k-means clusters
    (k = number of live states) and the true DFA states.

## Results (seed 0, defaults of `experiment.py`)

| grammar | live states | illegal mass | sample validity | linear decodability | NMI |
|---|---|---|---|---|---|
| T3 | 5 | 0.0011 | 99.8% | 0.998 | 0.674 |
| T4 | 3 | 0.0005 | 99.6% | 1.000 | 0.707 |
| T5 | 4 | 0.0046 | 97.6% | 1.000 | 0.468 |
| T6 | 3 | 0.0013 | 98.8% | 0.986 | 0.025 |
| T7 | 4 | 0.0024 | 99.4% | 0.998 | 0.406 |

(T1 and T2 are supported but degenerate as generative tasks — one
accepted string per feasible length — so they are excluded by default.)

## Observations

* **The DFA state is (almost) linearly readable from the hidden state**
  in every grammar (decodability ≥ 0.986), even though the model was
  never told what the states are and never saw a negative example. This
  reproduces, in the *generative* setting, the structural relationship
  reported by Michalenko et al. (2019) for RNN *classifiers*.
* **Linear decodability and geometric clustering are different
  questions.** The k-means/state agreement varies widely, and is lowest
  for T6 (counting modulo 3, NMI ≈ 0.03) although its decodability is
  0.986: in the PCA projection the three residue states are arranged
  along a continuous curve rather than in isotropic clusters
  (`figures/tomita6.png`). An "abstraction to automaton states" therefore
  cannot always be obtained by naive clustering — the choice of the
  abstraction map matters, which is precisely the issue raised by the
  superstate merging of Michalenko et al. and by extraction procedures
  à la Weiss et al. (2018).
* **T5 (double parity) is the slowest language to learn** by gradient
  descent at this scale, consistent with the known difficulty of
  parity-like languages.

## Limitations and natural next steps

Single seed, one small architecture, lengths ≤ 16 — this is a
week-end-sized probe, not a paper. Natural continuations, in increasing
order of ambition: (i) compare cell types (RNN / GRU / LSTM) and
training-length generalisation, in the spirit of Weiss et al. (ACL 2018);
(ii) extract a DFA from the trained network with an L*-style procedure
using the RNN as oracle (Weiss et al., ICML 2018) and measure the
fidelity of the abstraction; (iii) perturb the training data (label
noise, poisoned strings) and measure how the state geometry and the
decodability degrade — robustness of the abstraction being the question
I find most interesting.

## References

* M. Tomita. *Dynamic construction of finite-state automata from examples
  using hill-climbing.* CogSci 1982.
* G. Weiss, Y. Goldberg, E. Yahav. *On the Practical Computational Power
  of Finite Precision RNNs for Language Recognition.* ACL 2018.
* G. Weiss, Y. Goldberg, E. Yahav. *Extracting Automata from Recurrent
  Neural Networks Using Queries and Counterexamples.* ICML 2018.
* J. Michalenko, A. Shah, A. Verma, R. Baraniuk, S. Chaudhuri, A. Patel.
  *Representing Formal Languages: A Comparison Between Finite Automata
  and Recurrent Neural Networks.* ICLR 2019.
