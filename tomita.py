"""Tomita grammars (Tomita, 1982) as explicit DFAs, plus exact samplers.

The seven Tomita languages over the alphabet {0, 1} are the standard
benchmark for studying how recurrent networks represent regular languages
(Watrous & Kuhn 1992; Weiss, Goldberg & Yahav 2018; Michalenko et al. 2019).

Definitions used here (the most common formulation in the literature):
  T1: 1*
  T2: (10)*
  T3: every maximal block of 1s of odd length is followed by an even
      number of 0s (equivalently: no odd block of 1s immediately followed
      by an odd maximal block of 0s)
  T4: no substring "000"
  T5: even number of 0s and even number of 1s
  T6: (#0 - #1) is a multiple of 3
  T7: 0*1*0*1*

Each grammar is given as an explicit DFA, which provides simultaneously:
  - membership testing,
  - the ground-truth automaton state after every prefix (used to analyse
    the geometry of RNN hidden states),
  - the set of legal continuations at every prefix (used to evaluate a
    generative model), and
  - an exact uniform sampler over accepted strings of a given length,
    via dynamic programming on the number of accepting completions.
"""

from dataclasses import dataclass, field
import random

SYM0, SYM1, EOS = 0, 1, 2  # output vocabulary of the language model


@dataclass(frozen=True)
class DFA:
    name: str
    n_states: int
    start: int
    accept: frozenset
    # delta[q] = (q_on_0, q_on_1)
    delta: tuple
    _coacc: frozenset = field(default=None, compare=False)

    # ----- basic automaton operations -------------------------------------
    def step(self, q, s):
        return self.delta[q][s]

    def state_trace(self, string):
        """States visited: len(string)+1 entries, starting at `start`."""
        qs = [self.start]
        for s in string:
            qs.append(self.step(qs[-1], s))
        return qs

    def accepts(self, string):
        return self.state_trace(string)[-1] in self.accept

    def coaccessible(self):
        """States from which some accepting state is reachable."""
        if self._coacc is not None:
            return self._coacc
        co = set(self.accept)
        changed = True
        while changed:
            changed = False
            for q in range(self.n_states):
                if q not in co and any(self.step(q, s) in co for s in (0, 1)):
                    co.add(q)
                    changed = True
        object.__setattr__(self, "_coacc", frozenset(co))
        return self._coacc

    def legal_next(self, q):
        """Legal next tokens (SYM0/SYM1/EOS) so that the string can still be
        completed to an accepted string (EOS legal iff q is accepting)."""
        co = self.coaccessible()
        legal = set()
        if self.step(q, 0) in co:
            legal.add(SYM0)
        if self.step(q, 1) in co:
            legal.add(SYM1)
        if q in self.accept:
            legal.add(EOS)
        return legal

    # ----- exact uniform sampling of accepted strings ---------------------
    def completion_counts(self, max_len):
        """N[t][q] = number of strings of length t leading from q to an
        accepting state (exact integers)."""
        N = [[0] * self.n_states for _ in range(max_len + 1)]
        for q in self.accept:
            N[0][q] = 1
        for t in range(1, max_len + 1):
            for q in range(self.n_states):
                N[t][q] = N[t - 1][self.step(q, 0)] + N[t - 1][self.step(q, 1)]
        return N

    def feasible_lengths(self, max_len, min_len=1):
        N = self.completion_counts(max_len)
        return [L for L in range(min_len, max_len + 1) if N[L][self.start] > 0]

    def sample_uniform(self, length, rng, counts=None):
        """One accepted string of the given length, uniformly at random."""
        N = counts if counts is not None else self.completion_counts(length)
        assert N[length][self.start] > 0, "no accepted string of this length"
        q, out = self.start, []
        for t in range(length, 0, -1):
            w0 = N[t - 1][self.step(q, 0)]
            w1 = N[t - 1][self.step(q, 1)]
            s = 0 if rng.random() * (w0 + w1) < w0 else 1
            out.append(s)
            q = self.step(q, s)
        return out

    def sample_dataset(self, n, max_len, rng, min_len=1):
        """n accepted strings, lengths uniform over feasible lengths,
        uniform among accepted strings within each length."""
        counts = self.completion_counts(max_len)
        lengths = [L for L in range(min_len, max_len + 1)
                   if counts[L][self.start] > 0]
        return [self.sample_uniform(rng.choice(lengths), rng, counts)
                for _ in range(n)]


def _dfa(name, n, accept, table):
    return DFA(name, n, 0, frozenset(accept), tuple(tuple(r) for r in table))


# --------------------------------------------------------------------------
# The seven grammars. State 0 is always the start state.  The last state is
# a rejecting sink ("garbage state") when the language needs one.
# --------------------------------------------------------------------------
TOMITA = {
    # T1: 1*.   0: alive/accepting, 1: sink.
    1: _dfa("Tomita 1: 1*", 2, {0}, [(1, 0), (1, 1)]),

    # T2: (10)*.  0: accepting (even position), 1: saw '1', 2: sink.
    2: _dfa("Tomita 2: (10)*", 3, {0}, [(2, 1), (0, 2), (2, 2)]),

    # T3: odd maximal 1-blocks are followed by an even number of 0s.
    # 0: neutral, 1: odd 1-run, 2: even 1-run,
    # 3: odd 0-run after odd 1-run (still repairable by one more 0),
    # 4: even 0-run after odd 1-run, 5: sink (violation).
    3: _dfa("Tomita 3: odd 1-blocks then even # of 0s", 6, {0, 1, 2, 4},
            [(0, 1), (3, 2), (0, 1), (4, 5), (3, 1), (5, 5)]),

    # T4: no "000".  State = number of trailing 0s (0,1,2), 3: sink.
    4: _dfa("Tomita 4: no 000", 4, {0, 1, 2},
            [(1, 0), (2, 0), (3, 0), (3, 3)]),

    # T5: even #0 and even #1.  State = 2*(#0 mod 2) + (#1 mod 2).
    5: _dfa("Tomita 5: even #0 and even #1", 4, {0},
            [(2, 1), (3, 0), (0, 3), (1, 2)]),

    # T6: (#0 - #1) mod 3 == 0.  State = residue.
    6: _dfa("Tomita 6: #0-#1 = 0 mod 3", 3, {0},
            [(1, 2), (2, 0), (0, 1)]),

    # T7: 0*1*0*1*.  Phases 0..3, 4: sink.
    7: _dfa("Tomita 7: 0*1*0*1*", 5, {0, 1, 2, 3},
            [(0, 1), (2, 1), (2, 3), (4, 3), (4, 4)]),
}


# --------------------------------------------------------------------------
# Self-tests: hand-checked membership examples + sampler consistency.
# --------------------------------------------------------------------------
def _selftest():
    S = lambda w: [int(c) for c in w]
    cases = {
        1: {"": 1, "111": 1, "1101": 0, "0": 0},
        2: {"": 1, "10": 1, "1010": 1, "1": 0, "01": 0, "1011": 0},
        3: {"": 1, "1": 1, "0": 1, "10": 0, "100": 1, "110": 1, "101": 0,
            "011": 1, "1101": 1, "1011": 0, "10011": 1, "1001": 1,
            "11010": 0},
        4: {"": 1, "00": 1, "000": 0, "01000110": 0, "010010": 1},
        5: {"": 1, "0011": 1, "0101": 1, "011": 0, "1": 0, "1100": 1},
        6: {"": 1, "01": 1, "000": 1, "111": 1, "0": 0, "0011": 1, "00": 0},
        7: {"": 1, "010": 1, "0101": 1, "01010": 0, "0011": 1, "110": 1,
            "1101": 1, "10101": 0},
    }
    for g, table in cases.items():
        dfa = TOMITA[g]
        for w, expected in table.items():
            got = dfa.accepts(S(w))
            assert got == bool(expected), (g, w, got)
    rng = random.Random(0)
    for g, dfa in TOMITA.items():
        for s in dfa.sample_dataset(300, 16, rng):
            assert dfa.accepts(s), (g, s)
            # every prefix must allow at least one legal continuation
            for q in dfa.state_trace(s):
                assert dfa.legal_next(q), (g, s, q)
    print("tomita.py: all self-tests passed.")


if __name__ == "__main__":
    _selftest()
