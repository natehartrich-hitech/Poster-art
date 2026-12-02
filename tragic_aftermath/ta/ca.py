"""The one structural process: an elementary cellular automaton on a ring, perturbed once."""
from __future__ import annotations

import numpy as np

from . import config as C


def step(state: int, rule: int = C.RULE, n: int = C.N_CELLS) -> int:
    """Wolfram convention: new[c] = rule bit (4*s[c-1] + 2*s[c] + s[c+1]); ring boundary."""
    out = 0
    for c in range(n):
        l = (state >> ((c - 1) % n)) & 1
        m = (state >> c) & 1
        r = (state >> ((c + 1) % n)) & 1
        out |= ((rule >> ((l << 2) | (m << 1) | r)) & 1) << c
    return out


def cycle_of(state: int) -> list[int]:
    """The orbit of a state that lies on a cycle (raises if it does not within 4096 steps)."""
    orbit = [state]
    s = step(state)
    while s != state:
        orbit.append(s)
        s = step(s)
        if len(orbit) > 4096:
            raise ValueError("state is not on a short cycle")
    return orbit


def evolve(init: int = C.INIT_STATE, n_gens: int = C.N_GENS,
           event_gen: int = C.EVENT_GEN, event_mask: int = C.EVENT_MASK) -> list[int]:
    states, s = [], init
    for t in range(n_gens):
        if t == event_gen:
            s ^= event_mask          # the single perturbation (boolean XOR mask)
        states.append(s)
        s = step(s)
    return states


def history(init: int = C.INIT_STATE, k: int = 18) -> list[int]:
    """The k states before generation 0. The start state is on cycle A, which has been running
    forever, so the past is the cycle read backwards."""
    orb = cycle_of(init)
    p = len(orb)
    return [orb[(-j) % p] for j in range(k, 0, -1)]


def grid(states: list[int]) -> np.ndarray:
    return np.array([[(s >> c) & 1 for c in range(C.N_CELLS)] for s in states], dtype=np.uint8)


def novelty(states: list[int], hist: list[int], window: int = C.NOVELTY_WINDOW) -> np.ndarray:
    seq = list(hist) + list(states)
    h = len(hist)
    return np.array([0 if seq[h + t] in seq[h + t - window:h + t] else 1
                     for t in range(len(states))], dtype=np.uint8)


def intensity(nov: np.ndarray, decay: float = C.INTENSITY_DECAY) -> np.ndarray:
    out = np.zeros(len(nov))
    prev = 0.0
    for t, n in enumerate(nov):
        prev = max(float(n), decay * prev)
        out[t] = prev
    return out


def lock_in(states: list[int], after: int = C.EVENT_GEN) -> tuple[int, int]:
    """First generation from which the trajectory is periodic to the end, and that period."""
    n = len(states)
    for t in range(after, n):
        for p in range(1, 25):
            if t + p >= n:
                break
            if all(states[u] == states[u + p] for u in range(t, n - p)):
                return t, p
    return n, 0


def sections(I: np.ndarray, lock: int) -> dict[str, tuple[int, int]]:
    """Section boundaries, all read off the automaton: event, lock-in, intensity < 0.1."""
    calm = next(t for t in range(lock, len(I)) if I[t] < 0.1)
    return {
        "S1": (0, C.EVENT_GEN),
        "S2": (C.EVENT_GEN, lock),
        "S3": (lock, calm),
        "S4": (calm, len(I)),
    }


def automaton() -> dict:
    states = evolve()
    hist = history()
    G = grid(states)
    Gh = grid(hist)
    nov = novelty(states, hist)
    I = intensity(nov)
    lock, period_b = lock_in(states)
    period_a = len(cycle_of(C.INIT_STATE))
    return {
        "states": states, "history": hist, "G": G, "G_hist": Gh, "novelty": nov,
        "I": I, "lock": lock, "period_a": period_a, "period_b": period_b,
        "sections": sections(I, lock),
    }
