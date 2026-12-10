"""Cheaper reversible circuits for y -> f*y mod N.

Transformation-based (Miller-Maslov-Dueck) synthesis into multi-controlled X
gates, plus a search over choices that do not change what the circuit does on
valid inputs 0..N-1:
  * don't-cares: register values N..2^n-1 never occur, so they may map to any
    of the leftover values (any completion that keeps the map a permutation);
  * an X-mask m: synthesise x -> f(x ^ m) ^ m and wrap it in X gates on the
    bits of m (single-qubit gates, cancelling when the control is off);
  * a relabelling of which wire holds which bit (free).
Every candidate is checked to act correctly on all valid inputs.
"""

import itertools
import random

# CZ cost of an X with k controls (including the counting qubit), with clean
# ancillas available, as measured with Qiskit's synthesis.
MCX_CZ = {0: 0, 1: 1, 2: 6, 3: 12, 4: 18, 5: 24, 6: 30, 7: 36, 8: 42, 9: 48}


def mmd(perm: list[int], nbits: int) -> list[tuple[tuple[int, ...], int]]:
    """Gates (controls, target) that, applied in order, map x -> perm[x]."""
    f = list(perm)
    gates = []
    for i in range(len(f)):
        if f[i] == i:
            continue
        y, new = f[i], []
        for b in range(nbits):
            if (i >> b) & 1 and not (y >> b) & 1:
                new.append((tuple(c for c in range(nbits) if (y >> c) & 1), b))
                y |= 1 << b
        for b in range(nbits):
            if (y >> b) & 1 and not (i >> b) & 1:
                new.append((tuple(c for c in range(nbits) if (i >> c) & 1), b))
                y &= ~(1 << b)
        f = [apply(new, v) for v in f]
        gates += new
    return list(reversed(gates))


def apply(gates, v: int) -> int:
    for ctrls, t in gates:
        if all((v >> c) & 1 for c in ctrls):
            v ^= 1 << t
    return v


def cost(gates) -> int:
    return sum(MCX_CZ[len(c) + 1] for c, _ in gates)   # +1: the counting control


def relabel(x: int, order: tuple[int, ...]) -> int:
    """Move bit order[i] of x to position i."""
    return sum(((x >> order[i]) & 1) << i for i in range(len(order)))


def best_modmul(f: int, N: int, n: int, tries: int = 400, seed: int = 0):
    """Search for the cheapest circuit. Returns (cost, mask, order, gates).

    The circuit is: X on bits of mask, gates on wires (with wire i holding
    original bit order[i]), X on bits of mask. It maps y -> f*y mod N for y < N.
    """
    rng = random.Random(seed)
    valid = list(range(N))
    spare = list(range(N, 2**n))
    best = None
    orders = list(itertools.permutations(range(n)))
    for k in range(tries):
        comp = spare[:] if k == 0 else rng.sample(spare, len(spare))
        perm = [(f * y) % N for y in valid] + comp
        mask = 0 if k == 0 else rng.randrange(2**n)
        order = orders[0] if k == 0 else rng.choice(orders)
        inv = [0] * n
        for i, o in enumerate(order):
            inv[o] = i
        # g acts on relabelled wires: g(relabel(x ^ mask)) = relabel(perm[x] ^ mask)
        g = [0] * 2**n
        for x in range(2**n):
            src = x ^ mask
            g[relabel(x, order)] = relabel(perm[src] ^ mask, order)
        gates = mmd(g, n)
        c = cost(gates)
        if best is None or c < best[0]:
            best = (c, mask, order, gates)
    c, mask, order, gates = best
    for y in valid:                              # check on every valid input
        z = relabel(y ^ mask, order)
        z = apply(gates, z)
        back = 0
        for i, o in enumerate(order):
            back |= ((z >> i) & 1) << o
        assert back ^ mask == (f * y) % N, (f, N, y)
    return best
