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


# ---------------------------------------------------------------------------
# SAT-based synthesis (z3): cheapest MCX circuit for x -> f*x mod N on 0..N-1.
# ---------------------------------------------------------------------------

def mcx_library(n: int) -> list[tuple[tuple[int, ...], int]]:
    """All positive-control MCX gates on n data wires."""
    from itertools import combinations
    gates = []
    for target in range(n):
        wires = [i for i in range(n) if i != target]
        for k in range(n):
            for ctrls in combinations(wires, k):
                gates.append((tuple(ctrls), target))
    return gates


def sat_synthesize(mapping: dict[int, int], n: int, start: list, max_gates: int | None = None,
                   timeout: int = 60000):
    """Cheapest MCX circuit (by MCX_CZ cost with a counting-qubit control) that
    maps every key of `mapping` to its value; other inputs are don't-cares.

    Starts from the circuit `start` and repeatedly asks the solver for one
    strictly cheaper, so a timeout still returns the best found. At most K
    gates (default: len(start) + 2). Returns (gates, proven_optimal).
    """
    from z3 import And, Or, Xor, Bool, BoolVal, If, PbEq, Sum, Solver, sat, unsat

    best = list(start)
    assert all(apply(best, x) == y for x, y in mapping.items())
    K = max_gates or len(best) + 2
    library = mcx_library(n)
    gate_costs = [MCX_CZ[len(c) + 1] for c, _ in library]

    s = Solver()
    s.set(timeout=timeout)
    sel = [[Bool(f"g_{t}_{j}") for j in range(len(library))] for t in range(K)]
    idle = [Bool(f"idle_{t}") for t in range(K)]
    for t in range(K):                           # exactly one operation per slot
        s.add(PbEq([(v, 1) for v in sel[t] + [idle[t]]], 1))
    for t in range(K - 1):                       # symmetry breaking: idles at the end
        s.add(Or(idle[t + 1] == False, idle[t]))  # noqa: E712
    by_target = [[] for _ in range(n)]
    for j, (ctrls, tgt) in enumerate(library):
        by_target[tgt].append((j, ctrls))
    for x, y in mapping.items():
        cur = [BoolVal(bool((x >> b) & 1)) for b in range(n)]
        for t in range(K):
            nxt = [Bool(f"s_{x}_{t + 1}_{b}") for b in range(n)]
            for tgt in range(n):
                flip = Or([And(sel[t][j], *[cur[c] for c in ctrls])
                           for j, ctrls in by_target[tgt]])
                s.add(nxt[tgt] == Xor(cur[tgt], flip))
            cur = nxt
        for b in range(n):
            s.add(cur[b] == BoolVal(bool((y >> b) & 1)))
    total = Sum([If(sel[t][j], gate_costs[j], 0)
                 for t in range(K) for j in range(len(library))])

    while True:
        s.push()
        s.add(total <= cost(best) - 1)
        res = s.check()
        if res == sat:
            m = s.model()
            cand = [g for t in range(K) for j, g in enumerate(library)
                    if m.eval(sel[t][j], model_completion=True)]
            s.pop()
            assert all(apply(cand, x) == y for x, y in mapping.items())
            best = cand
        else:
            s.pop()
            return best, res == unsat


def sat_optimize_modmul(f: int, N: int, n: int, timeout: int = 60000, tries: int = 1500):
    """best_modmul's X-mask / wire order / don't-care search, then SAT
    optimisation of the gates inside that frame. Returns (cost, mask, order,
    gates, proven_optimal), usable wherever best_modmul's result is."""
    c0, mask, order, gates0 = best_modmul(f, N, n, tries=tries)
    mapping = {relabel(y ^ mask, order): relabel(((f * y) % N) ^ mask, order) for y in range(N)}
    gates, opt = sat_synthesize(mapping, n, gates0, timeout=timeout)
    for y in range(N):                           # independent check in original frame
        z = apply(gates, relabel(y ^ mask, order))
        back = sum(((z >> i) & 1) << o for i, o in enumerate(order))
        assert back ^ mask == (f * y) % N
    return cost(gates), mask, order, gates, opt
