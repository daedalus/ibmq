"""Shor's algorithm simulated with Qiskit + Aer.

Order finding is done with quantum phase estimation (QPE). The controlled
modular multiplication |y> -> |a*y mod N> is built as an exact permutation
unitary, which is fine for the small N a classical simulator can handle.

Usage:
    python shor.py            # factor 15
    python shor.py 21         # factor 21
    python shor.py 15 --a 7   # pick the base explicitly
"""

import argparse
import math
import random
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit_aer import AerSimulator


def controlled_modmul_gate(a: int, N: int, n: int, power: int) -> UnitaryGate:
    """Controlled |y> -> |a^(2^power) * y mod N> on 1 + n qubits (identity for y >= N).

    Built directly as a permutation matrix so the simulator applies it natively,
    instead of letting .control() synthesize it into thousands of basic gates.
    Qubit 0 (least significant) is the control; qubits 1..n hold y.
    """
    factor = pow(a, 2**power, N)
    dim = 2 ** (n + 1)
    U = np.zeros((dim, dim))
    for y in range(2**n):
        U[2 * y, 2 * y] = 1                                   # control = 0
        U[2 * ((factor * y) % N if y < N else y) + 1, 2 * y + 1] = 1  # control = 1
    return UnitaryGate(U, label=f"c-{a}^{2**power} mod {N}", check_input=False)


def order_finding_circuit(a: int, N: int) -> QuantumCircuit:
    n = N.bit_length()          # work register size
    t = 2 * n                   # counting register size
    qc = QuantumCircuit(t + n, t)
    qc.h(range(t))
    qc.x(t)                     # work register starts in |1>
    for j in range(t):
        qc.append(controlled_modmul_gate(a, N, n, j), [j] + list(range(t, t + n)))
    qc.compose(QFTGate(t).definition.inverse(), qubits=range(t), inplace=True)
    qc.measure(range(t), range(t))
    return qc


def find_order(a: int, N: int, sim: AerSimulator, shots: int = 1024):
    qc = order_finding_circuit(a, N)
    t = qc.num_clbits
    counts = sim.run(qc, shots=shots).result().get_counts()
    print(f"  Measured phases (top 8 of {len(counts)}):")
    candidates = {}
    for i, (bits, c) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1])):
        phase = int(bits, 2) / 2**t
        r = Fraction(phase).limit_denominator(N).denominator
        if i < 8:
            print(f"    {bits}  count={c:4d}  phase={phase:.4f}  -> r guess {r}")
        candidates.setdefault(r, 0)
        candidates[r] += c
    # Return the smallest guess that is actually the order.
    for r in sorted(candidates):
        if r > 0 and pow(a, r, N) == 1:
            return r
    return None


def shor(N: int, a: int | None = None, max_tries: int = 10):
    if N % 2 == 0:
        return 2, N // 2
    sim = AerSimulator()
    tried = set()
    for _ in range(max_tries):
        if a is None or a in tried:
            choices = [x for x in range(2, N) if x not in tried]
            if not choices:
                break
            a = random.choice(choices)
        tried.add(a)
        print(f"\nTrying a = {a}")
        g = math.gcd(a, N)
        if g != 1:
            print(f"  Lucky: gcd({a}, {N}) = {g}")
            return g, N // g
        r = find_order(a, N, sim)
        print(f"  Order r = {r}")
        if r is None or r % 2 == 1:
            print("  Order is odd or not found, retrying.")
            continue
        x = pow(a, r // 2, N)
        if x == N - 1:
            print("  a^(r/2) = -1 mod N, retrying.")
            continue
        p, q = math.gcd(x - 1, N), math.gcd(x + 1, N)
        for f in (p, q):
            if 1 < f < N:
                return f, N // f
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int, nargs="?", default=15)
    ap.add_argument("--a", type=int, default=None)
    args = ap.parse_args()
    result = shor(args.N, args.a)
    print(f"\nFactors of {args.N}: {result}")
