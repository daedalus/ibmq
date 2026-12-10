"""Shor order finding for N = 2^m - 1, base a = 2, on real IBM Quantum hardware.

Generalises hardware_shor15.py (the m = 4 case). Modulo 2^m - 1, multiplying
by 2^s is a cyclic rotation of the m bits by s places, so every controlled
modular multiplication is a handful of controlled swaps that act correctly on
every m-bit value in the register (the all-ones word is 0 mod N and stays
fixed). Nothing in the work register is an index into a precomputed orbit.

Caveat, stated plainly: 2 has order m mod 2^m - 1 by construction, which is
exactly why the circuit is cheap. This is the easiest family of numbers for
Shor's algorithm with base 2, not evidence that arbitrary numbers of this size
can be factored on today's hardware.

Factors come from the standard post-processing only: phase -> continued
fraction -> r with 2^r = 1 mod N -> gcd(2^(r/2) +- 1, N).

Usage:
    export IBM_QUANTUM_TOKEN=...              # never commit this
    python hardware_mersenne.py 8 --sim       # N = 255: ideal (+ noisy) simulation
    python hardware_mersenne.py 16            # N = 65535 on the least-busy backend
    python hardware_mersenne.py 16 --job ID   # fetch results of a submitted job
"""

import argparse
import math
import os
from fractions import Fraction

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit_aer import AerSimulator


def c_rotate(qc: QuantumCircuit, ctrl: int, w: list[int], s: int) -> None:
    """Controlled y -> 2^s * y mod (2^m - 1): rotate the bits of w left by s."""
    m = len(w)
    s %= m
    if s == 0:
        return
    cur = list(range(m))                 # cur[p] = which original bit sits at p
    for p in range(m):
        want = (p - s) % m               # bit i must end up at i + s
        if cur[p] != want:
            q = cur.index(want)
            qc.cswap(ctrl, w[p], w[q])
            cur[p], cur[q] = cur[q], cur[p]


def circuit(m: int, t: int, k: int = 1) -> QuantumCircuit:
    """QPE for multiplication by a = 2^k mod 2^m - 1 (k = 1: the real run; other k:
    control runs with the same construction but a different order)."""
    qc = QuantumCircuit(t + m, t)
    w = list(range(t, t + m))
    qc.h(range(t))
    qc.x(w[0])                           # work register = |1>
    for j in range(t):
        c_rotate(qc, j, w, k * 2**j)
    qc.compose(QFTGate(t).definition.inverse(), qubits=range(t), inplace=True)
    qc.measure(range(t), range(t))
    return qc


def order_from(x: int, t: int, N: int) -> int | None:
    """Smallest convergent denominator d of x / 2^t with 2^d = 1 mod N."""
    frac, cf = Fraction(x, 2**t), []
    while True:
        a = math.floor(frac)
        cf.append(a)
        if frac == a:
            break
        frac = 1 / (frac - a)
    for k in range(1, len(cf) + 1):
        conv = Fraction(cf[k - 1])
        for c in reversed(cf[: k - 1]):
            conv = c + 1 / conv
        d = conv.denominator
        if d > 1 and pow(2, d, N) == 1:
            return d
    return None


def factors_from(r: int, N: int):
    if r % 2:
        return None
    x = pow(2, r // 2, N)
    if x == N - 1:
        return None
    f = math.gcd(x - 1, N), math.gcd(x + 1, N)
    return f if all(1 < g < N for g in f) else None


def ideal_distribution(m: int, t: int) -> dict[int, float]:
    """Exact QPE output distribution: eigenphases k/m, k = 0..m-1, equally likely."""
    import numpy as np
    x = np.arange(2**t)[:, None] / 2**t
    d = np.arange(m)[None, :] / m - x
    s = np.sin(np.pi * d)
    small = np.abs(s) < 1e-12
    p = np.where(small, 1.0, (np.sin(np.pi * 2**t * d) / np.where(small, 1, 2**t * s)) ** 2)
    return dict(enumerate(p.mean(axis=1)))


def denominators(x: int, t: int) -> set[int]:
    """All continued-fraction convergent denominators (> 1) of x / 2^t."""
    frac, cf = Fraction(x, 2**t), []
    while True:
        a = math.floor(frac)
        cf.append(a)
        if frac == a:
            break
        frac = 1 / (frac - a)
    out = set()
    for k in range(1, len(cf) + 1):
        conv = Fraction(cf[k - 1])
        for c in reversed(cf[: k - 1]):
            conv = c + 1 / conv
        if conv.denominator > 1:
            out.add(conv.denominator)
    return out


def analyse_lcm(counts: dict[str, int], m: int, t: int, N: int) -> None:
    """Post-processing when m is not a power of two: one shot rarely reveals the
    whole order, so combine shots. Denominators are tallied over all shots; the
    order is the smallest lcm of two frequent denominators L with 2^L = 1 mod N.
    Nothing here uses m: it only labels the printout and the ideal comparison."""
    shots = sum(counts.values())
    emp = {int(b, 2): c / shots for b, c in counts.items()}
    dens = {x: denominators(x, t) for x in range(2**t)}
    tally = {}
    for x, v in emp.items():
        for d in dens[x]:
            tally[d] = tally.get(d, 0) + v
    base = {}                                    # share each denominator gets from pure noise
    for x in range(2**t):
        for d in dens[x]:
            base[d] = base.get(d, 0) + 1 / 2**t
    excess = {d: (tally[d] - base[d]) / math.sqrt(base[d] * (1 - base[d]) / shots + 1e-12)
              for d in tally}                    # standard deviations above noise
    top = sorted(tally, key=excess.get, reverse=True)[:20]
    cands = sorted((math.lcm(a, b), a, b) for a in top for b in top
                   if pow(2, math.lcm(a, b), N) == 1)
    if not cands:
        print("  No combination of measured denominators gives a valid order.")
        return
    r, d1, d2 = cands[0]
    q = r
    while q % 2 == 0:
        q //= 2
    # Signal test on the hard part, the odd factor q of r: share of shots with a
    # denominator that is a multiple of q and divides r, against uniform noise.
    hit = {x for x in range(2**t) if any(d % q == 0 and r % d == 0 for d in dens[x])}
    ideal = ideal_distribution(m, t)
    p = sum(v for x, v in emp.items() if x in hit)
    p0 = len(hit) / 2**t
    pi = sum(ideal[x] for x in hit)
    if 0 < p0 < 1:
        z = (p - p0) / math.sqrt(p0 * (1 - p0) / shots)
    else:                                        # no single denominator holds q: test the
        z = min(excess[d1], excess[d2])          # two that formed r, each against noise
    print(f"  Order candidate from denominators {d1} ({excess[d1]:+.1f} sd) and "
          f"{d2} ({excess[d2]:+.1f} sd)")
    top5 = ", ".join(f"{d} ({excess[d]:+.0f} sd)" for d in top[:5])
    print(f"  Denominators most above noise: {top5}")
    print(f"  Smallest lcm of two of them with 2^L = 1 mod N: L = {r}")
    print(f"  Shots revealing the odd part {q} of r: {p:.1%} (ideal {pi:.1%}, "
          f"uniform noise {p0:.1%}); {z:.1f} standard deviations above noise")
    if z < 5:
        print("  Signal is not clearly above noise: no factoring claimed.")
        return
    f = factors_from(r, N)
    print(f"  Order r = {r}; gcd(2^{r // 2} - 1, N) x gcd(2^{r // 2} + 1, N) "
          f"= {f[0]} x {f[1]} = {N}" if f else f"  Order r = {r}; no factors")


def analyse(counts: dict[str, int], m: int, t: int, N: int) -> None:
    if m & (m - 1):                              # m not a power of two
        return analyse_lcm(counts, m, t, N)
    shots = sum(counts.values())
    ideal = ideal_distribution(m, t)
    uniform = {x: 1 / 2**t for x in range(2**t)}
    emp = {int(b, 2): c / shots for b, c in counts.items()}

    def tvd(p, q):
        return 0.5 * sum(abs(p.get(x, 0) - q.get(x, 0)) for x in range(2**t))

    def r_share(p):
        return sum(v for x, v in p.items() if order_from(x, t, N) == m)

    print(f"  {'outcome':>8} {'share':>6} {'ideal':>6}  -> order")
    for x, v in sorted(emp.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {x:0{t}b} {v:6.1%} {ideal.get(x, 0):6.1%}  -> {order_from(x, t, N) or '-'}")
    if len(emp) > 12:
        print(f"  ... {len(emp) - 12} more outcomes")
    p, p0 = r_share(emp), r_share(uniform)
    z = (p - p0) / math.sqrt(p0 * (1 - p0) / shots)
    print(f"  Shots revealing r = {m}: {p:.1%} "
          f"(ideal {r_share(ideal):.1%}, uniform noise {p0:.1%}); "
          f"{z:.1f} standard deviations above noise")
    # Under pure noise some outcomes still give r = m, and 2^m = 1 mod N passes the
    # classical check, so the factors below only count if z is large.
    print(f"  Distance to ideal (TVD): {tvd(emp, ideal):.3f}   "
          f"distance of pure noise to ideal: {tvd(uniform, ideal):.3f}")
    if z < 5:
        print("  Signal is not clearly above noise: no factoring claimed.")
        return
    f = factors_from(m, N)
    print(f"  Order r = {m}; gcd(2^{m // 2} - 1, N) x gcd(2^{m // 2} + 1, N) "
          f"= {f[0]} x {f[1]} = {N}" if f else f"  Order r = {m}; no factors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("m", type=int, help="N = 2^m - 1")
    ap.add_argument("--t", type=int, help="counting qubits (default: bits of m, +1)")
    ap.add_argument("--sim", action="store_true", help="simulation only")
    ap.add_argument("--job", help="fetch results of an existing job id")
    ap.add_argument("--backend", help="backend name (default: least busy)")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--opt", type=int, default=3, help="transpiler optimization level")
    args = ap.parse_args()

    m, N = args.m, 2**args.m - 1
    t = args.t or math.ceil(math.log2(m)) + 1
    qc = circuit(m, t)
    print(f"N = 2^{m} - 1 = {N}, base 2, {t} counting + {m} work qubits")
    if m + t <= 20:
        print("Ideal simulation:")
        analyse(AerSimulator().run(qc, shots=args.shots).result().get_counts(), m, t, N)
    if args.sim and not os.environ.get("IBM_QUANTUM_TOKEN"):
        return

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService(channel="ibm_quantum_platform",
                                   token=os.environ["IBM_QUANTUM_TOKEN"])
    if args.job:
        job = service.job(args.job)
        print(f"\nJob {job.job_id()} on {job.backend().name}: {job.status()}")
    else:
        backend = (service.backend(args.backend) if args.backend
                   else service.least_busy(operational=True, simulator=False))
        isa = transpile(qc, backend, optimization_level=args.opt, seed_transpiler=1)
        print(f"\nCompiled for {backend.name}: depth {isa.depth()}, "
              f"{isa.num_nonlocal_gates()} two-qubit gates")
        if args.sim:
            if m + t <= 26:
                print(f"Noisy simulation with {backend.name}'s noise model:")
                noisy = AerSimulator.from_backend(backend)
                analyse(noisy.run(isa, shots=args.shots).result().get_counts(), m, t, N)
            return
        job = SamplerV2(mode=backend).run([isa], shots=args.shots)
        print(f"Submitted job {job.job_id()} ({backend.status().pending_jobs} jobs queued)",
              flush=True)
    result = job.result()
    print(f"\nHardware results ({job.backend().name}):")
    analyse(result[0].data.c.get_counts(), m, t, N)


if __name__ == "__main__":
    main()
