"""Shor's algorithm for a random semiprime on real IBM Quantum hardware.

No shortcuts that depend on the answer:
  * N is a random semiprime of the requested bit size (two distinct odd primes),
    and the base a is random; neither is screened for a convenient order.
  * Each controlled U^(2^j) is the full permutation y -> a^(2^j) y mod N on
    every n-bit register value (values >= N are left alone), built only from
    a^(2^j) mod N, which any Shor implementation computes classically. It is
    synthesised into multi-controlled X gates with the transformation-based
    (Miller-Maslov-Dueck) algorithm, then compiled for the device.
  * t = 2n counting qubits, the textbook choice, fixed before r is known.
  * Factors are only claimed if the share of shots revealing the order is at
    least 5 standard deviations above what uniform noise gives.

Usage:
    export IBM_QUANTUM_TOKEN=...              # never commit this
    python hardware_random.py 6 --sim         # random 6-bit N: ideal + noisy sim
    python hardware_random.py 6               # ...then on the least-busy backend
    python hardware_random.py --N 39 --a 5    # a specific N and base
    python hardware_random.py --N 39 --a 5 --job ID
"""

import argparse
import math
import os
import random
from fractions import Fraction

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import MCXGate, QFTGate
from qiskit_aer import AerSimulator

from modmul_synth import best_modmul


def is_prime(p: int) -> bool:
    return p > 1 and all(p % d for d in range(2, math.isqrt(p) + 1))


def random_semiprime(bits: int, rng: random.Random) -> int:
    pool = [N for N in range(2 ** (bits - 1) + 1, 2**bits, 2)
            if any(N % p == 0 and is_prime(p) and is_prime(N // p) and p != N // p
                   for p in range(3, math.isqrt(N) + 1, 2))]
    return rng.choice(pool)


def mmd_synthesis(perm: list[int], nbits: int) -> list[tuple[list[int], int]]:
    """Transformation-based (Miller-Maslov-Dueck) synthesis of a permutation.

    Returns gates (controls, target), each an X on target controlled on all of
    controls being 1, such that applying them in order maps x -> perm[x].
    """
    f = list(perm)
    gates = []                                   # appended at the output side
    for i in range(len(f)):
        if f[i] == i:
            continue
        y, new = f[i], []
        for b in range(nbits):                   # set bits that i has and y lacks
            if (i >> b) & 1 and not (y >> b) & 1:
                new.append(([c for c in range(nbits) if (y >> c) & 1], b))
                y |= 1 << b
        for b in range(nbits):                   # clear bits that y has and i lacks
            if (y >> b) & 1 and not (i >> b) & 1:
                new.append(([c for c in range(nbits) if (i >> c) & 1], b))
                y &= ~(1 << b)
        f = [_apply(new, v) for v in f]          # rows < i are left unchanged
        gates += new
    return list(reversed(gates))


def _apply(gates: list[tuple[list[int], int]], v: int) -> int:
    for ctrls, t in gates:
        if all((v >> c) & 1 for c in ctrls):
            v ^= 1 << t
    return v


def c_modmul(qc: QuantumCircuit, ctrl: int, w: list[int], factor: int, N: int) -> None:
    """Controlled y -> factor * y mod N on register w (values >= N unchanged)."""
    if factor == 1:
        return
    n = len(w)
    perm = [(factor * y) % N if y < N else y for y in range(2**n)]
    for ctrls, t in mmd_synthesis(perm, n):
        qubits = [ctrl] + [w[c] for c in ctrls] + [w[t]]
        qc.append(MCXGate(len(ctrls) + 1), qubits)


def c_modmul_opt(qc: QuantumCircuit, ctrl, w: list, factor: int, N: int, seed: int) -> None:
    """Like c_modmul, but uses the cheapest circuit found by modmul_synth (don't-cares
    for values >= N, X-mask, wire relabelling). Correct on every value 0..N-1."""
    if factor == 1:
        return
    _, mask, order, gates = best_modmul(factor, N, len(w), tries=1500, seed=seed)
    flips = [w[b] for b in range(len(w)) if (mask >> b) & 1]
    if flips:
        qc.x(flips)
    for ctrls, tgt in gates:
        qc.append(MCXGate(len(ctrls) + 1), [ctrl] + [w[order[c]] for c in ctrls] + [w[order[tgt]]])
    if flips:
        qc.x(flips)


def circuit(N: int, a: int, t: int, optimized: bool = False,
            known_input: bool = False, check: bool = False) -> QuantumCircuit:
    """Textbook QPE circuit for y -> a y mod N.

    known_input: the work register starts in |1>, so whichever controlled
    multiplication is applied first only has to map |1> -> |a^(2^j) mod N>,
    i.e. CNOTs onto the bits where 1 and a^(2^j) mod N differ. (Standard
    optimisation; it uses only a^(2^j) mod N.) The multiplications commute, so
    the most expensive one is moved first. All later ones are full modular
    multiplications, correct on every value 0..N-1.

    check: also measure the work register (classical register "w") and the
    scratch qubits ("anc") so that shots violating invariants of the correct
    computation can be discarded (see postselect).
    """
    n = N.bit_length()
    cnt, work = QuantumRegister(t, "count"), QuantumRegister(n, "work")
    regs = [cnt, work]
    if optimized:                                # clean scratch qubits for the MCX gates
        regs.append(QuantumRegister(max(n - 1, 1), "anc"))
    qc = QuantumCircuit(*regs, ClassicalRegister(t, "c"))
    qc.h(cnt)
    qc.x(work[0])                                # work register = |1>
    order = list(range(t))
    if known_input:
        cost = {j: (best_modmul(pow(a, 2**j, N), N, n, tries=300, seed=j)[0]
                    if pow(a, 2**j, N) != 1 else 0) for j in order}
        first = max(order, key=cost.get)
        order.remove(first)
        f = pow(a, 2**first, N)
        for b in range(n):                       # |1> -> |f>, controlled
            if ((f ^ 1) >> b) & 1:
                qc.cx(cnt[first], work[b])
    for j in order:
        if optimized:
            c_modmul_opt(qc, cnt[j], list(work), pow(a, 2**j, N), N, seed=j)
        else:
            c_modmul(qc, cnt[j], list(work), pow(a, 2**j, N), N)
    qc.compose(QFTGate(t).definition.inverse(), qubits=cnt, inplace=True)
    qc.measure(cnt, qc.cregs[0])
    if check:
        cw = ClassicalRegister(n, "w")
        qc.add_register(cw)
        qc.measure(work, cw)
        if optimized:
            ca = ClassicalRegister(len(regs[2]), "anc")
            qc.add_register(ca)
            qc.measure(regs[2], ca)
    return qc


def postselect(c_bits: list[str], w_bits: list[str] | None, anc_bits: list[str] | None,
               N: int) -> tuple[dict[str, int], float]:
    """Keep shots consistent with a correct run: scratch qubits back at 0 and a
    work register holding a unit mod N (y < N, gcd(y, N) = 1; multiplying units
    only gives units). Uses no knowledge of the order or the factors, and
    rejected shots are never used for anything else."""
    counts, kept = {}, 0
    for i, c in enumerate(c_bits):
        if anc_bits is not None and "1" in anc_bits[i]:
            continue
        if w_bits is not None:
            y = int(w_bits[i], 2)
            if y >= N or math.gcd(y, N) != 1:
                continue
        counts[c] = counts.get(c, 0) + 1
        kept += 1
    return counts, kept / len(c_bits)


def split_aer(joint: dict[str, int], regs: list[str]) -> tuple:
    """Aer joint counts 'anc w c' (last-added register first) -> per-shot lists."""
    cols = {r: [] for r in regs}
    for key, n in joint.items():
        parts = key.split()
        for r, part in zip(reversed(regs), parts):
            cols[r] += [part] * n
    return tuple(cols[r] for r in regs)


def order_from(x: int, t: int, N: int, a: int) -> int | None:
    """Smallest convergent denominator d of x / 2^t with a^d = 1 mod N."""
    frac, cf = Fraction(x, 2**t), []
    while True:
        q = math.floor(frac)
        cf.append(q)
        if frac == q:
            break
        frac = 1 / (frac - q)
    for k in range(1, len(cf) + 1):
        conv = Fraction(cf[k - 1])
        for c in reversed(cf[: k - 1]):
            conv = c + 1 / conv
        d = conv.denominator
        if d > 1 and pow(a, d, N) == 1:
            return d
    return None


def analyse(counts: dict[str, int], N: int, a: int, t: int, ideal: dict[int, float]) -> None:
    shots = sum(counts.values())
    emp = {int(b, 2): c / shots for b, c in counts.items()}
    uniform = {x: 1 / 2**t for x in range(2**t)}
    orders = {x: order_from(x, t, N, a) for x in range(2**t)}
    votes = {}                                   # r comes from the measured shots only
    for x, v in emp.items():
        if orders[x]:
            votes[orders[x]] = votes.get(orders[x], 0) + v
    if not votes:
        print("  No shot gave a valid order.")
        return
    r = max(votes, key=votes.get)

    def share(p):
        return sum(v for x, v in p.items() if orders[x] == r)

    def tvd(p, q):
        return 0.5 * sum(abs(p.get(x, 0) - q.get(x, 0)) for x in range(2**t))

    print(f"  {'outcome':>{t}} {'share':>6} {'ideal':>6}  -> order")
    for x, v in sorted(emp.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {x:0{t}b} {v:6.1%} {ideal.get(x, 0):6.1%}  -> {orders[x] or '-'}")
    if len(emp) > 10:
        print(f"  ... {len(emp) - 10} more outcomes")
    p, p0 = share(emp), share(uniform)
    z = (p - p0) / math.sqrt(p0 * (1 - p0) / shots)
    print(f"  Shots revealing r = {r}: {p:.1%} (ideal {share(ideal):.1%}, "
          f"uniform noise {p0:.1%}); {z:.1f} standard deviations above noise")
    print(f"  Distance to ideal (TVD): {tvd(emp, ideal):.3f}   "
          f"pure noise: {tvd(uniform, ideal):.3f}")
    if z < 5:
        print("  Signal is not clearly above noise: no factoring claimed.")
    elif r % 2 or pow(a, r // 2, N) == N - 1:
        print(f"  Order r = {r} found, but it is odd or a^(r/2) = -1 mod N: "
              f"Shor needs another base.")
    else:
        x = pow(a, r // 2, N)
        print(f"  Order r = {r}: gcd({x} - 1, {N}) x gcd({x} + 1, {N}) = "
              f"{math.gcd(x - 1, N)} x {math.gcd(x + 1, N)} = {N}")


def denominators(x: int, t: int) -> set[int]:
    """All continued-fraction convergent denominators (> 1) of x / 2^t."""
    frac, cf = Fraction(x, 2**t), []
    while True:
        q = math.floor(frac)
        cf.append(q)
        if frac == q:
            break
        frac = 1 / (frac - q)
    out = set()
    for k in range(1, len(cf) + 1):
        conv = Fraction(cf[k - 1])
        for c in reversed(cf[: k - 1]):
            conv = c + 1 / conv
        if conv.denominator > 1:
            out.add(conv.denominator)
    return out


def analyse_lcm(counts: dict[str, int], N: int, a: int, t: int, ideal: dict[int, float]) -> None:
    """Combine shots: rank denominators by excess over their pure-noise share,
    take the smallest lcm L of two top-ranked ones with a^L = 1 mod N. The
    signal test is each of those two denominators against noise (5 sigma)."""
    shots = sum(counts.values())
    emp = {int(b, 2): c / shots for b, c in counts.items()}
    dens = {x: denominators(x, t) for x in range(2**t)}
    tally, base, ideal_d = {}, {}, {}
    for x in range(2**t):
        for d in dens[x]:
            tally[d] = tally.get(d, 0) + emp.get(x, 0)
            base[d] = base.get(d, 0) + 1 / 2**t
            ideal_d[d] = ideal_d.get(d, 0) + ideal.get(x, 0)
    excess = {d: (tally[d] - base[d]) / math.sqrt(base[d] * (1 - base[d]) / shots + 1e-12)
              for d in tally}
    ranked = sorted(tally, key=excess.get, reverse=True)
    print("  Denominator  share  ideal  noise  above noise")
    for d in ranked[:6]:
        print(f"  {d:11d} {tally[d]:6.1%} {ideal_d[d]:6.1%} {base[d]:6.1%}  {excess[d]:+.1f} sd")
    top = ranked[:20]
    cands = [(math.lcm(p, q), p, q) for p in top for q in top
             if pow(a, math.lcm(p, q), N) == 1]
    if not cands:
        print("  No combination of measured denominators gives a valid order.")
        return
    r = min(c[0] for c in cands)                 # smallest verified L is the order
    _, d1, d2 = max((c for c in cands if c[0] == r),
                    key=lambda c: min(excess[c[1]], excess[c[2]]))
    z = min(excess[d1], excess[d2])
    print(f"  Order r = {r} = lcm({d1}, {d2}); weaker of the two is {z:.1f} sd above noise")
    if z < 5:
        print("  Signal is not clearly above noise: no factoring claimed.")
    elif r % 2 or pow(a, r // 2, N) == N - 1:
        print(f"  Order verified, but it is odd or a^(r/2) = -1 mod N: Shor needs another base.")
    else:
        x = pow(a, r // 2, N)
        print(f"  gcd({x} - 1, {N}) x gcd({x} + 1, {N}) = "
              f"{math.gcd(x - 1, N)} x {math.gcd(x + 1, N)} = {N}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bits", type=int, nargs="?", help="pick a random semiprime of this size")
    ap.add_argument("--N", type=int)
    ap.add_argument("--a", type=int)
    ap.add_argument("--seed", type=int, help="seed for choosing N and a")
    ap.add_argument("--sim", action="store_true", help="simulation only")
    ap.add_argument("--job", help="fetch results of an existing job id")
    ap.add_argument("--backend", help="backend name (default: least busy)")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--t", type=int, help="counting qubits (default 2n)")
    ap.add_argument("--optimized", action="store_true",
                    help="search for cheaper modular multiplication + scratch qubits")
    ap.add_argument("--known-input", action="store_true",
                    help="first multiplication acts on the known |1> input: CNOTs only")
    ap.add_argument("--check", action="store_true",
                    help="measure work + scratch registers and discard invalid shots")
    ap.add_argument("--lcm", action="store_true",
                    help="combine denominators over shots (allows small t)")
    ap.add_argument("--exclude-a", type=int, nargs="*", default=[],
                    help="bases already tried (a random new one is drawn)")
    ap.add_argument("--suppress", action="store_true",
                    help="dynamical decoupling + gate twirling on hardware")
    args = ap.parse_args()

    rng = random.Random(args.seed if args.seed is not None else os.urandom(8))
    N = args.N or random_semiprime(args.bits, rng)
    a = args.a or rng.choice([x for x in range(2, N - 1)
                              if math.gcd(x, N) == 1 and x not in args.exclude_a])
    n = N.bit_length()
    t = args.t or 2 * n
    qc = circuit(N, a, t, args.optimized, args.known_input, args.check)
    report = analyse_lcm if args.lcm else analyse
    print(f"N = {N} ({n} bits), a = {a}: {t} counting + {n} work qubits, "
          f"{sum(1 for i in qc.data if i.operation.name == 'mcx')} multi-controlled X gates",
          flush=True)
    regs = ["c"] + (["w"] if args.check else []) + (["anc"] if args.check and args.optimized else [])

    def from_aer(joint, label):
        if not args.check:
            return joint
        cols = split_aer(joint, regs)
        kept, rate = postselect(cols[0], cols[1], cols[2] if len(cols) > 2 else None, N)
        print(f"{label}: kept {rate:.1%} of shots after invariant checks")
        return kept

    ideal_counts = from_aer(AerSimulator(method="statevector").run(qc, shots=200_000)
                            .result().get_counts(), "Ideal (200k shots)")
    tot = sum(ideal_counts.values())
    ideal = {int(b, 2): c / tot for b, c in ideal_counts.items()}
    print("Ideal simulation:")
    report(from_aer(AerSimulator().run(qc, shots=args.shots).result().get_counts(), "Ideal"),
           N, a, t, ideal)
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
        isa = transpile(qc, backend, optimization_level=3, seed_transpiler=1,
                        qubits_initially_zero=True)
        print(f"\nCompiled for {backend.name}: depth {isa.depth()}, "
              f"{isa.num_nonlocal_gates()} two-qubit gates", flush=True)
        if args.sim:
            print(f"Noisy simulation with {backend.name}'s noise model:")
            noisy = AerSimulator.from_backend(backend)
            report(from_aer(noisy.run(isa, shots=args.shots).result().get_counts(), "Noisy"),
                   N, a, t, ideal)
            return
        sampler = SamplerV2(mode=backend)
        if args.suppress:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
            sampler.options.twirling.enable_gates = True
        job = sampler.run([isa], shots=args.shots)
        print(f"Submitted job {job.job_id()} ({backend.status().pending_jobs} jobs queued)",
              flush=True)
    result = job.result()
    print(f"\nHardware results ({job.backend().name}):")
    data = result[0].data
    counts = data.c.get_counts()
    if args.check:
        counts, rate = postselect(data.c.get_bitstrings(), data.w.get_bitstrings(),
                                  data.anc.get_bitstrings() if args.optimized else None, N)
        print(f"Hardware: kept {rate:.1%} of shots after invariant checks")
    report(counts, N, a, t, ideal)


if __name__ == "__main__":
    main()
