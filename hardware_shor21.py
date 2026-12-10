"""Shor order finding for N=21, a=4 on real IBM Quantum hardware.

Like hardware_shor15.py this is a "compiled" circuit: multiplying by 4 mod 21
only ever cycles 1 -> 4 -> 16 -> 1, so the work register stores which of those
three values it holds (00, 01, 10) in 2 qubits, and each controlled
multiplication is a controlled 3-cycle. That uses knowledge of the cycle, as do
the published hardware demonstrations for 21 (e.g. Martin-Lopez et al. 2012).

4 has order 3 mod 21. The phases k/3 are not exact in binary, so the
measured distribution is spread out and the order is read from continued
fraction convergents. r = 3 is odd, so the gcd step uses 4 = 2^2: the order of
2 is then 6 (2^3 != 1 mod 21), and gcd(2^3 +- 1, 21) gives the factors.

Usage:
    export IBM_QUANTUM_TOKEN=...          # never commit this
    python hardware_shor21.py --sim       # ideal + noisy simulation only
    python hardware_shor21.py             # submit to the least-busy backend
    python hardware_shor21.py --job ID    # fetch results of a submitted job
"""

import argparse
import math
import os
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit_aer import AerSimulator

N, A, T = 21, 4, 3  # modulus, base, counting qubits


def c_cycle(steps: int) -> UnitaryGate:
    """Controlled i -> i + steps mod 3 on a 2-qubit register (index 3 untouched).

    Qubit 0 is the control, qubits 1-2 the register. Index i stands for 4^i mod 21.
    """
    U = np.zeros((8, 8))
    for i in range(4):
        j = (i + steps) % 3 if i < 3 else i
        U[2 * i, 2 * i] = 1          # control off
        U[2 * j + 1, 2 * i + 1] = 1  # control on
    return UnitaryGate(U, label=f"c-x4^{steps}")


def circuit() -> QuantumCircuit:
    qc = QuantumCircuit(T + 2, T)
    w = [T, T + 1]
    qc.h(range(T))                   # work register starts at index 0 = value 1
    for j in range(T):
        steps = 2**j % 3             # 4^(2^j) = 4^(2^j mod 3) mod 21
        if steps:
            qc.append(c_cycle(steps), [j] + w)
    qc.compose(QFTGate(T).definition.inverse(), qubits=range(T), inplace=True)
    qc.measure(range(T), range(T))
    return qc


def order_from(bits: str) -> int | None:
    """Smallest convergent denominator d of the measured phase with A^d = 1 mod N."""
    phase = Fraction(int(bits, 2), 2**T)
    cf, x = [], phase
    while True:                      # continued fraction expansion
        a = math.floor(x)
        cf.append(a)
        if x == a:
            break
        x = 1 / (x - a)
    for k in range(1, len(cf) + 1):
        conv = Fraction(cf[k - 1])
        for c in reversed(cf[: k - 1]):
            conv = c + 1 / conv
        d = conv.denominator
        if d > 1 and pow(A, d, N) == 1:
            return d
    return None


def analyse(counts: dict[str, int]) -> None:
    shots = sum(counts.values())
    print(f"  {'bits':>5} {'count':>6} {'share':>6}  phase  -> order")
    hits = {}
    for bits, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        r = order_from(bits)
        hits[r] = hits.get(r, 0) + c
        print(f"  {bits:>5} {c:6d} {c / shots:6.1%}  {int(bits, 2) / 2**T:.3f}  -> {r or '-'}")
    found = hits.get(3, 0) / shots
    print(f"  Shots revealing r = 3: {found:.1%} "
          f"(ideal {IDEAL_R3:.1%}, uniform noise {NOISE_R3:.1%})")
    if 3 in hits:
        # r(4) = 3 is odd; 4 = 2^2 so ord(2) is 3 or 6, and 2^3 = 8 != 1 mod 21.
        x = pow(2, 3, N)
        print(f"  Order of 4 is 3 -> order of 2 is 6 -> 2^3 = {x}: "
              f"gcd({x}-1, 21) = {math.gcd(x - 1, N)}, gcd({x}+1, 21) = {math.gcd(x + 1, N)}")


def r3_share(counts: dict[str, float]) -> float:
    total = sum(counts.values())
    return sum(c for b, c in counts.items() if order_from(b) == 3) / total


def main() -> None:
    global IDEAL_R3, NOISE_R3
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="simulation only")
    ap.add_argument("--job", help="fetch results of an existing job id")
    ap.add_argument("--backend", help="backend name (default: least busy)")
    ap.add_argument("--shots", type=int, default=4096)
    args = ap.parse_args()

    qc = circuit()
    ideal = AerSimulator().run(qc, shots=200_000).result().get_counts()
    IDEAL_R3 = r3_share(ideal)
    NOISE_R3 = r3_share({format(i, f"0{T}b"): 1 for i in range(2**T)})
    print("Ideal simulation:")
    analyse(AerSimulator().run(qc, shots=args.shots).result().get_counts())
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
        isa = transpile(qc, backend, optimization_level=3, seed_transpiler=1)
        print(f"\nCompiled for {backend.name}: depth {isa.depth()}, "
              f"{isa.num_nonlocal_gates()} two-qubit gates")
        if args.sim:
            noisy = AerSimulator.from_backend(backend)
            print(f"Noisy simulation with {backend.name}'s noise model:")
            analyse(noisy.run(isa, shots=args.shots).result().get_counts())
            return
        job = SamplerV2(mode=backend).run([isa], shots=args.shots)
        print(f"Submitted job {job.job_id()} ({backend.status().pending_jobs} jobs queued)",
              flush=True)
    result = job.result()                      # blocks until the job finishes
    print(f"\nHardware results ({job.backend().name}):")
    analyse(result[0].data.c.get_counts())


if __name__ == "__main__":
    main()
