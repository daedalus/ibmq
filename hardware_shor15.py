"""Shor order finding for N=15, a=7 on real IBM Quantum hardware.

The generic circuit in shor.py stores each controlled modular multiplication
as a dense matrix, which compiles into thousands of two-qubit gates: far too
deep for today's noisy hardware. This uses the standard compact construction
for N=15: multiplying by 7 or 4 mod 15 is a fixed permutation of the 4 work
qubits, built from swaps and X gates, so each controlled step is a few
controlled-swaps. (It relies on knowing these permutations in advance, which is
how all small hardware demonstrations of Shor's algorithm are done.)

7 has order 4 mod 15, so U^4 = I and only 2 counting qubits carry
information; a 3rd is kept so the result can show a wrong-answer rate.

Usage:
    export IBM_QUANTUM_TOKEN=...          # never commit this
    python hardware_shor15.py --sim       # ideal simulator only
    python hardware_shor15.py             # submit to the least-busy backend
    python hardware_shor15.py --job ID    # fetch results of a submitted job
"""

import argparse
import math
import os
from fractions import Fraction

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit_aer import AerSimulator

N, A, T = 15, 7, 3  # modulus, base, counting qubits


def c_mult(qc: QuantumCircuit, ctrl: int, w: list[int], factor: int) -> None:
    """Controlled |y> -> |factor * y mod 15> on work qubits w (little-endian)."""
    if factor == 1:
        return
    if factor == 4:          # 4y mod 15 rotates the 4 bits left by 2
        qc.cswap(ctrl, w[1], w[3])
        qc.cswap(ctrl, w[0], w[2])
    elif factor == 7:        # 7y = -8y mod 15: rotate left by 3, then flip all bits
        qc.cswap(ctrl, w[2], w[3])
        qc.cswap(ctrl, w[1], w[2])
        qc.cswap(ctrl, w[0], w[1])
        for q in w:
            qc.cx(ctrl, q)
    else:
        raise ValueError(f"no compact circuit for factor {factor}")


def circuit() -> QuantumCircuit:
    qc = QuantumCircuit(T + 4, T)
    w = list(range(T, T + 4))
    qc.h(range(T))
    qc.x(w[0])               # work register = |1>
    for j in range(T):
        c_mult(qc, j, w, pow(A, 2**j, N))
    qc.compose(QFTGate(T).definition.inverse(), qubits=range(T), inplace=True)
    qc.measure(range(T), range(T))
    return qc


def analyse(counts: dict[str, int]) -> None:
    shots = sum(counts.values())
    good = 0
    print(f"  {'bits':>5} {'count':>6} {'share':>6}  phase  -> r guess")
    for bits, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        phase = int(bits, 2) / 2**T
        r = Fraction(phase).limit_denominator(N).denominator
        ideal = int(bits, 2) % (2**T // 4) == 0   # ideal outputs: multiples of 1/4
        good += c if ideal else 0
        print(f"  {bits:>5} {c:6d} {c / shots:6.1%}  {phase:.3f}  -> {r}{'' if ideal else '   (noise)'}")
    print(f"  Outputs that are multiples of 1/4: {good / shots:.1%} (ideal 100%, pure noise 50%)")
    # Most common outcome that yields a valid order wins.
    for bits, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        r = Fraction(int(bits, 2) / 2**T).limit_denominator(N).denominator
        if r % 2 == 0 and pow(A, r, N) == 1:
            x = pow(A, r // 2, N)
            print(f"  Order r = {r}: gcd({x}-1, 15) = {math.gcd(x - 1, N)}, "
                  f"gcd({x}+1, 15) = {math.gcd(x + 1, N)}")
            return
    print("  No valid order found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="ideal simulation only")
    ap.add_argument("--job", help="fetch results of an existing job id")
    ap.add_argument("--backend", help="backend name (default: least busy)")
    ap.add_argument("--shots", type=int, default=4096)
    args = ap.parse_args()

    qc = circuit()
    print("Ideal simulation:")
    analyse(AerSimulator().run(qc, shots=args.shots).result().get_counts())
    if args.sim:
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
        job = SamplerV2(mode=backend).run([isa], shots=args.shots)
        print(f"Submitted job {job.job_id()} ({backend.status().pending_jobs} jobs queued)")
    result = job.result()                      # blocks until the job finishes
    print(f"\nHardware results ({job.backend().name}):")
    analyse(result[0].data.c.get_counts())


if __name__ == "__main__":
    main()
