# ibmq

Shor's algorithm simulated with Qiskit + Aer.

```
pip install -r requirements.txt
python shor.py        # factor 15
python shor.py 21 --a 2
```

## Performance

By default QPE uses one counting qubit that is measured and reset 2n times
(semiclassical QFT), so a run needs n + 1 qubits instead of 3n. `--full-qpe`
runs the textbook 3n-qubit circuit for comparison.

Measured on a 4-core, 15 GB machine with base a = 2 and 1024 shots:

| N    | bits | full QPE (3n qubits)    | semiclassical (n+1 qubits) |
|------|------|-------------------------|----------------------------|
| 77   | 7    | 4.7 s                   | 0.9 s                      |
| 143  | 8    | 166 s                   | 3.7 s                      |
| 323  | 9    | did not finish in 27 min | 18 s                      |
| 899  | 10   | out of memory           | 192 s, 12.5 GB             |
| 1517 | 11   | out of memory           | out of memory              |

The remaining limit is the dense 2^(n+1) x 2^(n+1) matrix used for each
controlled modular multiplication: its memory grows 4x per extra bit of N.

## Real hardware (IBM Quantum)

`hardware_shor15.py` runs N=15, a=7 on an IBM backend using a compact
controlled-swap circuit (76 two-qubit gates after compilation, against
650-860 for the generic circuits in `shor.py`). Set `IBM_QUANTUM_TOKEN` in
the environment; never commit it.

```
python hardware_shor15.py --sim       # ideal simulation only
python hardware_shor15.py             # submit to the least-busy backend
python hardware_shor15.py --job ID    # fetch results of a submitted job
```

### Result on ibm_kingston (December 2026)

4096 shots on the 156-qubit `ibm_kingston` (IBM Quantum open plan). The job
waited about 3 hours in the queue and used 3 seconds of hardware time.

| Measured | Phase | Hardware | Ideal simulator |
|----------|-------|----------|-----------------|
| 000      | 0     | 25.1%    | 24.5%           |
| 100      | 1/2   | 23.8%    | 25.3%           |
| 010      | 1/4   | 23.0%    | 25.0%           |
| 110      | 3/4   | 22.8%    | 25.2%           |
| 001, 011, 101, 111 (noise) | 1/8, 3/8, 5/8, 7/8 | 5.2% total | 0% |

94.8% of shots landed on a multiple of 1/4 (ideal 100%, pure noise 50%).
Phases 1/4 and 3/4 give order r = 4, so 7^2 mod 15 = 4 and
gcd(4 - 1, 15) = 3, gcd(4 + 1, 15) = 5: **15 = 3 x 5**.

The circuit relies on knowing in advance how multiplying by 7 and 4 mod 15
permutes the work qubits, as do all small hardware demonstrations of Shor's
algorithm.

### N = 21 on ibm_kingston (December 2026)

`hardware_shor21.py` uses base a = 4. Multiplying by 4 mod 21 only cycles
1 -> 4 -> 16, so 2 work qubits hold the cycle position and each controlled
multiplication is a controlled 3-cycle: 35 two-qubit gates after compilation.
(For comparison, the generic circuit for 21 compiles to about 16,000.)

| Measured | Phase | Order from it | Hardware | Ideal simulator |
|----------|-------|---------------|----------|-----------------|
| 000      | 0     | -             | 31.9%    | 34.3%           |
| 101      | 5/8   | 3             | 24.3%    | 23.2%           |
| 011      | 3/8   | 3             | 19.5%    | 23.6%           |
| 110      | 3/4   | -             | 6.9%     | 6.5%            |
| 010      | 1/4   | -             | 6.6%     | 6.0%            |
| 100      | 1/2   | -             | 4.3%     | 3.7%            |
| 111      | 7/8   | -             | 4.3%     | 1.2%            |
| 001      | 1/8   | -             | 2.2%     | 1.5%            |

43.8% of shots revealed r = 3 (ideal 47.2%, uniform noise 25%). The phases
k/3 are not exact in 3 binary digits, so the ideal distribution is spread
out and r is read from continued-fraction convergents (3/8 -> 1/3, 5/8 -> 2/3).
Since r = 3 is odd and 4 = 2^2, the order of 2 is 6, and 2^3 = 8 gives
gcd(7, 21) = 7, gcd(9, 21) = 3: **21 = 3 x 7**.

## Pushing the size: N = 2^m - 1 on ibm_kingston (December 2026)

`hardware_mersenne.py m` factors N = 2^m - 1 with base 2. Modulo 2^m - 1,
multiplying by 2^s is a cyclic rotation of the m bits, so each controlled
modular multiplication is a set of controlled swaps that is correct for
*every* m-bit value in the register (checked exhaustively for m = 4, 6, 8).
Unlike `hardware_shor21.py`, nothing is an index into a precomputed list.
Factors come only from the standard post-processing, and are only claimed
when the share of shots revealing the order is at least 5 standard
deviations above what uniform noise gives: with noise some outcomes still
yield r = m, and 2^m = 1 mod N would pass the classical check.

All runs: 4096 shots on ibm_kingston, empty queue, 3-9 s of hardware time each.

| m   | N (digits) | Qubits | Two-qubit gates | Shots revealing r (ideal / noise) | Above noise | Result |
|-----|-----------|--------|-----------------|-----------------------------------|-------------|--------|
| 8   | 255 (3)   | 12     | 298             | 42.7% (50% / 25%)                 | 26 sigma    | 15 x 17 |
| 16  | 65535 (5) | 21     | 1,018           | 44.5% (50% / 25%)                 | 29 sigma    | 255 x 257 |
| 32  | 4294967295 (10) | 38 | 3,559         | 40.6% (50% / 25%)                 | 23 sigma    | 65535 x 65537 |
| 64  | 2^64 - 1 (20) | 71  | 10,697          | 36.2% (50% / 25%)                 | 16.5 sigma  | (2^32 - 1) x (2^32 + 1) |
| 128 | 2^128 - 1 (39) | 136 | 34,132         | 34.7% (50% / 25%)                 | 14.4 sigma  | (2^64 - 1) x (2^64 + 1) |
| 132 | 2^132 - 1 (40) | 141 | 50,425         | 3.1% (11.4% / 3.1%), odd part 33  | none        | failed: noise only |
| 134 | 2^134 - 1 (41) | 143 | 53,559         | 1.9% (7.5% / 2.0%), odd part 67   | none        | failed: noise only |
| 144 | 2^144 - 1 (44) | 156 | 81,824         | 0.1% (8.0% / 0.3%)                | none        | failed: noise only |

**Control check (added later).** The sigma values in this table compare with
*uniform* noise, which turned out to be unsafe on this device (see the N = 21
false alarm below). For m = 128 a control circuit with base 4 (order 64, same
construction, 32,894 two-qubit gates) was run **in the same job** as the real
base-2 circuit (job `dcdetedorb1c738sbu20`, 8,192 shots each). The control's
ideal share of r = 128 outcomes is 0%, yet hardware bias gives it 28.8%; the real
circuit gives 34.9%. Real vs control: **+8.4 sigma** (an earlier unpaired control,
run hours apart, gave +5.0 sigma). So the 14.4 sigma against uniform noise was
inflated by bias, but the result survives the control.

**Largest number factored: 2^128 - 1 = 340282366920938463463374607431768211455
= 18446744073709551615 x 18446744073709551617**, on 136 of the chip's 156 qubits.
m = 256 would need 265 qubits. When m is not a power of two the phases k/m are
inexact and need many more counting qubits; m = 144 used all 156 qubits and
81,824 two-qubit gates and the signal was gone.

For m between 128 and 156 that is not a power of two, a single shot rarely
reveals the whole order, so `hardware_mersenne.py` combines shots the standard
way: it ranks continued-fraction denominators by how far they exceed their
pure-noise share and takes the smallest lcm of two that satisfies 2^L = 1 mod N
(on synthetic data this recovers r = 132 or 134 with only 25% of shots carrying
signal, and finds nothing in pure noise).

Every m from 129 to 156 is accounted for:

* **Odd m** (129, 131, ..., 155): 2 has odd order m, so the gcd step cannot give
  factors with base 2. The only other bases that keep multiplication a bit
  rotation are -2^k, and for those a^(r/2) = -1 mod N, which also fails.
* **Even m with no workable counting register**: 136 (checked t <= 10),
  148, 150, 152, 154, 156: the order cannot be recovered even from ideal,
  noise-free samples with the qubits left on the chip.
* **Even m that work on a perfect machine, all run on ibm_kingston**:

| m   | t  | Qubits | Two-qubit gates | Signal above noise | Result |
|-----|----|--------|-----------------|--------------------|--------|
| 128 | 8  | 136 | 34,132 | 14.4 sigma | **factored** |
| 130 | 9  | 139 | 47,983 | 1.0 sigma  | noise only |
| 132 | 9  | 141 | 50,425 | 0.0 sigma  | noise only |
| 134 | 9  | 143 | 53,559 | -0.5 sigma | noise only |
| 138 | 9  | 147 | 57,393 | 1.0 sigma  | noise only |
| 140 | 8  | 148 | 51,352 | no valid order | noise only |
| 142 | 9  | 151 | 60,595 | 2.0 sigma  | noise only |
| 144 | 12 | 156 | 81,824 | -2.3 sigma | noise only |
| 146 | 10 | 156 | 71,449 | no valid order | noise only |

Every viable size above 128 needs at least 47,983 two-qubit gates, and the
hardware keeps none of the signal there (m = 128 kept 39% at 34,132). So
**2^128 - 1 is the largest number of the form 2^m - 1 that ibm_kingston can
factor with base 2.** This is the largest result of this project; for a
random semiprime with no shortcuts the limit is 15 (see below).

**What this does and does not show.** The hardware genuinely performed phase
estimation of a modular-multiplication operator acting on up to 128 qubits,
and the measured phases gave the factors. But these numbers are the easiest
possible case for Shor's algorithm: 2 has order m mod 2^m - 1 by construction,
which is why multiplication is just a bit rotation, and anyone can factor
2^m - 1 by hand as (2^(m/2) - 1)(2^(m/2) + 1). The runs also tolerate noise
unusually well, because a bit-flip error in the work register produces
another value with the same rotation period, so only errors that reach the
counting qubits hurt. This is not evidence that a 39-digit number of
unknown structure, let alone an RSA key, could be factored on today's
hardware: the general circuit for N = 21 already needs about 16,000
two-qubit gates.

## Random semiprimes, no shortcuts (December 2026)

`hardware_random.py bits` picks a random semiprime of that size and a random
base, and builds each controlled U^(2^j) as the full permutation
y -> a^(2^j) y mod N on every register value, synthesised into
multi-controlled X gates (transformation-based synthesis, checked exhaustively
for N = 15..91 and every base). It uses t = 2n counting qubits and claims
factors only at >= 5 sigma above uniform noise, with r taken from the
measured shots.

| Step | N, base | Two-qubit gates | Shots revealing r (ideal / noise) | Above noise | Result |
|------|---------|-----------------|-----------------------------------|-------------|--------|
| 4 bits | 15, a = 11 | 922 | 42.0% (50.1% / 33.2%) | 11.9 sigma | 15 = 5 x 3 |
| 5 bits | 21, a = 5  | 19,487 | 8.8% (33.1% / 7.8%) | 2.3 sigma | noise only |

So without shortcuts, today's hardware stops at **15**. The random base 11 for
15 happened to have order 2, the easiest case. For 21, a = 5 would also have
failed on a perfect machine (5^3 = -1 mod 21), but no base helps: with fewer
counting qubits most bases still need 6,000-12,000 two-qubit gates, and the only
cheap ones (8, 13, 20) are cheap because their order is 2; choosing them for
that reason would be the shortcut this test rules out.

**Pushing 21 further** (`--optimized --t 5 --suppress`), still without shortcuts:
`modmul_synth.py` searches over don't-cares for register values >= N, X-masks
and wire relabellings for the cheapest correct circuit; spare qubits serve as
scratch space for the multi-controlled gates (a 5-control X drops from 80 to 24
CZs); t = 5 counting qubits still gives a clear ideal signal (22.9% vs 6.2%
noise); and dynamical decoupling plus gate twirling run on the hardware.

| Version of N = 21 circuit | Two-qubit gates on ibm_kingston | Signal above noise |
|---------------------------|--------------------------------|--------------------|
| plain synthesis, t = 10, a = 5 | 19,487 | 2.3 sigma (hardware) |
| optimised, t = 5, a = 17 | 4,428 | 0.4 sigma (noise model), 0.1 sigma (hardware, with suppression) |

A 4.4x reduction is not enough: N = 15 was already noisy at 922. (Base 17 would
also have failed the last step, as 17^3 = -1 mod 21, so a full run would have
needed yet another base.) Without shortcuts, **15 remains the limit** on this
hardware.

## New levers for random semiprimes, and a false alarm caught by a control

Further ideas tried on N = 21, still without shortcuts (`hardware_random.py`
flags `--known-input --lcm --check`, `modmul_synth.sat_optimize_modmul`):

* **Known input.** The work register starts in |1>, so the first controlled
  multiplication only has to map |1> -> |a^(2^j) mod N>: a few CNOTs.
* **Combining shots (lcm of denominators)** allows fewer counting qubits. Caveat
  found: for r = 6, t = 3 gives the needed denominator 3 exactly as often as pure
  noise (25.0% vs 25.0%), so t = 5 is the honest minimum.
* **Invariant checks (error detection).** Also measure the scratch qubits (must
  be 0) and the work register (must hold a unit mod N) and discard violating
  shots. Uses no knowledge of the order or factors.
* **SAT-optimal synthesis** (z3) of each modular multiplication, started from the
  best search result. With a 2-minute limit per query it found nothing cheaper
  for N = 21 (606, 420 and 512 CZ for the factors 19, 4 and 16).

Result: random base 19 (t = 5, 3,810 two-qubit gates, 20,000 shots). The invariant
checks rejected 76.5% of shots. Against *uniform* noise, the denominator 6 that
gives r = 6 stood 9.6 sigma high without the checks (4.0 sigma with them), and the
script would have printed 21 = 3 x 7. But denominator 8 was also far above noise
although ideal gives it only 3.1%, so the noise is biased. A **control run**
(base 4, order 3, same construction, 3,346 gates) settles it:

| Denominator 6 share (after checks) | base 19 (order 6) | control base 4 (order 3) |
|---|---|---|
| hardware | 7.7% | **7.5%** |
| ideal | 22.8% | 0.2% |

The control shows the same excess, so the "signal" was hardware bias, **not**
factoring. Comparing with uniform noise is not a safe test on this device.

The earlier N = 15 random-base result (base 11, order 2) was re-checked the same
way with a control (base 7, order 4, job `dcdelp0m0k8s738l0mcg`): each circuit
shows an excess of its *own* predicted outcomes (00000000 / 10000000 for base 11,
+13.1 and +9.8 sigma; 01000000 / 11000000 for base 7, -9.1 sigma the other way),
which bias cannot produce. **15 stands as the limit for random semiprimes.**
