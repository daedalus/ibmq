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
