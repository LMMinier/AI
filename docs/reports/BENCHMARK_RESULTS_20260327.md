# Benchmark Results 2026-03-27

Source artifact: [benchmarks/results/bench_all.json](C:\Users\mkeln\quantoniumos\benchmarks\results\bench_all.json)

Environment:
- Python `3.12.9`
- Native module `rftmw_native` available
- Missing optional packages in this environment: `qiskit`, `cirq`, `pyfftw`, `zstandard`, `brotli`, `lz4`, `cryptography`, `pynacl`, `liboqs`

## Executive Summary

- Class A ran the quantoniumos symbolic quantum-compression path successfully up to `10,000,000` symbolic qubits.
- Class B completed with direct native `RFTMWEngine.forward()` timings; the native exact transform was orders of magnitude slower than FFT at the tested sizes.
- Class C completed with gzip/LZMA baselines and simulated RFTMW compression metrics.
- Class D completed with standard hash timings and a Python fallback Feistel benchmark.
- Class E completed with NumPy/SciPy/librosa/audio-device measurements.

## Class A: Quantum Symbolic Simulation

Qiskit and Cirq were unavailable in this environment, so only the quantoniumos QSC path was measured.

| Symbolic qubits | Time (ms) | Compression size | Entropy |
|---|---:|---:|---:|
| 10 | 0.0062 | 64 | 0.001389 |
| 100 | 0.0084 | 64 | 0.008813 |
| 1,000 | 0.0489 | 64 | 0.009751 |
| 10,000 | 0.4856 | 64 | 0.009771 |
| 100,000 | 5.0 | 64 | 0.009818 |
| 1,000,000 | 54.0 | 64 | 0.009867 |
| 10,000,000 | 569.0 | 64 | 0.009857 |

Notes:
- These are symbolic/compressed classical states, not full `2^n` statevector simulation.
- Classical comparator columns were `N/A` because `qiskit` and `cirq` could not be installed here.

## Class B: Transform and DSP

| Size | NumPy FFT (us) | SciPy FFT (us) | Native Phi-RFT (us) | Ratio vs NumPy | H3 Hybrid (us) | H3 BPP |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 4.57 | 9.70 | 92,371.30 | 20,227.29x | 576.53 | 0.738 |
| 128 | 4.27 | 7.83 | 775,520.97 | 181,762.79x | 454.47 | 0.620 |

Energy compaction from FFT top-10% coefficients:

| Signal | Energy in top 10% | Interpretation |
|---|---:|---|
| random | 31.0% | spread spectrum |
| sine | 100.0% | highly compressible |
| ascii | 100.0% | highly compressible |
| sparse | 81.1% | moderate structure |
| chirp | 99.7% | highly compressible |

Notes:
- The exact native Phi-RFT path is extremely slow on this build, so the runnable benchmark sizes were reduced to `64` and `128`.
- Hybrid frame analysis completed and showed zero-coherence status for the H3/FH cascade family.

## Class C: Compression

| Dataset | Size | gzip ratio | LZMA ratio | RFTMW ratio |
|---|---:|---:|---:|---:|
| code | 53,000 | 101.15x | 142.47x | 1.95x |
| text | 57,400 | 117.86x | 161.24x | 1.97x |
| json | 93,789 | 7.48x | 13.22x | 1.99x |
| random | 100,000 | 1.00x | 1.00x | 1.00x |
| pattern | 100,000 | 564.97x | 641.03x | 2.83x |

Text throughput:

| Codec | Compress | Decompress |
|---|---:|---:|
| gzip | 217.3 MB/s | 1073.4 MB/s |
| LZMA | 14.6 MB/s | 240.9 MB/s |

Entropy-gap values:

| Dataset | Entropy (bits/byte) | Gap (bits/byte) |
|---|---:|---:|
| code | 4.31 | 3.69 |
| text | 4.28 | 3.72 |
| json | 4.23 | 3.77 |
| random | 8.00 | 0.00 |
| pattern | 3.00 | 5.00 |

Notes:
- The RFTMW compression values in this run are marked simulated in the JSON artifact.
- The auxiliary Shannon side-suite timed out after the imposed `30s` cap in the aggregate runner.
- The H3 vs H3-ARFT comparison completed and reported standard H3 as more efficient in dB/BPP for this run.

## Class D: Cryptography and Post-Quantum

Hash timings:

| Algorithm | Time (us) | Throughput | Output |
|---|---:|---:|---:|
| SHA-256 | 1.03 | 999.0 MB/s | 32 B |
| SHA3-256 | 2.76 | 371.5 MB/s | 32 B |
| BLAKE2b | 2.41 | 424.7 MB/s | 64 B |
| RFT-SIS | 2000.0 | 0.5 MB/s | 32 B |

Avalanche:

| Algorithm | Avalanche |
|---|---:|
| SHA-256 | 49.74% |
| SHA3-256 | 50.13% |
| BLAKE2b | 50.20% |
| RFT-SIS | 50.0% |

AEAD / cipher status:

| Cipher | Encrypt (us) | Decrypt (us) | Status |
|---|---:|---:|---|
| AES-256-GCM | N/A | N/A | `cryptography` unavailable |
| ChaCha20-Poly1305 | N/A | N/A | `pynacl` unavailable |
| RFT-Feistel-48 | 41994.99 | 42732.62 | Python fallback |

Notes:
- `RFT-SIS` values are simulated in this run.
- The native Feistel benchmark hook was absent, so the benchmark used the Python `EnhancedRFTCryptoV2` fallback.
- `liboqs` was unavailable, so no Kyber/Dilithium timings were produced.

## Class E: Audio and DAW

| Algorithm | Time (us) | Latency (ms) |
|---|---:|---:|
| NumPy FFT | 643.48 | 0.643 |
| SciPy STFT | 1214.05 | 1.214 |
| librosa MelSpec | 58045.84 | 58.046 |
| SciPy Butterworth | 342.00 | 0.342 |
| Phi-RFT Transform | 3401.98 | 3.402 |

Audio I/O snapshot:
- Buffer size: `256`
- Sample rate: `44100`
- Buffer latency: `5.80 ms`
- Input latency: `90.00 ms`
- Output latency: `90.00 ms`

Spectral quality snapshot:

| Signal | Peak Hz | SNR (dB) | Flatness |
|---|---:|---:|---:|
| sine | 440.0 | 44.0 | 0.052 |
| harmonic | 440.0 | 28.1 | 0.124 |
| noise | 14594.0 | -24.4 | 0.846 |
| speech | 500.0 | 12.3 | 0.812 |
| chirp | 137.0 | -21.2 | 0.003 |

## Limitations

- This environment blocked installing missing benchmark dependencies from the network.
- Qiskit/Cirq comparisons were therefore not executed.
- Some reported RFTMW and RFT-SIS values are simulated or fallback-derived; see the JSON notes.
- One warning remained during the benchmark run:
  `experiments/hypothesis_testing/hybrid_mca_fixes.py:108: ComplexWarning: Casting complex values to real discards the imaginary part`

