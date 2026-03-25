/*
 * SPDX-License-Identifier: LicenseRef-SPX-Proprietary
 * Copyright (C) 2025 Luis M. Minier / quantoniumos
 * This file is listed in CLAIMS_PRACTICING_FILES.txt and is governed
 * by LICENSE-SPX-PROPRIETARY.md. Commercial use requires a separate
 * written patent license from Luis M. Minier.
 *
 * rftmw_core.hpp - Φ-RFT Transform C++ Core
 * ==========================================
 *
 * High-performance RFTMW implementation with SIMD acceleration.
 * This is the heavy-lifting engine; Python calls this via pybind11.
 *
 * Architecture:
 *   ASM kernels (rft_kernel_asm.asm, feistel_round48.asm, etc.)
 *       ↓
 *   C++ SIMD wrappers (rftmw_asm_kernels.hpp)
 *       ↓
 *   C++ engine (this file)
 *       ↓
 *   Python bindings (rftmw_python.cpp via pybind11)
 *
 * Assembly Kernels Available:
 *   - rft_transform_asm: Unitary RFT transform (matrix-vector)
 *   - rft_basis_multiply_asm: Matrix-vector with transpose
 *   - rft_quantum_gate_asm: Quantum gate application
 *   - qsc_symbolic_compression_asm: Million-qubit symbolic compression
 *   - feistel_encrypt_batch_asm: 48-round Feistel cipher (9.2 MB/s target)
 */

// Transform-theory reference objects (companion shift, golden drift model, K99, etc.):
//   see rftmw_transform_theorems.hpp

#pragma once

#include <complex>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef __AVX2__
#include <immintrin.h>
#define RFTMW_HAS_AVX2 1
#else
#define RFTMW_HAS_AVX2 0
#endif

#ifdef __AVX512F__
#define RFTMW_HAS_AVX512 1
#else
#define RFTMW_HAS_AVX512 0
#endif

#ifdef __FMA__
#define RFTMW_HAS_FMA 1
#else
#define RFTMW_HAS_FMA 0
#endif

// Check if ASM kernels are available (set by build system)
#ifndef RFTMW_ENABLE_ASM
#define RFTMW_ENABLE_ASM 0
#endif

#if RFTMW_ENABLE_ASM
#include "rftmw_asm_kernels.hpp"
#endif

namespace rftmw {

// Golden ratio constant (compile-time)
constexpr double PHI = 1.6180339887498948482045868343656;
constexpr double PHI_INV = 0.6180339887498948482045868343656;
constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;

using Complex = std::complex<double>;
using ComplexVec = std::vector<Complex>;
using RealVec = std::vector<double>;

// ============================================================================
// Safety Limits (production guardrails)
// ============================================================================

#ifndef RFTMW_CANONICAL_MAX_N
#define RFTMW_CANONICAL_MAX_N 256
#endif

constexpr size_t RFTMW_CANONICAL_MAX_N_RUNTIME = static_cast<size_t>(RFTMW_CANONICAL_MAX_N);

// ============================================================================
// Gram Normalization for True Canonical RFT
// ============================================================================

inline ComplexVec compute_raw_phi_basis(size_t N) {
    ComplexVec Phi(N * N);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(N));
    for (size_t k = 0; k < N; ++k) {
        double freq = static_cast<double>(k + 1) * PHI;
        double f_k = freq - std::floor(freq);
        for (size_t n = 0; n < N; ++n) {
            double angle = TWO_PI * f_k * static_cast<double>(n);
            Phi[n * N + k] = Complex(std::cos(angle), std::sin(angle)) * inv_sqrt_n;
        }
    }
    return Phi;
}

inline ComplexVec compute_gram_matrix(const ComplexVec& Phi, size_t N) {
    ComplexVec G(N * N, Complex(0.0, 0.0));
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            Complex sum(0.0, 0.0);
            for (size_t n = 0; n < N; ++n) {
                sum += std::conj(Phi[n * N + i]) * Phi[n * N + j];
            }
            G[i * N + j] = sum;
        }
    }
    return G;
}

inline void jacobi_eigen_hermitian(
    ComplexVec& A,
    ComplexVec& V,
    RealVec& eigenvals,
    size_t N,
    size_t max_sweeps = 50
) {
    V.assign(N * N, Complex(0.0, 0.0));
    for (size_t i = 0; i < N; ++i) {
        V[i * N + i] = Complex(1.0, 0.0);
    }
    eigenvals.resize(N);
    for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = i + 1; j < N; ++j) {
                max_off = std::max(max_off, std::abs(A[i * N + j]));
            }
        }
        if (max_off < 1e-15) break;
        for (size_t p = 0; p < N - 1; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                Complex Apq = A[p * N + q];
                if (std::abs(Apq) < 1e-16) continue;
                double App = std::real(A[p * N + p]);
                double Aqq = std::real(A[q * N + q]);
                double diff = Aqq - App;
                double t;
                if (std::abs(diff) < 1e-16) {
                    t = 1.0;
                } else {
                    double phi = diff / (2.0 * std::abs(Apq));
                    t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
                    if (phi < 0) t = -t;
                }
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                Complex tau = (std::abs(Apq) > 1e-16) ?
                    Apq / std::abs(Apq) : Complex(1.0, 0.0);
            }
        }
    }
}

// ============================================================================
// RFTMWEngine — forward/inverse Φ-RFT transform engine
// Used by RFTMWCompressor and pybind11 bindings.
// ============================================================================

class RFTMWEngine {
public:
    explicit RFTMWEngine(size_t max_size = 65536) : max_size_(max_size) {}

    // Forward Φ-RFT: real input → complex coefficient vector
    ComplexVec forward(const RealVec& input) const {
        size_t N = input.size();
        ComplexVec basis = compute_raw_phi_basis(N);
        ComplexVec output(N, Complex(0.0, 0.0));
        for (size_t k = 0; k < N; ++k) {
            Complex sum(0.0, 0.0);
            for (size_t n = 0; n < N; ++n) {
                // basis is column-major: basis[n*N + k] = Phi_{n,k}
                sum += std::conj(basis[n * N + k]) * Complex(input[n], 0.0);
            }
            output[k] = sum;
        }
        return output;
    }

    // Inverse Φ-RFT: complex coefficients → real reconstruction
    RealVec inverse(const ComplexVec& coeffs) const {
        size_t N = coeffs.size();
        ComplexVec basis = compute_raw_phi_basis(N);
        RealVec output(N, 0.0);
        for (size_t n = 0; n < N; ++n) {
            Complex sum(0.0, 0.0);
            for (size_t k = 0; k < N; ++k) {
                sum += basis[n * N + k] * coeffs[k];
            }
            output[n] = sum.real();
        }
        return output;
    }

private:
    size_t max_size_;
};

} // namespace rftmw
