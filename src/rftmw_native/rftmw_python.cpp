/*
 * SPDX-License-Identifier: LicenseRef-SPX-Proprietary
 * Copyright (C) 2025 Luis M. Minier / quantoniumos
 * This file is listed in CLAIMS_PRACTICING_FILES.txt and is governed
 * by LICENSE-SPX-PROPRIETARY.md. Commercial use requires a separate
 * written patent license from Luis M. Minier.
 *
 * rftmw_python.cpp - Python bindings for RFTMW
 * =============================================
 *
 * pybind11 bindings exposing the C++ RFTMW engine to Python/NumPy.
 *
 * Architecture:
 *   Python/NumPy <-> pybind11 <-> C++ Engine <-> ASM Kernels
 *
 * ASM Kernels integrated from algorithms/rft/kernels/:
 *   - rft_kernel_asm.asm  (unitary RFT transform)
 *   - quantum_symbolic_compression.asm
 *   - feistel_round48.asm
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <chrono>
#include <array>
#include <random>
#include <cstring>

#include "rftmw_core.hpp"
#include "rftmw_compression.hpp"
#include "rftmw_transform_theorems.hpp"

#if RFTMW_ENABLE_ASM
#include "rftmw_asm_kernels.hpp"
#endif

namespace py = pybind11;
using namespace rftmw;

// ---------------------------------------------------------------------------
// NumPy <-> std::vector helpers
// ---------------------------------------------------------------------------

RealVec numpy_to_realvec(py::array_t<double> arr) {
    auto buf = arr.request();
    if (buf.ndim != 1) throw std::runtime_error("Input must be 1-dimensional");
    double* ptr = static_cast<double*>(buf.ptr);
    return RealVec(ptr, ptr + buf.size);
}

py::array_t<double> realvec_to_numpy(const RealVec& vec) {
    py::array_t<double> result(vec.size());
    auto buf = result.request();
    std::memcpy(buf.ptr, vec.data(), vec.size() * sizeof(double));
    return result;
}

ComplexVec numpy_to_complexvec(py::array_t<std::complex<double>> arr) {
    auto buf = arr.request();
    if (buf.ndim != 1) throw std::runtime_error("Input must be 1-dimensional");
    std::complex<double>* ptr = static_cast<std::complex<double>*>(buf.ptr);
    return ComplexVec(ptr, ptr + buf.size);
}

py::array_t<std::complex<double>> complexvec_to_numpy(const ComplexVec& vec) {
    py::array_t<std::complex<double>> result(vec.size());
    auto buf = result.request();
    std::memcpy(buf.ptr, vec.data(), vec.size() * sizeof(std::complex<double>));
    return result;
}

py::array_t<std::complex<double>> dense_to_numpy(const rftmw::theorems::Dense& mat) {
    py::array_t<std::complex<double>> result({mat.n, mat.n});
    auto buf = result.request();
    std::memcpy(buf.ptr, mat.a.data(), mat.a.size() * sizeof(std::complex<double>));
    return result;
}

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(rftmw_native, m) {
    m.doc() = "RFTMW Native Extension -- high-performance Phi-RFT transform and compression.";
    m.attr("__version__") = "1.1.0";
    m.attr("HAS_AVX2")       = RFTMW_HAS_AVX2;
    m.attr("HAS_AVX512")     = RFTMW_HAS_AVX512;
    m.attr("HAS_FMA")        = RFTMW_HAS_FMA;
    m.attr("PHI")            = PHI;
    m.attr("HAS_ASM_KERNELS") = static_cast<int>(RFTMW_ENABLE_ASM);

    m.def("asm_kernels_available", []() -> bool {
#if RFTMW_ENABLE_ASM
        return true;
#else
        return false;
#endif
    }, "Returns True if the module was compiled with ASM kernel support.");

    // -----------------------------------------------------------------------
    // RFTMWEngine -- the core Phi-RFT forward/inverse engine
    // -----------------------------------------------------------------------
    py::class_<RFTMWEngine>(m, "RFTMWEngine",
        "High-performance Phi-RFT engine. Provides forward() and inverse() "
        "transforms using AVX2-accelerated C++ with optional ASM kernels.")
        .def(py::init<size_t>(),
             py::arg("max_size") = 65536,
             "Construct an RFTMWEngine. max_size is a capacity hint (unused "
             "in current implementation but reserved for future pooling).")
        // forward: numpy float64 array -> numpy complex128 array
        .def("forward",
             [](RFTMWEngine& self, py::array_t<double> arr) {
                 return complexvec_to_numpy(self.forward(numpy_to_realvec(arr)));
             },
             py::arg("signal"),
             "Apply forward Phi-RFT to a real 1-D signal.\n"
             "Returns complex128 NumPy array of coefficients.")
        // inverse: numpy complex128 array -> numpy float64 array
        .def("inverse",
             [](RFTMWEngine& self, py::array_t<std::complex<double>> arr) {
                 return realvec_to_numpy(self.inverse(numpy_to_complexvec(arr)));
             },
             py::arg("coeffs"),
             "Apply inverse Phi-RFT to complex coefficients.\n"
             "Returns real float64 NumPy array.")
        .def("forward_sparse",
             [](RFTMWEngine& self, py::array_t<double> arr, size_t keep_k, size_t max_iter) {
                 return complexvec_to_numpy(self.forward_sparse(numpy_to_realvec(arr), keep_k, max_iter));
             },
             py::arg("signal"),
             py::arg("keep_k"),
             py::arg("max_iter") = 24,
             "Recover a sparse coefficient vector using operator-only IHT.")
        .def("inverse_sparse",
             [](RFTMWEngine& self, py::array_t<std::complex<double>> arr) {
                 return realvec_to_numpy(self.inverse_sparse(numpy_to_complexvec(arr)));
             },
             py::arg("coeffs"),
             "Synthesize a real signal from sparse Phi coefficients.")
        .def("analyze_signal_concentration",
             [](RFTMWEngine& self, py::array_t<double> arr, double energy_threshold) {
                 const auto metrics = self.analyze_signal(numpy_to_realvec(arr), energy_threshold);
                 py::dict out;
                 out["top_k"] = py::int_(metrics.top_k);
                 out["top_k_energy_ratio"] = py::float_(metrics.top_k_energy_ratio);
                 out["sparsity_ratio"] = py::float_(metrics.sparsity_ratio);
                 out["coherence_proxy"] = py::float_(metrics.coherence_proxy);
                 out["use_sparse_route"] = py::bool_(metrics.use_sparse_route);
                 return out;
             },
             py::arg("signal"),
             py::arg("energy_threshold") = 0.90,
             "Estimate whether the signal is concentrated enough for the sparse route.");

    // -----------------------------------------------------------------------
    // Smoke-test helper: roundtrip a random signal and return max abs error
    // -----------------------------------------------------------------------
    m.def("roundtrip_error",
          [](size_t n) -> double {
              RFTMWEngine eng(n);
              RealVec signal(n);
              // deterministic pseudo-random using phi seed
              double phi = PHI;
              for (size_t i = 0; i < n; ++i) {
                  phi = phi * PHI - std::floor(phi * PHI);
                  signal[i] = phi * 2.0 - 1.0;
              }
              ComplexVec coeffs  = eng.forward(signal);
              RealVec   recovered = eng.inverse(coeffs);
              double max_err = 0.0;
              for (size_t i = 0; i < n; ++i)
                  max_err = std::max(max_err, std::abs(recovered[i] - signal[i]));
              return max_err;
          },
          py::arg("n") = 64,
          "Run a forward+inverse roundtrip on a pseudo-random signal of length n.\n"
          "Returns max absolute reconstruction error (should be < 1e-10).");

    m.def("analyze_signal_concentration",
          [](py::array_t<double> arr, double energy_threshold) {
              RFTMWEngine eng(static_cast<size_t>(arr.size()));
              const auto metrics = eng.analyze_signal(numpy_to_realvec(arr), energy_threshold);
              py::dict out;
              out["top_k"] = py::int_(metrics.top_k);
              out["top_k_energy_ratio"] = py::float_(metrics.top_k_energy_ratio);
              out["sparsity_ratio"] = py::float_(metrics.sparsity_ratio);
              out["coherence_proxy"] = py::float_(metrics.coherence_proxy);
              out["use_sparse_route"] = py::bool_(metrics.use_sparse_route);
              return out;
          },
          py::arg("signal"),
          py::arg("energy_threshold") = 0.90,
          "Module-level concentration analysis helper.");
}
