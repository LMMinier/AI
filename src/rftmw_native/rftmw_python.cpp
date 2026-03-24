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
 *   Python/NumPy ←→ pybind11 ←→ C++ Engine ←→ ASM Kernels
 * 
 * ASM Kernels integrated from algorithms/rft/kernels/:
 *   - rft_kernel_asm.asm (unitary RFT transform)
 *   - quantum_symbolic_compression.asm (million-qubit compression)
 *   - feistel_round48.asm (48-round cipher, 9.2 MB/s target)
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

PYBIND11_MODULE(rftmw_native, m) {
    m.doc() = "RFTMW Native Extension — high-performance RFT transform and compression.";
    m.attr("__version__") = "1.0.0";
    m.attr("HAS_AVX2") = RFTMW_HAS_AVX2;
    m.attr("HAS_AVX512") = RFTMW_HAS_AVX512;
    m.attr("HAS_FMA") = RFTMW_HAS_FMA;
    m.attr("PHI") = PHI;
    m.attr("HAS_ASM_KERNELS") = RFTMW_ENABLE_ASM;
    m.def("asm_kernels_available", []() {
#if RFTMW_ENABLE_ASM
        return true;
#else
        return false;
#endif
    });
}
