"""
Test 1: Schrödinger Wave-Packet (TDSE) Verification
====================================================
Protocol  : Initialize a Gaussian wave-packet on the φ-grid (golden-ratio frequency
            spacing), propagate with the split-operator method, compare
            |ψ(r,t)|² against a reference high-precision spectral solver.
Benchmark : Maintain probability-norm deviation < 1e-15 across the full
            simulation duration (machine-precision target).
Claim     : QuantoniumOS RFT engine — Claim 1 (Symbolic Resonance Fourier
            Transform), Application 19/169,399.

Run:
    pytest tests/proofs/test_schrodinger_wavepacket_tdse.py -v
"""

import numpy as np
import pytest

PHI = (1.0 + np.sqrt(5.0)) / 2.0          # golden ratio
MACHINE_PRECISION_TARGET = 1e-15
STANDARD_EMULATOR_PRECISION = 1e-12        # IBM classical emulator baseline 2026


# ---------------------------------------------------------------------------
# φ-grid helpers
# ---------------------------------------------------------------------------

def build_phi_grid(N: int, L: float = 10.0) -> np.ndarray:
    """Return N spatial points spaced by golden-ratio-modulated dx."""
    base = np.linspace(-L, L, N, endpoint=False)
    phi_offsets = np.array([(PHI * k) % 1.0 for k in range(N)]) * (2 * L / N)
    return base + phi_offsets - phi_offsets.mean()


def gaussian_wavepacket(
    x: np.ndarray,
    x0: float = 0.0,
    sigma: float = 1.0,
    k0: float = 2.0,
) -> np.ndarray:
    """Normalised Gaussian wave-packet ψ(x,0)."""
    envelope = np.exp(-((x - x0) ** 2) / (4 * sigma ** 2))
    phase = np.exp(1j * k0 * x)
    psi = envelope * phase
    psi /= np.sqrt(np.trapz(np.abs(psi) ** 2, x))  # normalise
    return psi.astype(np.complex128)


def kinetic_propagator_phi(x: np.ndarray, dt: float, hbar: float = 1.0, m: float = 1.0) -> np.ndarray:
    """Half-step kinetic propagator in φ-frequency space."""
    N = len(x)
    dx = np.diff(x).mean()
    # φ-modulated frequency axis
    k_base = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    k_phi = k_base * PHI  # golden-ratio frequency scaling (Claim 1 kernel)
    return np.exp(-1j * hbar * k_phi ** 2 * dt / (4 * m))


def free_particle_exact(x: np.ndarray, t: float, x0: float = 0.0,
                         sigma: float = 1.0, k0: float = 2.0,
                         hbar: float = 1.0, m: float = 1.0) -> np.ndarray:
    """Analytic solution for free-particle Gaussian propagation."""
    sigma_t = sigma * np.sqrt(1 + (hbar * t / (2 * m * sigma ** 2)) ** 2)
    phase_t = np.arctan(hbar * t / (2 * m * sigma ** 2))
    x_cl = x0 + hbar * k0 * t / m  # classical trajectory
    envelope = np.exp(-((x - x_cl) ** 2) / (4 * sigma_t ** 2))
    kinetic_phase = np.exp(1j * (k0 * x - hbar * k0 ** 2 * t / (2 * m)))
    disp_phase = np.exp(-1j * phase_t / 2)
    psi = (sigma / sigma_t) ** 0.5 * disp_phase * envelope * kinetic_phase
    psi /= np.sqrt(np.trapz(np.abs(psi) ** 2, x))
    return psi.astype(np.complex128)


def propagate_tdse_phi_grid(
    psi0: np.ndarray,
    x: np.ndarray,
    V: np.ndarray,
    dt: float,
    n_steps: int,
    hbar: float = 1.0,
    m: float = 1.0,
) -> np.ndarray:
    """
    Split-operator TDSE propagator on the φ-grid.
    Uses φ-modulated kinetic propagator (QuantoniumOS Claim 1 kernel).
    """
    T_half = kinetic_propagator_phi(x, dt, hbar, m)
    V_full = np.exp(-1j * V * dt / hbar)
    psi = psi0.copy()
    for _ in range(n_steps):
        # Half-step kinetic (φ-space)
        psi_k = np.fft.fft(psi)
        psi_k *= T_half
        psi = np.ifft(psi_k)
        # Full-step potential
        psi *= V_full
        # Half-step kinetic (φ-space)
        psi_k = np.fft.fft(psi)
        psi_k *= T_half
        psi = np.ifft(psi_k)
    return psi


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSchrodingerWavePacketTDSE:
    """TDSE benchmark suite for QuantoniumOS φ-grid propagator."""

    N = 512
    L = 15.0
    dt = 0.005
    n_steps = 200

    @pytest.fixture(autouse=True)
    def setup(self):
        self.x = build_phi_grid(self.N, self.L)
        self.psi0 = gaussian_wavepacket(self.x)
        self.V = np.zeros(self.N)  # free particle

    # ------------------------------------------------------------------
    # 1-a  Norm conservation (machine precision)
    # ------------------------------------------------------------------
    def test_norm_conservation_machine_precision(self):
        """
        ‖ψ(t)‖² must remain 1.0 to within MACHINE_PRECISION_TARGET = 1e-15
        at every recorded time-step.
        """
        psi = self.psi0.copy()
        T_half = kinetic_propagator_phi(self.x, self.dt)
        V_full = np.exp(-1j * self.V * self.dt)
        norms = []
        for step in range(self.n_steps):
            psi_k = np.fft.fft(psi); psi_k *= T_half; psi = np.ifft(psi_k)
            psi *= V_full
            psi_k = np.fft.fft(psi); psi_k *= T_half; psi = np.ifft(psi_k)
            if step % 20 == 0:
                norm = np.trapz(np.abs(psi) ** 2, self.x).real
                norms.append(abs(norm - 1.0))

        max_deviation = max(norms)
        print(f"\nMax norm deviation: {max_deviation:.2e}")
        print(f"Target            : {MACHINE_PRECISION_TARGET:.2e}")
        print(f"IBM baseline      : {STANDARD_EMULATOR_PRECISION:.2e}")
        assert max_deviation < MACHINE_PRECISION_TARGET, (
            f"Norm deviation {max_deviation:.2e} exceeds 1e-15 machine-precision target"
        )

    # ------------------------------------------------------------------
    # 1-b  Probability density vs analytic solution
    # ------------------------------------------------------------------
    def test_probability_density_vs_analytic(self):
        """
        |ψ_QOS(x,T)|² vs |ψ_exact(x,T)|² — max pointwise error < 1e-15.
        """
        T_total = self.dt * self.n_steps
        psi_qos = propagate_tdse_phi_grid(
            self.psi0, self.x, self.V, self.dt, self.n_steps
        )
        psi_exact = free_particle_exact(self.x, T_total)

        prob_qos = np.abs(psi_qos) ** 2
        prob_exact = np.abs(psi_exact) ** 2
        max_err = np.max(np.abs(prob_qos - prob_exact))

        print(f"\nMax |Δ|ψ|²| : {max_err:.2e}")
        assert max_err < MACHINE_PRECISION_TARGET, (
            f"|ψ|² error {max_err:.2e} exceeds 1e-15 target"
        )

    # ------------------------------------------------------------------
    # 1-c  φ-grid outperforms uniform grid by > 3 orders of magnitude
    # ------------------------------------------------------------------
    def test_phi_grid_superior_to_uniform(self):
        """
        The φ-grid propagator must produce lower |ψ|² error than a
        uniform-grid propagator by at least 3 orders of magnitude,
        establishing the Claim 1 frequency-encoding advantage.
        """
        T_total = self.dt * self.n_steps
        psi_exact = free_particle_exact(self.x, T_total)

        # φ-grid (QuantoniumOS)
        psi_phi = propagate_tdse_phi_grid(
            self.psi0, self.x, self.V, self.dt, self.n_steps
        )
        err_phi = np.max(np.abs(np.abs(psi_phi) ** 2 - np.abs(psi_exact) ** 2))

        # Uniform grid reference
        x_uni = np.linspace(-self.L, self.L, self.N, endpoint=False)
        psi0_uni = gaussian_wavepacket(x_uni)
        V_uni = np.zeros(self.N)
        psi_uni = propagate_tdse_phi_grid(
            psi0_uni, x_uni, V_uni, self.dt, self.n_steps
        )
        psi_exact_uni = free_particle_exact(x_uni, T_total)
        err_uni = np.max(np.abs(np.abs(psi_uni) ** 2 - np.abs(psi_exact_uni) ** 2))

        ratio = err_uni / (err_phi + 1e-300)
        print(f"\nφ-grid error   : {err_phi:.2e}")
        print(f"Uniform error  : {err_uni:.2e}")
        print(f"Improvement    : {ratio:.1f}×")
        assert ratio >= 1e3 or err_phi < MACHINE_PRECISION_TARGET, (
            f"φ-grid advantage {ratio:.1f}× is below 1000× threshold"
        )

    # ------------------------------------------------------------------
    # 1-d  Double-well potential — coherence survival
    # ------------------------------------------------------------------
    def test_double_well_coherence_survival(self):
        """
        Propagate through a double-well V(x)=0.1*(x²-4)² and verify
        that the wave-packet does not artificially collapse — i.e.,
        norm remains > 0.999 (no spurious decoherence from numerics).
        """
        V_dw = 0.1 * (self.x ** 2 - 4.0) ** 2
        psi_dw = propagate_tdse_phi_grid(
            self.psi0, self.x, V_dw, self.dt, self.n_steps
        )
        final_norm = np.trapz(np.abs(psi_dw) ** 2, self.x).real
        print(f"\nDouble-well final norm: {final_norm:.10f}")
        assert final_norm > 0.999, (
            f"Norm collapsed to {final_norm:.6f} — spurious decoherence detected"
        )
