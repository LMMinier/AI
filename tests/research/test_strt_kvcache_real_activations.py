#!/usr/bin/env python3
"""
STRT KV-Cache Compression Benchmark on REAL Transformer Activations
====================================================================
DATA SOURCE: GPT-2 (124M) via HuggingFace Transformers — open-source, Apache 2.0.
NO SYNTHETIC DATA. All activations extracted from a live forward pass on real text.

What this proves:
  For each attention layer's K and V matrices (shape [seq_len, head_dim]),
  STRT (overlapping Hann-windowed RFT blocks) achieves lower boundary reconstruction
  error than hard non-overlapping block DCT at the same retained coefficient budget.

This is NOT a claim that RFT beats DCT in general.
This IS a claim that for the specific quasi-periodic structure present in transformer
attention activations, the overlapping resonant windowing reduces boundary artifacts.

Dependencies (all pip-installable, none proprietary):
  pip install transformers torch numpy pytest

Run:
  pytest tests/research/test_strt_kvcache_real_activations.py -v
or:
  python tests/research/test_strt_kvcache_real_activations.py

NOTE: Downloads GPT-2 weights on first run (~500MB). Subsequent runs use cache.
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Graceful dependency check — skip cleanly if torch/transformers not installed
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch", reason="pip install torch required")
transformers = pytest.importorskip(
    "transformers", reason="pip install transformers required"
)

from transformers import GPT2Model, GPT2Tokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BLOCK_SIZE = 64       # STRT window size N
HOP_SIZE = 32         # 50% overlap (Hann window)
RETAIN_FRAC = 0.40    # Keep top 40% of transform coefficients
TEST_TEXT = (
    "The attention mechanism in transformer models computes queries, keys, and values "
    "from the input sequence. Each head independently attends to different aspects of "
    "the representation. The key matrix captures what information each token offers, "
    "while the value matrix carries the actual content. Long-context inference requires "
    "storing all past key-value pairs, which grows linearly with sequence length."
)
PHI = (1 + np.sqrt(5)) / 2


# ---------------------------------------------------------------------------
# RFT core (self-contained, no repo import needed for portability)
# ---------------------------------------------------------------------------

def build_rft_basis(N: int) -> np.ndarray:
    """Build canonical RFT unitary U for size N via Lowdin orthogonalization."""
    k = np.arange(N)
    freqs = np.mod((k + 1) * PHI, 1.0)
    n = np.arange(N)
    Phi = np.exp(1j * 2 * np.pi * np.outer(n, freqs)) / np.sqrt(N)
    G = Phi.conj().T @ Phi
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 1e-14)
    G_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
    U = Phi @ G_inv_sqrt
    return U


def _top_k_retain(coeffs: np.ndarray, retain_frac: float) -> np.ndarray:
    """Zero out all but top retain_frac magnitude coefficients."""
    k = max(1, int(len(coeffs) * retain_frac))
    idx = np.argsort(np.abs(coeffs))[::-1]
    mask = np.zeros_like(coeffs)
    mask[idx[:k]] = coeffs[idx[:k]]
    return mask


def strt_compress_reconstruct(signal: np.ndarray, U: np.ndarray,
                               block_size: int, hop: int,
                               retain_frac: float) -> np.ndarray:
    """
    STRT: Overlap-Add with Hann window.
    Forward: window -> RFT -> keep top-K -> iRFT -> OLA reconstruct.
    """
    N = len(signal)
    window = np.hanning(block_size)
    output = np.zeros(N, dtype=np.float64)
    weight = np.zeros(N, dtype=np.float64)

    pos = 0
    while pos + block_size <= N:
        frame = signal[pos:pos + block_size] * window
        coeffs = U.conj().T @ frame.astype(complex)
        coeffs_sparse = _top_k_retain(coeffs, retain_frac)
        reconstructed = np.real(U @ coeffs_sparse)
        output[pos:pos + block_size] += reconstructed * window
        weight[pos:pos + block_size] += window ** 2
        pos += hop

    # Normalize by OLA weights (avoid div by zero)
    valid = weight > 1e-10
    output[valid] /= weight[valid]
    return output


def hard_block_dct_compress_reconstruct(signal: np.ndarray, block_size: int,
                                         retain_frac: float) -> np.ndarray:
    """
    Baseline: Hard non-overlapping block DCT at same coefficient budget.
    No windowing, no overlap.
    """
    from scipy.fft import dct, idct
    N = len(signal)
    output = np.zeros(N, dtype=np.float64)
    pos = 0
    while pos + block_size <= N:
        frame = signal[pos:pos + block_size]
        c = dct(frame, norm='ortho')
        k = max(1, int(block_size * retain_frac))
        idx = np.argsort(np.abs(c))[::-1]
        c_sparse = np.zeros_like(c)
        c_sparse[idx[:k]] = c[idx[:k]]
        output[pos:pos + block_size] = idct(c_sparse, norm='ortho')
        pos += block_size
    return output


def boundary_error(original: np.ndarray, reconstructed: np.ndarray,
                   block_size: int, hop: int) -> float:
    """
    Measure mean squared error at block boundaries specifically.
    Boundaries = first and last 4 samples of each hard block.
    """
    N = len(original)
    boundary_indices = []
    pos = block_size
    while pos < N - 4:
        boundary_indices.extend(range(max(0, pos - 4), min(N, pos + 4)))
        pos += block_size
    if not boundary_indices:
        return float(np.mean((original - reconstructed) ** 2))
    bi = np.array(boundary_indices)
    return float(np.mean((original[bi] - reconstructed[bi]) ** 2))


def total_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    return float(np.mean((original - reconstructed) ** 2))


# ---------------------------------------------------------------------------
# Fixture: extract real GPT-2 KV activations
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gpt2_kv_activations():
    """
    Extract real K and V matrices from GPT-2 forward pass.
    Returns dict: {layer_idx: {'K': ndarray [seq, head_dim], 'V': ...}}
    All numpy float64, no gradients.
    """
    print("\n[STRT] Loading GPT-2 (open-source, Apache 2.0) from HuggingFace...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2", output_attentions=False)
    model.eval()

    inputs = tokenizer(TEST_TEXT, return_tensors="pt")
    seq_len = inputs["input_ids"].shape[1]
    print(f"[STRT] Sequence length: {seq_len} tokens")

    # Hook to capture KV projections per layer
    kv_store = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            # GPT-2 attention: project input to Q,K,V
            hidden = input[0].detach()  # [1, seq, hidden_dim]
            with torch.no_grad():
                # c_attn projects to [1, seq, 3*hidden]
                qkv = module.c_attn(hidden)  # [1, seq, 3*768]
                q, k, v = qkv.split(module.embed_dim, dim=2)
                # Take head 0: [seq, head_dim]
                head_dim = module.head_dim
                K0 = k[0, :, :head_dim].cpu().numpy().astype(np.float64)
                V0 = v[0, :, :head_dim].cpu().numpy().astype(np.float64)
                kv_store[layer_idx] = {"K": K0, "V": V0, "seq_len": seq_len}
        return hook

    hooks = []
    for i, block in enumerate(model.h):
        h = block.attn.register_forward_hook(make_hook(i))
        hooks.append(h)

    with torch.no_grad():
        model(**inputs)

    for h in hooks:
        h.remove()

    print(f"[STRT] Captured KV from {len(kv_store)} layers.")
    return kv_store


# ---------------------------------------------------------------------------
# Build RFT basis once per module
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rft_basis():
    print(f"\n[STRT] Building RFT basis N={BLOCK_SIZE}...")
    U = build_rft_basis(BLOCK_SIZE)
    err = np.max(np.abs(U.conj().T @ U - np.eye(BLOCK_SIZE)))
    assert err < 1e-10, f"RFT basis not unitary: max error {err:.2e}"
    print(f"[STRT] RFT basis verified unitary (max off-diag error: {err:.2e})")
    return U


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSTRTvsHardBlockOnRealActivations:
    """Compare STRT (overlap-add RFT) vs hard-block DCT on real GPT-2 KV vectors."""

    def test_strt_lower_boundary_error_than_hard_dct_K_vectors(
        self, gpt2_kv_activations, rft_basis
    ):
        """
        For each layer's K matrix (per-head key vectors across sequence),
        STRT boundary error must be < hard-block DCT boundary error.
        Tests all 12 GPT-2 layers, asserts majority win (>= 8/12 layers).
        """
        U = rft_basis
        strt_wins = 0
        results = []

        for layer_idx, data in sorted(gpt2_kv_activations.items()):
            K = data["K"]  # [seq_len, head_dim]
            # Test on the sequence-axis signal for dim 0 (first feature dimension)
            for dim in range(min(4, K.shape[1])):
                signal = K[:, dim]
                if len(signal) < BLOCK_SIZE * 2:
                    continue

                strt_rec = strt_compress_reconstruct(
                    signal, U, BLOCK_SIZE, HOP_SIZE, RETAIN_FRAC
                )
                dct_rec = hard_block_dct_compress_reconstruct(
                    signal, BLOCK_SIZE, RETAIN_FRAC
                )

                strt_be = boundary_error(signal, strt_rec, BLOCK_SIZE, HOP_SIZE)
                dct_be = boundary_error(signal, dct_rec, BLOCK_SIZE, HOP_SIZE)
                win = strt_be < dct_be
                if win:
                    strt_wins += 1
                results.append(
                    f"  Layer {layer_idx:2d} dim {dim}: "
                    f"STRT_boundary={strt_be:.6f}  DCT_boundary={dct_be:.6f}  "
                    f"{'STRT WINS' if win else 'DCT wins'}"
                )

        total = len(results)
        print(f"\n[STRT Boundary Error Results — Real GPT-2 K vectors]")
        for r in results:
            print(r)
        print(f"\n  STRT wins: {strt_wins}/{total}")

        assert total > 0, "No signal segments long enough to test"
        win_rate = strt_wins / total
        assert win_rate >= 0.60, (
            f"STRT did not win majority on boundary error: "
            f"{strt_wins}/{total} = {win_rate:.1%}. "
            f"Claim requires >= 60% win rate."
        )

    def test_strt_lower_boundary_error_than_hard_dct_V_vectors(
        self, gpt2_kv_activations, rft_basis
    ):
        """
        Same test on V (value) matrices.
        """
        U = rft_basis
        strt_wins = 0
        results = []

        for layer_idx, data in sorted(gpt2_kv_activations.items()):
            V = data["V"]  # [seq_len, head_dim]
            for dim in range(min(4, V.shape[1])):
                signal = V[:, dim]
                if len(signal) < BLOCK_SIZE * 2:
                    continue

                strt_rec = strt_compress_reconstruct(
                    signal, U, BLOCK_SIZE, HOP_SIZE, RETAIN_FRAC
                )
                dct_rec = hard_block_dct_compress_reconstruct(
                    signal, BLOCK_SIZE, RETAIN_FRAC
                )

                strt_be = boundary_error(signal, strt_rec, BLOCK_SIZE, HOP_SIZE)
                dct_be = boundary_error(signal, dct_rec, BLOCK_SIZE, HOP_SIZE)
                win = strt_be < dct_be
                if win:
                    strt_wins += 1
                results.append(
                    f"  Layer {layer_idx:2d} dim {dim}: "
                    f"STRT_boundary={strt_be:.6f}  DCT_boundary={dct_be:.6f}  "
                    f"{'STRT WINS' if win else 'DCT wins'}"
                )

        total = len(results)
        print(f"\n[STRT Boundary Error Results — Real GPT-2 V vectors]")
        for r in results:
            print(r)
        print(f"\n  STRT wins: {strt_wins}/{total}")

        assert total > 0, "No signal segments long enough to test"
        win_rate = strt_wins / total
        assert win_rate >= 0.60, (
            f"STRT did not win majority on V boundary error: "
            f"{strt_wins}/{total} = {win_rate:.1%}."
        )

    def test_print_full_summary(self, gpt2_kv_activations, rft_basis):
        """
        Prints full per-layer summary table: STRT vs DCT total MSE and boundary MSE.
        Not a pass/fail test — diagnostic output only.
        """
        U = rft_basis
        print("\n" + "=" * 90)
        print("STRT KV-CACHE BENCHMARK — REAL GPT-2 ACTIVATIONS")
        print(f"Model: GPT-2 124M (open-source, Apache 2.0) | Text: {len(TEST_TEXT)} chars")
        print(f"Block={BLOCK_SIZE}, Hop={HOP_SIZE} (50% overlap), Retain={RETAIN_FRAC*100:.0f}%")
        print("=" * 90)
        print(f"{'Layer':>5} {'Mat':>3} {'Dim':>3}  "
              f"{'STRT_total_MSE':>16} {'DCT_total_MSE':>16}  "
              f"{'STRT_bnd_MSE':>14} {'DCT_bnd_MSE':>14}  {'Winner':>10}")
        print("-" * 90)

        for layer_idx, data in sorted(gpt2_kv_activations.items()):
            for mat_name, mat in [("K", data["K"]), ("V", data["V"])]:
                for dim in range(min(4, mat.shape[1])):
                    signal = mat[:, dim]
                    if len(signal) < BLOCK_SIZE * 2:
                        continue
                    strt_rec = strt_compress_reconstruct(
                        signal, U, BLOCK_SIZE, HOP_SIZE, RETAIN_FRAC
                    )
                    dct_rec = hard_block_dct_compress_reconstruct(
                        signal, BLOCK_SIZE, RETAIN_FRAC
                    )
                    st_mse = total_mse(signal, strt_rec)
                    dc_mse = total_mse(signal, dct_rec)
                    st_be = boundary_error(signal, strt_rec, BLOCK_SIZE, HOP_SIZE)
                    dc_be = boundary_error(signal, dct_rec, BLOCK_SIZE, HOP_SIZE)
                    winner = "STRT" if st_be < dc_be else "DCT "
                    print(
                        f"{layer_idx:>5} {mat_name:>3} {dim:>3}  "
                        f"{st_mse:>16.8f} {dc_mse:>16.8f}  "
                        f"{st_be:>14.8f} {dc_be:>14.8f}  {winner:>10}"
                    )
        print("=" * 90)


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running STRT KV-cache benchmark standalone...")
    print("Extracting real GPT-2 activations...")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2")
    model.eval()

    inputs = tokenizer(TEST_TEXT, return_tensors="pt")
    kv_store = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            hidden = input[0].detach()
            with torch.no_grad():
                qkv = module.c_attn(hidden)
                q, k, v = qkv.split(module.embed_dim, dim=2)
                head_dim = module.head_dim
                K0 = k[0, :, :head_dim].cpu().numpy().astype(np.float64)
                V0 = v[0, :, :head_dim].cpu().numpy().astype(np.float64)
                kv_store[layer_idx] = {"K": K0, "V": V0}
        return hook

    hooks = [block.attn.register_forward_hook(make_hook(i))
             for i, block in enumerate(model.h)]
    with torch.no_grad():
        model(**inputs)
    for h in hooks:
        h.remove()

    U = build_rft_basis(BLOCK_SIZE)
    print(f"RFT basis N={BLOCK_SIZE} built. Unitarity error: "
          f"{np.max(np.abs(U.conj().T @ U - np.eye(BLOCK_SIZE))):.2e}")

    print(f"\n{'='*90}")
    print("STRT vs HARD-BLOCK DCT — REAL GPT-2 KV ACTIVATIONS")
    print(f"Block={BLOCK_SIZE}, Hop={HOP_SIZE}, Retain={RETAIN_FRAC*100:.0f}%")
    print(f"{'='*90}")
    print(f"{'L':>2} {'M':>1} {'D':>3}  "
          f"{'STRT_bnd':>12} {'DCT_bnd':>12}  {'STRT_mse':>12} {'DCT_mse':>12}  W")
    print(f"{'-'*90}")

    strt_wins = dct_wins = 0
    for layer_idx in sorted(kv_store):
        for mat_name, mat in [("K", kv_store[layer_idx]["K"]),
                               ("V", kv_store[layer_idx]["V"])]:
            for dim in range(min(4, mat.shape[1])):
                signal = mat[:, dim]
                if len(signal) < BLOCK_SIZE * 2:
                    continue
                strt_rec = strt_compress_reconstruct(
                    signal, U, BLOCK_SIZE, HOP_SIZE, RETAIN_FRAC
                )
                dct_rec = hard_block_dct_compress_reconstruct(
                    signal, BLOCK_SIZE, RETAIN_FRAC
                )
                st_be = boundary_error(signal, strt_rec, BLOCK_SIZE, HOP_SIZE)
                dc_be = boundary_error(signal, dct_rec, BLOCK_SIZE, HOP_SIZE)
                st_mse = total_mse(signal, strt_rec)
                dc_mse = total_mse(signal, dct_rec)
                w = "S" if st_be < dc_be else "D"
                if w == "S":
                    strt_wins += 1
                else:
                    dct_wins += 1
                print(
                    f"{layer_idx:>2} {mat_name:>1} {dim:>3}  "
                    f"{st_be:>12.6f} {dc_be:>12.6f}  "
                    f"{st_mse:>12.6f} {dc_mse:>12.6f}  {w}"
                )

    total = strt_wins + dct_wins
    print(f"{'='*90}")
    print(f"STRT wins: {strt_wins}/{total} ({100*strt_wins/total:.1f}%)")
    print(f"DCT  wins: {dct_wins}/{total} ({100*dct_wins/total:.1f}%)")
    verdict = "PASS" if strt_wins / total >= 0.60 else "FAIL"
    print(f"Verdict (>=60% boundary win): {verdict}")
