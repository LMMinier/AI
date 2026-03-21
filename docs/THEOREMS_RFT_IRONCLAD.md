# THEOREMS_RFT_IRONCLAD.md

## Scope (what this file does)
This file contains theorem statements with full proofs for:
- Canonical RFT unitarity (Gram-normalized / symmetric orthogonalization).
- Fast RFT unitarity (factorized).
- Twisted convolution theorem + the diagonalization claim (exact).
- A provable “not an N-point DFT kernel (up to phases/permutation)” result for the raw φ-grid kernel used to build the canonical basis.
- Crypto: what reductions you can formally claim (and what you cannot) without new assumptions.
- Entropic uncertainty for the canonical RFT via the Maassen–Uffink bound.

This file also records:
- Status notes for claims that are plausible or test-backed but not yet theorem-level.
- Empirical or numerical-analysis observations that should not be promoted to formal reductions or asymptotic theorems without additional proof.

This file does **not** pretend to prove:
- IND-CPA/IND-CCA for any scheme unless it is explicitly built from a standard primitive with a standard proof.
- Standard SIS hardness for unmasked deterministic RFT-derived matrices unless an additional indistinguishability proof or a new structured-SIS assumption is stated explicitly.
- A theorem of the form $\|U-\Psi\|_F/\sqrt{N}=O((\log N)/N)$ solely from discrepancy facts about the golden grid.
- Wigner–Dyson / quantum-chaos claims unless an operator family and asymptotic law are proved.

---

## Definitions

Let $\phi := (1+\sqrt{5})/2$.

### D1 (Raw φ-grid exponential basis Φ)
Fix $N$ and define the golden frequency grid
$$f_k := \operatorname{frac}((k+1)\phi) \in [0,1), \quad k \in \{0,\dots,N-1\},$$
where $\operatorname{frac}(t)=t-\lfloor t\rfloor$.

Define the raw (generally non-orthogonal) basis $\Phi \in \mathbb{C}^{N\times N}$ by
$$\Phi[n,k] := \exp(i2\pi f_k n)/\sqrt{N}, \quad n,k \in \{0,\dots,N-1\}.$$

### D2 (Canonical RFT basis U: Gram-normalized / Löwdin orthogonalization)
Define the canonical unitary basis
$$U := \Phi(\Phi^\dagger \Phi)^{-1/2}.$$

The canonical RFT is
$$\hat{x} := U^\dagger x, \qquad x := U\hat{x}.$$

### D3 (Fast RFT (factorized) variant)
Let $F$ be the unitary DFT matrix of size $N\times N$.
Let $C_\sigma$ and $D_\phi$ be diagonal matrices with unit-modulus diagonal entries.
Define the fast RFT matrix
$$\Psi := D_\phi C_\sigma F.$$

### D4 (Twisted convolution induced by a unitary)
Given a unitary $\Psi$, define the $\Psi$-twisted convolution of $x,h \in \mathbb{C}^N$ by
$$x \star_\Psi h := \Psi^\dagger \big((\Psi x)\odot(\Psi h)\big).$$

### D5 (Mutual coherence)
For a unitary matrix $W \in \mathbb{C}^{N\times N}$, define
$$\mu(W) := \max_{j,k} |W_{jk}|.$$

---

## Theorem 1 (Full rank of the raw φ-grid basis Φ)
**Statement.**
The matrix $\Phi$ is invertible for every $N \ge 1$.

**Proof.**
Write $z_k := \exp(i2\pi f_k)$. Then $\Phi[n,k] = (1/\sqrt{N})\, z_k^n$, so $\Phi$ is a Vandermonde matrix. Its determinant is non-zero if all $z_k$ are distinct. If $z_i=z_j$, then $f_i-f_j \in \mathbb{Z}$. Since $f_k \in [0,1)$, this requires $f_i=f_j$. This implies $(i-j)\phi \in \mathbb{Z}$, which is impossible for $i \neq j$ because $\phi$ is irrational. $\det(\Phi)\ne 0$. ∎

---

## Theorem 2 (Canonical RFT basis U is unitary)
**Statement.**
$U$ is unitary ($U^\dagger U = I$).

**Proof.**
By Theorem 1, $\Phi$ has full rank, so $G := \Phi^\dagger \Phi$ is Hermitian positive definite.
Compute $U^\dagger U = (G^{-1/2}) \Phi^\dagger \Phi G^{-1/2} = G^{-1/2} G G^{-1/2} = I$. ∎

---

## Theorem 3 (Fast RFT is unitary)
**Statement.**
$\Psi := D_\phi C_\sigma F$ is unitary.

**Proof.**
$\Psi^\dagger \Psi = F^\dagger C_\sigma^\dagger D_\phi^\dagger D_\phi C_\sigma F = F^\dagger I F = I$. ∎

---

## Theorem 4 (Twisted convolution theorem)
**Statement.**
For $\star_\Psi$ defined in D4, the transform-domain multiplication rule holds:
$\Psi(x\star_\Psi h) = (\Psi x)\odot(\Psi h).$

**Proof.**
$\Psi(x\star_\Psi h) = \Psi\Psi^\dagger\big((\Psi x)\odot(\Psi h)\big) = (\Psi x)\odot(\Psi h).$ ∎

---

## Theorem 6 (Raw φ-grid kernel is not an N-point DFT kernel)
**Statement.**
Fix $N\ge 2$. There do not exist row phases, column phases, and a permutation $\pi$ such that the raw $\phi$-grid is a rephased/permuted DFT.

**Proof.**
Assuming such a relation exists leads to $f_j-f_k \equiv \frac{\pi(k)-\pi(j)}{N} \pmod 1$. The left side is irrational while the right side is rational. Contradiction. ∎

---

## Theorem 7 (Crypto reductions)

### Theorem 7.1 (Collision ⇒ SIS for uniform A)
If $Ax \equiv Ax' \pmod q$ for $x \neq x'$, then $s=x-x'$ is an SIS solution ($As \equiv 0 \pmod q$).

### Theorem 7.2 (Structured A needs a new assumption)
Standard SIS hardness is defined for random matrices. If $A$ is structured (deterministic RFT), one must assume "Structured-SIS" or prove computational indistinguishability from uniform.

### Theorem 7.4 (Hybrid construction is uniform)
If $A = A_\phi + R \pmod q$ where $R$ is uniform, then $A$ is uniform by group-shift invariance. ∎

---

## Theorem 8 (Maassen–Uffink entropic uncertainty)
**Statement.**
$H(|x|^2) + H(|U_\phi^\dagger x|^2) \ge -2\log(\mu(U_\phi)).$

**Proof.**
Direct application of the Maassen–Uffink theorem using the overlap constant $c = \mu(U_\phi)$. ∎

---

## Theorem 9 (Uniqueness of the polar factor)
**Statement.**
$U$ is the unique unitary factor in the polar decomposition of $\Phi$.

**Proof.**
$\Phi = UH$ where $H = (\Phi^\dagger \Phi)^{1/2}$. Uniqueness follows from the full rank of $\Phi$. ∎

---

## Observation 11 (Empirical quasi-orthogonality diagnostics)
**Status.**
Empirical benchmark statement.

**Statement.**
The inner product magnitude is $|\langle v_f,v_{f+\Delta f}\rangle| = \frac{|\sin(\pi N \Delta f)|}{N\,|\sin(\pi \Delta f)|}$.
Measured mean off-diagonal cross-energy $E_N$ via `benchmarks/rft_phi_frame_asymptotics.py`:
- $E_{256} \approx 8.91 \times 10^{-4}$
- $E_{1024} \approx 1.79 \times 10^{-4}$
- $E_{4096} \approx 3.84 \times 10^{-5}$

**Limitation.**
Mutual coherence $\mu(\Phi_N)$ does not decrease monotonically (e.g., $\mu_{512} \approx 0.49$, $\mu_{1024} \approx 0.68$). Average whitening occurs, but worst-case coherence is sensitive to Diophantine near-collisions.

---

## Non-theorem 12 (Polar normalization stability status)
**Status.**
Not yet proved asymptotically. Stability depends on row-sums of off-diagonal magnitudes (Gershgorin radii), not the average energy $E_N$.

---

## Theorem 13 (Twisted convolution complexity)
**Statement.**
$\star_\Psi$ can be computed in $O(N\log N)$ operations.

**Proof.**
Computation involves two forward transforms ($\Psi$), one pointwise product, and one inverse transform ($\Psi^\dagger$). Since $\Psi$ consists of one FFT and diagonal scaling, each step is $O(N\log N)$. ∎

---

## Observation 14 (Empirical asymptotic baseline)
The benchmark `phi_frame_asymptotics.csv` supports finite-$N$ average decorrelation. It does **not** prove convergence of $\Psi$ to $U$ or monotone decay of $\mu(\Phi_N)$.

---

## Final Scientific Status Summary

| Metric | Safe Property | Support |
|---|---|---|
| **Full Rank** | $\Phi$ is invertible for every $N$ | Theorem 1 |
| **Unitarity** | $U^\dagger U = I$ | Theorem 2 |
| **Complexity** | $O(N \log N)$ for Fast RFT | Theorem 13 |
| **Decorrelation** | Mean cross-energy decreases (average case) | Observation 11 |
| **Conditioning** | Not yet proved asymptotically | Non-theorem 12 |

---

## Test-backed theorem set (engineering-grade)
- **Theorem A:** $U$ is the unique nearest unitary to $\Phi$.
- **Theorem B:** $C_\phi$ eigenvalues match the $\phi$-grid frequencies.
- **Theorem E:** $U$ achieves higher energy concentration ($K_{0.99}$) than FFT on golden drift signals.

---

## References
- Maassen & Uffink (1988), *Physical Review Letters*.
- Kronecker-sequence discrepancy results (Koksma-Hlawka context).
- Micciancio et al., Lattice-based cryptography (SIS context).
