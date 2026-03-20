# THEOREMS_RFT_IRONCLAD.md

## Scope (what this file does)
This file contains theorem statements with full proofs for:
- Canonical RFT unitarity (Gram-normalized / symmetric orthogonalization).
- Fast RFT unitarity (factorized).
- Twisted convolution theorem + the diagonalization claim (exact).
- A provable “not an N-point DFT kernel (up to phases/permutation)” result for the raw φ-grid kernel used to build the canonical basis.
- Crypto: what reductions you can formally claim (and what you cannot) without new assumptions.
- Entropic uncertainty for the canonical RFT via the Maassen–Uffink bound. [page:2][web:3]

This file also records:
- Status notes for claims that are plausible or test-backed but not yet theorem-level.
- Empirical or numerical-analysis observations that should not be promoted to formal reductions or asymptotic theorems without additional proof.

This file does **not** pretend to prove:
- IND-CPA/IND-CCA for any scheme unless it is explicitly built from a standard primitive with a standard proof.
- Standard SIS hardness for unmasked deterministic RFT-derived matrices unless an additional indistinguishability proof or a new structured-SIS assumption is stated explicitly. [web:11][web:7]
- A theorem of the form \(\|U-\Psi\|_F/\sqrt{N}=O((\log N)/N)\) solely from discrepancy facts about the golden grid, because classical discrepancy bounds for Kronecker sequences do not by themselves imply such a matrix-norm estimate. [page:1][web:16]
- Wigner–Dyson / quantum-chaos claims unless an operator family and asymptotic law are proved.

---

## Definitions

Let \(\phi := (1+\sqrt{5})/2\).

### D1 (Raw φ-grid exponential basis Φ)
Fix \(N\) and define the golden frequency grid
\[
f_k := \operatorname{frac}((k+1)\phi) \in [0,1), \quad k \in \{0,\dots,N-1\},
\]
where \(\operatorname{frac}(t)=t-\lfloor t\rfloor\).

Define the raw (generally non-orthogonal) basis \(\Phi \in \mathbb{C}^{N\times N}\) by
\[
\Phi[n,k] := \exp(i2\pi f_k n)/\sqrt{N}, \quad n,k \in \{0,\dots,N-1\}.
\]

This is the canonical “φ-grid exponential” kernel used to build the canonical basis.

### D2 (Canonical RFT basis U: Gram-normalized / Löwdin orthogonalization)
Define the canonical unitary basis
\[
U := \Phi(\Phi^\dagger \Phi)^{-1/2}.
\]

The canonical RFT is
\[
\hat{x} := U^\dagger x, \qquad x := U\hat{x}.
\]

### D3 (Fast RFT (factorized) variant)
Let \(F\) be the unitary DFT matrix of size \(N\times N\).
Let \(C_\sigma\) and \(D_\phi\) be diagonal matrices with unit-modulus diagonal entries:
\[
(C_\sigma)_{kk} = \exp(-i\pi \sigma g(k)), \qquad (D_\phi)_{kk} = \exp(-i2\pi h_\phi(k)),
\]
for real-valued functions \(g,h_\phi\).

Define the fast RFT matrix
\[
\Psi := D_\phi C_\sigma F.
\]

The fast transform is
\[
\hat{x}_{\mathrm{fast}} := \Psi x, \qquad x := \Psi^\dagger \hat{x}_{\mathrm{fast}}.
\]

> Important note:
> The canonical RFT basis \(U\) and the fast factorized RFT \(\Psi\) are mathematically distinct objects.
> Unitarity of both does not, by itself, imply that \(\Psi\) converges to \(U\) as \(N\to\infty\). [page:1][web:16]

### D4 (Twisted convolution induced by a unitary)
Given a unitary \(\Psi\), define the \(\Psi\)-twisted convolution of \(x,h \in \mathbb{C}^N\) by
\[
x \star_\Psi h := \Psi^\dagger \big((\Psi x)\odot(\Psi h)\big),
\]
where \(\odot\) is pointwise multiplication.

This is the exact algebraic definition used for \(\star_{\phi,\sigma}\) when the unitary is \(\Psi\).

### D5 (Mutual coherence)
For a unitary matrix \(W \in \mathbb{C}^{N\times N}\), define
\[
\mu(W) := \max_{j,k} |W_{jk}|.
\]

### D6 (Shannon entropy)
For a probability vector \(p=(p_0,\dots,p_{N-1})\), define
\[
H(p) := -\sum_{k=0}^{N-1} p_k \log p_k.
\]

### D7 (Standard SIS collision formulation)
Let \(q\ge 2\). For \(A \in \mathbb{Z}_q^{m\times n}\), SIS asks for a nonzero short vector \(s\in\mathbb{Z}^n\) such that
\[
As \equiv 0 \pmod q,
\]
with a specified norm bound such as \(\|s\|_2 \le \beta\). This is the standard random-matrix setting used by SIS reductions. [web:7][web:11]

---

## Theorem 1 (Full rank of the raw φ-grid basis Φ)
**Statement.**
The matrix \(\Phi\) is invertible for every \(N \ge 1\).

**Proof.**
Write
\[
z_k := \exp(i2\pi f_k).
\]
Then
\[
\Phi[n,k] = (1/\sqrt{N})\, z_k^n, \qquad n=0,\dots,N-1,
\]
so \(\Phi\) is a Vandermonde matrix up to the nonzero scalar factor \(1/\sqrt{N}\) per column.
Its determinant is
\[
\det(\Phi) = (1/\sqrt{N})^N \prod_{0\le i<j\le N-1}(z_j-z_i).
\]
It suffices to show \(z_i \ne z_j\) for \(i\ne j\).

If \(z_i=z_j\), then \(\exp(i2\pi(f_i-f_j))=1\), so \(f_i-f_j \in \mathbb{Z}\).
But \(f_i,f_j \in [0,1)\), hence \(f_i-f_j \in (-1,1)\), so the only possible integer is \(0\).
Therefore \(f_i=f_j\).

Now \(f_k=\operatorname{frac}((k+1)\phi)\).
If \(f_i=f_j\), then \((i-j)\phi \in \mathbb{Z}\), which is impossible because \(\phi\) is irrational.
Therefore all \(z_k\) are distinct, \(\det(\Phi)\ne 0\), and \(\Phi\) is invertible. ∎

---

## Theorem 2 (Canonical RFT basis U is unitary)
**Statement.**
\(U\) is unitary, that is,
\[
U^\dagger U = I.
\]

**Proof.**
By Theorem 1, \(\Phi\) has full rank, so
\[
G := \Phi^\dagger \Phi
\]
is Hermitian positive definite and \(G^{-1/2}\) exists.
Compute
\[
U^\dagger U
= (G^{-1/2})^\dagger \Phi^\dagger \Phi G^{-1/2}
= G^{-1/2} G G^{-1/2}
= I,
\]
since \(G^{-1/2}\) is Hermitian. ∎

---

## Theorem 3 (Fast RFT is unitary)
**Statement.**
If \(F\), \(C_\sigma\), and \(D_\phi\) are unitary, then
\[
\Psi := D_\phi C_\sigma F
\]
is unitary.

**Proof.**
Products of unitary matrices are unitary:
\[
\Psi^\dagger \Psi
= F^\dagger C_\sigma^\dagger D_\phi^\dagger D_\phi C_\sigma F
= F^\dagger C_\sigma^\dagger C_\sigma F
= F^\dagger F
= I.
\]
Hence \(\Psi\) is unitary. ∎

### Proposition 3.1 (Fast-vs-canonical approximation status)
**Status.**
Any claim of the form
\[
\delta(N) := \|U-\Psi\|_F/\sqrt{N} = O((\log N)/N)
\]
should presently be treated as a conjecture or empirical observation, not as a proved theorem. [page:1][web:16]

**Reason.**
Classical discrepancy bounds for one-dimensional Kronecker sequences control uniform distribution of the fractional parts \(\{(k+1)\phi\}\), but they do not by themselves imply a Frobenius-norm or operator-norm estimate between the Löwdin-normalized basis \(U\) and the separately defined factorized unitary \(\Psi\). [page:1][web:16]

**Safe claim.**
You may state that \(\Psi\) is a fast unitary surrogate motivated by the same φ-grid geometry as \(\Phi\), and you may compare \(\Psi\) and \(U\) numerically.
You should not presently state an asymptotic convergence theorem without a separate matrix-level proof. [page:1][web:16]

---

## Theorem 4 (Twisted convolution theorem; exact diagonalization)
**Statement.**
For \(\star_\Psi\) defined in D4, the transform-domain multiplication rule holds:
\[
\Psi(x\star_\Psi h) = (\Psi x)\odot(\Psi h).
\]
Equivalently, for each fixed \(h\), the linear operator \(T_h(x):=x\star_\Psi h\) is diagonalized by \(\Psi\):
\[
T_h = \Psi^\dagger \operatorname{diag}(\Psi h)\Psi.
\]

**Proof.**
By definition,
\[
x\star_\Psi h = \Psi^\dagger\big((\Psi x)\odot(\Psi h)\big).
\]
Apply \(\Psi\) to both sides:
\[
\Psi(x\star_\Psi h)
= \Psi\Psi^\dagger\big((\Psi x)\odot(\Psi h)\big)
= (\Psi x)\odot(\Psi h).
\]

For the operator form, note that pointwise multiplication is multiplication by a diagonal matrix:
\[
(\Psi x)\odot(\Psi h) = \operatorname{diag}(\Psi h)(\Psi x).
\]
Therefore
\[
T_h(x)=\Psi^\dagger \operatorname{diag}(\Psi h)\Psi x,
\]
that is,
\[
T_h=\Psi^\dagger \operatorname{diag}(\Psi h)\Psi.
\]
∎

### Corollary 4.1 (Eigenvalues)
The eigenvalues of \(T_h\) are exactly the components of \(\Psi h\).

---

## Theorem 5 (Algebraic properties of \(\star_\Psi\))
**Statement.**
The operation \(\star_\Psi\) is commutative and associative, and it has identity element
\[
e := \Psi^\dagger \mathbf{1},
\]
where \(\mathbf{1}\) is the all-ones vector in \(\mathbb{C}^N\):
\[
x\star_\Psi h = h\star_\Psi x,
\]
\[
(x\star_\Psi h)\star_\Psi g = x\star_\Psi (h\star_\Psi g),
\]
\[
x\star_\Psi e = x.
\]

**Proof.**
Let \(X:=\Psi x\), \(H:=\Psi h\), and \(G:=\Psi g\).
Then
\[
x\star_\Psi h = \Psi^\dagger(X\odot H).
\]
Since \(\odot\) is commutative and associative, the first two claims follow immediately.

For the identity, \(\Psi e = \mathbf{1}\), so
\[
x\star_\Psi e = \Psi^\dagger(X\odot \mathbf{1}) = \Psi^\dagger X = x.
\]
∎

---

## Theorem 6 (Raw φ-grid kernel is not an N-point DFT kernel, up to phases/permutation)
**Statement.**
Fix \(N\ge 2\).
There do not exist:
- row phases \(a_n\) with \(|a_n|=1\),
- column phases \(b_k\) with \(|b_k|=1\), and
- a permutation \(\pi\) of \(\{0,\dots,N-1\}\),

such that for all \(n,k\),
\[
\exp(i2\pi f_k n)/\sqrt{N}
=
a_n b_k \cdot \exp(-i2\pi n\,\pi(k)/N)/\sqrt{N}.
\]

Equivalently, the raw φ-grid exponential basis is not just a permuted and rephased \(N\)-point DFT.

**Proof.**
Assume such \(a_n,b_k,\pi\) exist.
Fix \(k\) and take the ratio of consecutive \(n\):

Left side:
\[
\Phi[n+1,k]/\Phi[n,k] = \exp(i2\pi f_k).
\]

Right side:
\[
(a_{n+1}/a_n)\cdot \exp(-i2\pi \pi(k)/N).
\]

The left side is independent of \(n\), so \(a_{n+1}/a_n\) must be constant in \(n\); write
\[
a_{n+1}/a_n = \exp(i\theta).
\]
Then for every \(k\),
\[
\exp(i2\pi f_k)
=
\exp(i\theta)\cdot \exp(-i2\pi \pi(k)/N),
\]
so
\[
f_k \equiv c - \pi(k)/N \pmod 1
\]
for some constant \(c\).

Now take two distinct columns \(j\ne k\).
Subtract the two frequency relations:
\[
f_j-f_k \equiv \frac{\pi(k)-\pi(j)}{N} \pmod 1.
\]

The left side equals \((j-k)\phi \pmod 1\), which is irrational because \(\phi\) is irrational and \(j-k\ne 0\).
The right side is rational.
An irrational number cannot equal a rational number modulo \(1\) in this representation.
Contradiction. ∎

**Interpretation.**
The canonical raw kernel is Fourier-like, but it is not the \(N\)-point DFT kernel in disguise.

---

## Theorem 7 (Crypto: what reductions you can and cannot claim)

### Theorem 7.1 (Collision ⇒ SIS for uniform A)
**Statement.**
Let \(A\) be uniform in \(\mathbb{Z}_q^{m\times n}\).
Define \(h(x)=Ax \pmod q\) over a bounded domain \(X\subset \mathbb{Z}^n\) such as \(\{0,1\}^n\).
If \(x\ne x'\) and \(h(x)=h(x')\), then
\[
s:=x-x'
\]
is a nonzero short vector satisfying
\[
As \equiv 0 \pmod q,
\]
that is, an SIS solution.

**Proof.**
If \(h(x)=h(x')\), then
\[
Ax \equiv Ax' \pmod q,
\]
hence
\[
A(x-x') \equiv 0 \pmod q.
\]
Since \(x\ne x'\), we have \(s=x-x'\ne 0\).
If \(X\) is bounded, then \(s\) is short, bounded by the diameter of the domain.
Therefore \(s\) is an SIS solution. ∎

### Theorem 7.2 (Structured A needs a new assumption; no automatic SIS reduction)
**Statement.**
If \(A\) is sampled from a structured distribution \(D\) rather than uniformly from \(\mathbb{Z}_q^{m\times n}\), then Theorem 7.1 does not imply security under the standard SIS assumption unless you additionally prove or assume one of the following:
1. \(A\sim D\) is computationally indistinguishable from uniform in \(\mathbb{Z}_q^{m\times n}\), or
2. you explicitly adopt a structured-SIS\((D)\) assumption. [web:11][web:7]

**Proof.**
Standard SIS hardness is defined for the appropriate random matrix distribution, not for an arbitrary distinguishable structured family. [web:11][web:7]
If \(D\) is distinguishable from uniform, then a reduction that silently replaces \(D\) by uniform is invalid.
An adversary may first distinguish the matrix distribution and then exploit whatever extra algebraic structure is present.
Therefore one must either prove indistinguishability from uniform or explicitly state a new structured assumption. [web:11][web:7]
∎

### Theorem 7.3 (Avalanche or statistical tests do not prove PRF or IND security)
**Statement.**
Passing avalanche heuristics or statistical batteries is insufficient to conclude pseudorandomness, one-wayness, PRF security, PRP security, IND-CPA, or IND-CCA security.

**Proof.**
Let \(f(x)=Mx\) over \(\mathrm{GF}(2)\), where \(M\) is an invertible binary matrix whose columns each have Hamming weight about \(m/2\).
Then flipping one input bit flips about half the output bits on average, so \(f\) has avalanche-like behavior.
But \(f\) is linear, efficiently invertible, and trivially distinguishable from a PRF by linearity tests.
Therefore avalanche-like behavior does not imply cryptographic security. ∎

### Theorem 7.4 (Hybrid construction \(A=A_\phi+R\) is uniform when R is uniform)
**Statement.**
Let \(A_\phi \in \mathbb{Z}_q^{m\times n}\) be deterministic.
Let \(R \in \mathbb{Z}_q^{m\times n}\) be sampled uniformly over the full matrix space.
Define
\[
A := A_\phi + R \pmod q.
\]

Then \(A\) is exactly uniform over \(\mathbb{Z}_q^{m\times n}\).
Hence collision resistance of \(h_A(x)=Ax \pmod q\) reduces to standard SIS with the chosen parameters.

**Proof.**
For fixed \(A_\phi\), the map
\[
R \mapsto A_\phi + R \pmod q
\]
is a bijection on \(\mathbb{Z}_q^{m\times n}\).
Uniform \(R\) therefore implies uniform \(A\) by group-shift invariance.
Then Theorem 7.1 gives the collision-to-SIS reduction. ∎

### Non-theorem 7.5 (Unmasked deterministic RFT structure)
**Status.**
Do not state a theorem claiming that solving SIS on a deterministic unmasked RFT-derived matrix \(A_\phi\) is equivalent to, or as hard as, standard SIS solely because \(\phi\) is badly approximable or geometrically special. [web:11][web:7]

**Reason.**
The literature supports standard reductions for the appropriate random-matrix setting, and structured families require either an indistinguishability proof or a separate structured hardness assumption. [web:11][web:7]

**Safe wording.**
The unmasked RFT-derived matrix family may be studied as a structured lattice family with potentially interesting geometry, but no reduction to standard SIS should be claimed without a new assumption or a proof that the induced distribution is computationally close to uniform. [web:11][web:7]

---

## Theorem 8 (Maassen–Uffink entropic uncertainty principle for the canonical RFT)
**Statement.**
Let \(U_\phi\) be the canonical RFT basis and define
\[
\mu(U_\phi) := \max_{j,k}|(U_\phi)_{jk}|.
\]
Then for every unit vector \(x\in \mathbb{C}^N\),
\[
H(|x|^2) + H(|U_\phi^\dagger x|^2) \ge -2\log(\mu(U_\phi)).
\]
This is the standard Maassen–Uffink entropic uncertainty relation specialized to the standard basis and the \(U_\phi\)-basis. [page:2][web:3]

**Proof.**
The Maassen–Uffink theorem states that for two orthonormal bases with overlap constant
\[
c := \max_{j,k} |\langle e_j, u_k\rangle|,
\]
every unit vector \(x\) satisfies
\[
H(|\langle e_j,x\rangle|^2) + H(|\langle u_k,x\rangle|^2) \ge -2\log c.
\]
Apply this with \(\{e_j\}\) the standard basis and \(\{u_k\}\) the columns of \(U_\phi\).
Then \(c=\mu(U_\phi)\), and the stated inequality follows. [page:2][web:3]
∎

**Interpretation.**
Since \(\mu(U_\phi)\in [1/\sqrt{N},1]\), the lower bound is always valid.
If \(\mu(U_\phi)>1/\sqrt{N}\), then the lower bound is weaker than the DFT bound \(\log N\), so stronger concentration is permitted without violating the finite-dimensional uncertainty principle. [page:2][web:3]

---

## Theorem 9 (Uniqueness of the canonical RFT basis as the polar-normalized Φ basis)
**Statement.**
Let \(\Phi \in \mathbb{C}^{N\times N}\) be the raw φ-grid exponential basis, and let
\[
U := \Phi(\Phi^\dagger \Phi)^{-1/2}.
\]
Then \(U\) is the unique unitary matrix such that
\[
U^\dagger \Phi
\]
is Hermitian positive definite.
Equivalently, \(U\) is the unique unitary factor in the polar decomposition of \(\Phi\).

**Proof.**
By Theorem 1, \(\Phi\) has full rank, so it admits a polar decomposition
\[
\Phi = U H, \qquad H := (\Phi^\dagger \Phi)^{1/2},
\]
where \(U\) is unitary and \(H\) is Hermitian positive definite.

Suppose there exists another unitary matrix \(U'\) such that
\[
U'^\dagger \Phi
\]
is Hermitian positive definite.
Then
\[
U'^\dagger \Phi = U'^\dagger U H.
\]
Since \(H\) is positive definite, the unitary factor \(U'^\dagger U\) must itself be Hermitian.
But any matrix that is both unitary and Hermitian has eigenvalues in \(\{\pm 1\}\).
Positive definiteness forces all eigenvalues to be \(+1\), so
\[
U'^\dagger U = I,
\]
hence \(U'=U\).
Therefore \(U\) is unique. ∎

**Interpretation.**
The canonical normalization is mathematically forced by the polar decomposition once the raw basis \(\Phi\) is fixed.

---

## Theorem 10 (Unitary diagonalization criterion for \(C_\phi\))
**Statement.**
There exists a unitary \(U\) such that
\[
U^\dagger C_\phi U
\]
is diagonal if and only if \(C_\phi\) is normal:
\[
C_\phi C_\phi^\dagger = C_\phi^\dagger C_\phi.
\]
Moreover, if such a \(U\) exists, then the same \(U\) diagonalizes every power \(C_\phi^m\).

**Proof.**
(\(\Rightarrow\)) If \(U^\dagger C_\phi U = D\) is diagonal, then
\[
C_\phi = U D U^\dagger,
\]
so
\[
C_\phi C_\phi^\dagger
= U D D^\dagger U^\dagger
= U D^\dagger D U^\dagger
= C_\phi^\dagger C_\phi.
\]
Hence \(C_\phi\) is normal.

(\(\Leftarrow\)) If \(C_\phi\) is normal, then the spectral theorem gives a unitary eigenbasis \(U\) with
\[
U^\dagger C_\phi U
\]
diagonal.
Then
\[
U^\dagger C_\phi^m U = D^m
\]
is diagonal for all \(m\). ∎

### Observation 10.1 (Pseudospectral sensitivity of non-normal \(C_\phi\))
**Status.**
This is a numerical-analysis observation, not a theorem in the present document.

**Definition.**
The \(\varepsilon\)-pseudospectrum is
\[
\Lambda_\varepsilon(C_\phi)
=
\{ z\in\mathbb{C} : \|(zI-C_\phi)^{-1}\| \ge 1/\varepsilon \}.
\]

**Safe claim.**
For non-normal matrices, pseudospectra can extend far beyond the spectrum and are commonly used as indicators of perturbation sensitivity rather than automatic robustness. [web:22][web:25][web:28]
Accordingly, any robustness claim for a non-normal implemented \(C_\phi\) should be supported by explicit conditioning or perturbation bounds, not by the pseudospectrum definition alone. [web:22][web:25][web:28]

---

## Test-backed theorem set (repo-ready and falsifiable)
These are engineering-grade, deterministic, falsifiable statements implemented by tests.
They are useful as a claims firewall, but they should be kept linguistically distinct from the fully general algebraic theorems above.

**Reference implementation:**
- `algorithms/rft/core/transform_theorems.py`

**Test suite:**
- `tests/proofs/test_rft_transform_theorems.py`

### Theorem A (Nearest-unitary optimality; polar factor)
**Statement (testable form).**
Let \(\Phi\) be the raw φ-grid basis and \(U\) its Gram-normalized form.
Then \(U\) is the unique nearest unitary to \(\Phi\) in Frobenius norm.

**Pass condition.**
- `U == polar(Φ).U` to numerical tolerance.
- `||Φ-U||_F` is no larger than the distance to many random Haar unitaries.

### Theorem B (Golden companion shift eigenstructure)
**Statement (testable form).**
Define roots
\[
z_k = \exp(i2\pi f_k), \qquad f_k = \operatorname{frac}((k+1)\phi).
\]
Let \(C_\phi\) be the Frobenius companion matrix for
\[
p(z)=\prod_k (z-z_k),
\]
and let \(V\) be the Vandermonde eigenvector matrix with columns
\[
v_k=(1,z_k,\dots,z_k^{N-1})^\top.
\]
Then
\[
C_\phi V = V\operatorname{diag}(z).
\]

**Pass condition.**
The residual
\[
\|C_\phi V - V\operatorname{diag}(z)\|_F / \|V\|_F
\]
is below a fixed tolerance, and \(V\) matches \(\sqrt{N}\,\Phi\).

### Theorem C (Golden convolution/filter algebra diagonalizes)
**Statement (testable form).**
For any filter coefficients \(h\), define
\[
H_\phi(h)=\sum_{m=0}^{N-1} h[m]\,C_\phi^m.
\]
Then the resonance eigenvectors diagonalize \(H_\phi(h)\):
\[
H_\phi(h)V = V\operatorname{diag}(p_h(z_k)).
\]

**Pass condition.**
The off-diagonal energy in
\[
V^{-1}H_\phi(h)V
\]
is below a fixed tolerance.

### Theorem D (Golden-native operator family favors the canonical RFT basis)
**Statement (testable form).**
For golden-native operators such as \(C_\phi\) and \(H_\phi(h)\), the canonical basis \(U\) yields a lower off-diagonal ratio than the FFT basis.

**Pass condition.**
For fixed \(N\) and deterministic RNG seed, CI asserts an explicit margin between RFT and FFT off-diagonal ratios.

### Theorem E (Empirical concentration under a golden drift ensemble)
**Status.**
This remains an empirical, test-backed inequality statement rather than a fully general asymptotic theorem.

**Statement (testable form).**
For signals
\[
x[n]=\exp(i2\pi(f_0 n + a\,\operatorname{frac}(n\phi))),
\]
drawn from a quasi-periodic golden-drift model, the canonical RFT basis yields more concentrated coefficients than the FFT on average, measured by \(K_{0.99}\), the smallest number of coefficients capturing at least 99% energy.

**Pass condition.**
With fixed \(N\), sample count, and RNG seed, the mean \(K_{0.99}\) for RFT is smaller than for FFT by a prescribed margin and also smaller than a random Haar-unitary baseline.

---

## References used externally
- Maassen, H. and Uffink, J.B.M. (1988). “Generalized entropic uncertainty relations.” *Physical Review Letters* 60(12), 1103. [page:2][web:3]
- Kronecker-sequence discrepancy and quasi-uniformity results may justify distributional statements about the φ-grid, but they do not by themselves prove a Frobenius-norm convergence theorem between \(U\) and \(\Psi\). [page:1][web:16]
- Standard lattice references treat SIS hardness in the random-matrix setting; structured families require indistinguishability from uniform or a distinct structured assumption. [web:11][web:7]
