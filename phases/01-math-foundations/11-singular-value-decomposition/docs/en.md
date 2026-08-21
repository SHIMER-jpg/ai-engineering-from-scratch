# Singular Value Decomposition

> SVD is the Swiss Army knife of linear algebra. Every matrix has one. Every data scientist needs one.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices Operations), 03 (Matrix Transformations)
**Time:** ~120 minutes

## Learning Objectives

- Implement SVD via power iteration and explain the geometric meaning of U, Sigma, and V^T
- Apply truncated SVD for image compression and measure the compression ratio vs reconstruction error
- Compute the Moore-Penrose pseudoinverse via SVD to solve overdetermined least-squares systems
- Connect SVD to PCA, recommendation systems (latent factors), and Latent Semantic Analysis in NLP

## The Problem

You have a 1000x2000 matrix. Maybe it is user-movie ratings. Maybe it is a document-term frequency table. Maybe it is the pixel values of an image. You need to compress it, denoise it, find hidden structure in it, or solve a least-squares system with it. Eigendecomposition only works on square matrices. Even then, it requires the matrix to have a full set of linearly independent eigenvectors.

SVD works on any matrix. Any shape. Any rank. No conditions. It decomposes the matrix into three factors that reveal the geometry of what the matrix does to space. It is the most general and most useful factorization in all of linear algebra.

## The Concept

### Bridge from rank and bases

Before SVD, recall three ideas. A **basis** is a set of independent directions used as coordinates. The **rank** of a matrix is the number of input directions that survive as independent output directions. A matrix-vector product combines the columns of the matrix using the entries of the input vector:

```text
A x = x_1 a_1 + x_2 a_2 + ... + x_n a_n
```

SVD chooses especially useful orthonormal bases for the input and output spaces. In those coordinates, the matrix does not mix directions: it only scales them. The number of positive scaling factors is exactly `rank(A)`.

### What SVD does geometrically

Every real matrix, regardless of shape, can be described as three operations in sequence: change to an orthonormal input basis, scale coordinate axes (possibly deleting or adding zero dimensions), then change to an orthonormal output basis. For square matrices with determinant `+1`, the basis changes are rotations; in general an orthogonal factor may also include a reflection. Calling the process "rotate-scale-rotate" is useful shorthand, but rectangular matrices also change dimension.

```text
A = U * Sigma * V^T

      m x n     m x m    m x n    n x n
     (any)    (rotate)  (scale)  (rotate)
```

Given any matrix A, SVD factors it into:
- V^T rotates vectors in the input space (n-dimensional)
- Sigma scales along each axis (stretches or compresses)
- U rotates the result into the output space (m-dimensional)

```mermaid
graph LR
    A["Input space (n-dim)\nData cloud\n(arbitrary orientation)"] -->|"V^T\n(rotate)"| B["Scaled space\nAligned with axes\nthen scaled by Sigma"]
    B -->|"U\n(rotate)"| C["Output space (m-dim)\nRotated to output\norientation"]
```

Think of it this way. You hand SVD a matrix. It tells you: "This matrix takes a unit sphere of inputs, first expresses it in the right-singular-vector coordinates using `V^T`, then stretches or crushes each coordinate using `Sigma`, then places the result in the output space using `U`." The image is an ellipsoid, possibly flattened when the matrix is rank-deficient. Its nonzero semiaxis lengths are the singular values.

### The full decomposition

For a matrix A with shape m x n:

```text
A = U * Sigma * V^T

where:
  U     is m x m, orthogonal (U^T U = I)
  Sigma is m x n, diagonal (singular values on the diagonal)
  V     is n x n, orthogonal (V^T V = I)

The singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0
where r = rank(A)
```

This is the **full SVD**. Libraries often return the **reduced** (or economy) SVD instead. If `p = min(m, n)`, its shapes are:

```text
U:       m x p
Sigma:   p x p
V^T:     p x n
A:       m x n
```

Both forms reconstruct the same `A`. The reduced form omits extra basis vectors paired only with zeros, so it usually saves memory. A rank-`r` or compact SVD goes further and keeps only the `r` positive singular values, giving shapes `m x r`, `r x r`, and `r x n`.

The columns of U are called left singular vectors. The columns of V are called right singular vectors. The diagonal entries of Sigma are called singular values. They are always non-negative and conventionally sorted in decreasing order.

### Left singular vectors, singular values, right singular vectors

Each component of the SVD has a distinct geometric meaning.

**Right singular vectors (columns of V):** In the full SVD, these form an orthonormal basis for the input space `R^n`. They are the directions in input space that the matrix maps to mutually orthogonal output directions; zero singular values identify input directions in the null space. Think of them as the natural coordinate system for the domain.

**Singular values (diagonal of Sigma):** These are the scaling factors. The i-th singular value tells you how much the matrix stretches vectors along the i-th right singular vector. A singular value of zero means the matrix crushes that direction entirely.

**Left singular vectors (columns of U):** In the full SVD, these form an orthonormal basis for the output space `R^m`. For every positive singular value, the i-th left singular vector is the direction where the i-th right singular vector lands. Additional left singular vectors complete the output basis but need not be reached by `A`.

The relationship between them:

```text
A * v_i = sigma_i * u_i

The matrix A takes the i-th right singular vector v_i,
scales it by sigma_i, and maps it to the i-th left singular vector u_i.
```

This gives you a coordinate-by-coordinate picture of what any matrix does.

The singular vectors are not always unique. Their signs may be flipped together, and when singular values repeat, any orthonormal basis of the corresponding singular subspace is valid. The subspace and singular values—not a particular set of displayed arrows—are the invariant information.

### Outer product form

The SVD can be written as a sum of rank-1 matrices:

```text
A = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T + ... + sigma_r * u_r * v_r^T

Each term sigma_i * u_i * v_i^T is a rank-1 matrix (an outer product).
The full matrix is the sum of r such matrices, where r is the rank.
```

An **outer product** is different from a dot product. If `u` has `m` entries and `v` has `n`, then `u v^T` is an `m x n` matrix whose entry `(j, l)` is `u_j v_l`. It has rank 1 when both vectors are nonzero: every column is a multiple of `u`.

This form is the foundation of low-rank approximation. Each term adds one layer of structure. The first term captures the direction with the greatest matrix action as measured by the singular value, the second captures the greatest remaining orthogonal direction, and so on. Truncating this sum gives the best approximation at a given rank under the norms stated below; "important" is relative to that mathematical error measure, not necessarily to a downstream AI task.

```text
Rank-1 approx:    A_1 = sigma_1 * u_1 * v_1^T
                  (captures the dominant pattern)

Rank-2 approx:    A_2 = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T
                  (captures the two most important patterns)

Rank-k approx:    A_k = sum of top k terms
                  (optimal by the Eckart-Young theorem)
```

### Relationship to eigendecomposition

Eigendecomposition asks for directions that a **square** matrix sends back along themselves. SVD asks a broader question for a possibly rectangular matrix: which orthogonal input directions map to which orthogonal output directions? The connection is that `A^T A` maps the input space back to itself, while `A A^T` maps the output space back to itself. Both are symmetric positive semidefinite, so they have orthonormal eigenvector bases and non-negative eigenvalues.

```text
A^T A = V * Sigma^T * U^T * U * Sigma * V^T
      = V * Sigma^T * Sigma * V^T
      = V * D * V^T

where D = Sigma^T * Sigma is a diagonal matrix with sigma_i^2 on the diagonal.

So:
- The right singular vectors (V) are eigenvectors of A^T A
- The singular values squared (sigma_i^2) are eigenvalues of A^T A

Similarly:
A A^T = U * Sigma * V^T * V * Sigma^T * U^T
      = U * Sigma * Sigma^T * U^T

So:
- The left singular vectors (U) are eigenvectors of A A^T
- The eigenvalues of A A^T are also sigma_i^2
```

This connection tells you three things:
1. Singular values are always real and non-negative (they are square roots of eigenvalues of a positive semi-definite matrix).
2. You could compute SVD via eigendecomposition of A^T A, but this squares the condition number and loses numerical precision. Dedicated SVD algorithms avoid this.
3. When `A` is square and symmetric positive semidefinite, an eigendecomposition can be chosen as an SVD. For a symmetric matrix with negative eigenvalues, singular values are the absolute eigenvalues and signs must be absorbed into one singular-vector factor, so the decompositions are not literally identical.

### Truncated SVD: low-rank approximation

The Eckart-Young-Mirsky theorem states that, for `0 <= k < r`, keeping the top `k` singular terms gives a best rank-at-most-`k` approximation in both the Frobenius norm and the spectral (operator 2-) norm:

```text
A_k = U_k * Sigma_k * V_k^T

where:
  U_k     is m x k  (first k columns of U)
  Sigma_k is k x k  (top-left k x k block of Sigma)
  V_k     is n x k  (first k columns of V)

Approximation error = sigma_{k+1}  (in spectral norm)
                    = sqrt(sigma_{k+1}^2 + ... + sigma_r^2)  (in Frobenius norm)
```

This is not just "a good" approximation. Under those two norms, no rank-at-most-`k` matrix is closer to `A`. The minimizer is unique when `sigma_k > sigma_{k+1}`; tied singular values can produce multiple equally good approximations. The theorem does not automatically claim optimality for every possible matrix norm or task-specific loss.

| Component | Relative magnitude | Kept in rank-3 approx? |
|-----------|-------------------|------------------------|
| sigma_1 | Largest | Yes |
| sigma_2 | Large | Yes |
| sigma_3 | Medium-large | Yes |
| sigma_4 | Medium | No (error) |
| sigma_5 | Medium-small | No (error) |
| sigma_6 | Small | No (error) |
| sigma_7 | Very small | No (error) |
| sigma_8 | Tiny | No (error) |

Keep top 3: A_3 captures the three largest singular values. Error = remaining values (sigma_4 through sigma_8).

If singular values decay fast, a small k captures most of the matrix. If they decay slowly, the matrix has no low-rank structure.

### Image compression with SVD

A grayscale image is a matrix of pixel intensities. An 800x600 image has 480,000 values. SVD lets you approximate it with far fewer.

```text
Original image: 800 x 600 = 480,000 values

SVD with rank k:
  U_k:      800 x k values
  Sigma_k:  k values
  V_k:      600 x k values
  Total:    k * (800 + 600 + 1) = k * 1401 values

  k=10:   14,010 values   (2.9% of original)
  k=50:   70,050 values  (14.6% of original)
  k=100: 140,100 values  (29.2% of original)

  The compression ratio improves as k gets smaller,
  but visual quality degrades.
```

Many natural images have decaying singular values, so early components often capture broad correlated structure while later components capture finer detail and sometimes noise. How quickly they decay—and whether rank 50 looks acceptable—depends on the image. The storage count above also ignores numeric precision, file headers, entropy coding, and the fact that production image codecs exploit additional structure, so it is an educational parameter count rather than a practical file-size guarantee.

### SVD for recommendation systems

The Netflix Prize made this famous. You have a user-movie ratings matrix where most entries are missing.

```text
             Movie1  Movie2  Movie3  Movie4  Movie5
  User1      [  5      ?       3       ?       1  ]
  User2      [  ?      4       ?       2       ?  ]
  User3      [  3      ?       5       ?       ?  ]
  User4      [  ?      ?       ?       4       3  ]

  ? = unknown rating
```

The modeling assumption is that the ratings matrix is approximately low rank: users' preferences can be summarized by fewer latent coordinates than there are movies. The factors are mathematical directions and are not guaranteed to align cleanly with human labels such as genre.

Ordinary SVD requires a complete numeric matrix. Applying it after filling missing entries decomposes that filled-in matrix into:
- U: user profiles in latent factor space
- Sigma: importance of each latent factor
- V^T: movie profiles in latent factor space

A user's predicted rating for a movie is the dot product of their user profile with the movie's profile (weighted by singular values). The low-rank approximation fills in the missing entries.

Naively treating missing ratings as zeros or means can bias the result. In practice, matrix-factorization objectives such as regularized alternating least squares or stochastic-gradient methods optimize only observed entries. These methods share the low-rank latent-factor idea but are not simply ordinary SVD of the sparse, incomplete table.

### SVD in NLP: Latent Semantic Analysis

Latent Semantic Analysis (LSA), also called Latent Semantic Indexing (LSI), applies SVD to a term-document matrix.

```text
             Doc1   Doc2   Doc3   Doc4
  "cat"      [  3      0      1      0  ]
  "dog"      [  2      0      0      1  ]
  "fish"     [  0      4      1      0  ]
  "pet"      [  1      1      1      1  ]
  "ocean"    [  0      3      0      0  ]

After SVD with rank k=2:

  Each document becomes a point in 2D "concept space."
  Each term becomes a point in the same 2D space.
  Documents about similar topics cluster together.
  Terms with similar meanings cluster together.

  "cat" and "dog" end up near each other (land pets).
  "fish" and "ocean" end up near each other (water concepts).
  Doc1 and Doc3 cluster if they share similar topics.
```

LSA captures corpus-level co-occurrence patterns: terms used in similar document contexts can receive similar latent representations, although the axes themselves may not have a single interpretable meaning. Word2Vec and GloVe are related through the broad distributional idea that context carries meaning, but they use different objectives and are not direct SVD implementations.

### SVD for noise reduction

Truncated SVD denoises well when the underlying signal is approximately low rank and the noise is comparatively unstructured. It is not universally true that signal occupies the top values and noise the rest: structured noise can have large singular values, and weak signal can occur in smaller ones. Choosing `k` therefore requires validation or a noise model, not merely looking for a visual gap.

**Clean signal singular values:**

| Component | Magnitude | Type |
|-----------|-----------|------|
| sigma_1 | Very large | Signal |
| sigma_2 | Large | Signal |
| sigma_3 | Medium | Signal |
| sigma_4 | Near zero | Negligible |
| sigma_5 | Near zero | Negligible |

**Noisy signal singular values (noise adds to all):**

| Component | Magnitude | Type |
|-----------|-----------|------|
| sigma_1 | Very large | Signal |
| sigma_2 | Large | Signal |
| sigma_3 | Medium | Signal |
| sigma_4 | Small | Noise |
| sigma_5 | Small | Noise |
| sigma_6 | Small | Noise |
| sigma_7 | Small | Noise |

```mermaid
graph TD
    A["All singular values"] --> B{"Clear gap?"}
    B -->|"Above gap"| C["Signal: keep these (top k)"]
    B -->|"Below gap"| D["Noise: discard these"]
    C --> E["Reconstruct with A_k to get denoised version"]
```

This is used in signal processing, scientific measurement, and data cleaning. Any time you have a matrix corrupted by additive noise, truncated SVD is a principled way to separate signal from noise.

### Pseudoinverse via SVD

The Moore-Penrose pseudoinverse `A+` generalizes matrix inversion to non-square and singular matrices. SVD exposes how to compute it, but numerical code must decide which very small singular values count as zero.

```text
If A = U * Sigma * V^T, then:

A+ = V * Sigma+ * U^T

where Sigma+ is formed by:
  1. Transpose Sigma (swap rows and columns)
  2. Replace each reliably non-zero diagonal entry sigma_i with 1/sigma_i
  3. Treat exact or numerically tiny values as zero

For A (m x n):      A+ is (n x m)
For Sigma (m x n):  Sigma+ is (n x m)
```

In floating-point arithmetic, a typical cutoff has the scale `tol = max(m,n) * eps * sigma_1`, although libraries expose their own `rcond` or tolerance rules. Inverting a tiny singular value amplifies noise by `1/sigma_i`, so the cutoff is part of the stability decision.

The pseudoinverse solves least-squares problems: `x = A+ b` minimizes `||Ax - b||_2`. If multiple minimizers exist, it selects the one with minimum Euclidean norm. Overdetermined systems can still have an exact solution, and underdetermined systems can have infinitely many; "more equations than unknowns" alone does not determine consistency.

```text
Overdetermined system (more equations than unknowns):

  [1  1]         [3]
  [2  1] x   =   [5]       No exact solution exists.
  [3  1]         [6]

  x_ls = A+ b = V * Sigma+ * U^T * b

  This gives the x that minimizes the sum of squared residuals.
  When A has full column rank, it agrees mathematically with
  (A^T A)^(-1) A^T b, but SVD avoids explicitly forming A^T A.
```

### Numerical stability advantages

Computing eigendecomposition of A^T A squares the singular values (eigenvalues of A^T A are sigma_i^2). This squares the condition number, amplifying numerical errors.

```text
Example:
  A has singular values [1000, 1, 0.001]
  Condition number of A: 1000 / 0.001 = 10^6

  A^T A has eigenvalues [10^6, 1, 10^{-6}]
  Condition number of A^T A: 10^6 / 10^{-6} = 10^{12}

  Direct methods see A's conditioning:       10^6
  Forming A^T A creates conditioning:        10^12
```

This illustrates severe loss of relative accuracy in the smallest singular directions; an exact count of "digits lost" depends on the algorithm, floating-point precision, and data. SVD does not make an ill-conditioned problem well-conditioned—it reveals the weak directions and lets you truncate or regularize them deliberately.

Modern SVD algorithms (Golub-Kahan bidiagonalization) work directly on A, never forming A^T A. This is why you should always prefer `np.linalg.svd(A)` over `np.linalg.eig(A.T @ A)`.

### Connection to PCA

PCA can be computed directly from the SVD of a centered data matrix. Centering is essential: without subtracting each feature mean, the leading direction can mostly describe the offset from the origin rather than variation around the mean.

```text
Given data matrix X (n_samples x n_features), centered (mean subtracted):

Covariance matrix: C = (1/(n-1)) * X^T X

PCA finds eigenvectors of C. But:

  X = U * Sigma * V^T    (SVD of X)

  X^T X = V * Sigma^2 * V^T

  C = (1/(n-1)) * V * Sigma^2 * V^T

So the principal axes (feature-space directions) are the right singular vectors V.
The explained variance for each component is sigma_i^2 / (n-1).

The PCA scores—the coordinates of samples in principal-component space—are
X V = U Sigma.
```

Thus SVD provides a numerically stable route to PCA without explicitly forming the covariance matrix. Implementations may choose among full, randomized, covariance-based, or other solvers depending on shape and requested components, so PCA is not universally executed by one fixed SVD algorithm.

```figure
svd-rank-reconstruction
```

## Build It

### Step 1: SVD from scratch using power iteration

The idea: to find the largest singular value and its vectors, use power iteration on A^T A (or A A^T). Then deflate the matrix and repeat for the next singular value.

This is a teaching implementation, not a robust general SVD. It uses NumPy for array operations, power iteration may converge slowly or ambiguously for equal or clustered singular values, forming `A.T @ A` worsens conditioning, and repeated deflation can lose orthogonality through rounding. Production libraries use stable bidiagonalization-based or specialized iterative algorithms.

```python
import numpy as np

def power_iteration(M, num_iters=100):
    n = M.shape[1]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iters):
        Mv = M @ v
        norm = np.linalg.norm(Mv)
        if norm == 0:
            return 0.0, v
        v = Mv / norm

    eigenvalue = v @ M @ v
    return eigenvalue, v

def svd_from_scratch(A, k=None):
    m, n = A.shape
    if k is None:
        k = min(m, n)

    sigmas = []
    us = []
    vs = []

    A_residual = A.copy().astype(float)

    for _ in range(k):
        AtA = A_residual.T @ A_residual
        eigenvalue, v = power_iteration(AtA, num_iters=200)

        if eigenvalue < 1e-10:
            break

        sigma = np.sqrt(eigenvalue)
        u = A_residual @ v / sigma

        sigmas.append(sigma)
        us.append(u)
        vs.append(v)

        A_residual = A_residual - sigma * np.outer(u, v)

    U = np.column_stack(us) if us else np.empty((m, 0))
    S = np.array(sigmas)
    V = np.column_stack(vs) if vs else np.empty((n, 0))

    return U, S, V
```

### Step 2: Test and compare with NumPy

```python
np.random.seed(42)
A = np.random.randn(5, 4)

U_ours, S_ours, V_ours = svd_from_scratch(A)
U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)

print("Our singular values:", np.round(S_ours, 4))
print("NumPy singular values:", np.round(S_np, 4))

A_reconstructed = U_ours @ np.diag(S_ours) @ V_ours.T
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.8f}")
```

### Step 3: Image compression demo

```python
def compress_image_svd(image_matrix, k):
    U, S, Vt = np.linalg.svd(image_matrix, full_matrices=False)
    compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    return compressed

np.random.seed(42)
rows, cols = 200, 300
image = np.random.randn(rows, cols)

for k in [1, 5, 10, 20, 50]:
    compressed = compress_image_svd(image, k)
    error = np.linalg.norm(image - compressed) / np.linalg.norm(image)
    original_size = rows * cols
    compressed_size = k * (rows + cols + 1)
    ratio = compressed_size / original_size
    print(f"k={k:>3d}  error={error:.4f}  storage={ratio:.1%}")
```

### Step 4: Noise reduction

```python
np.random.seed(42)
clean = np.outer(np.sin(np.linspace(0, 4*np.pi, 100)),
                 np.cos(np.linspace(0, 2*np.pi, 80)))
noise = 0.3 * np.random.randn(100, 80)
noisy = clean + noise

U, S, Vt = np.linalg.svd(noisy, full_matrices=False)
denoised = U[:, :5] @ np.diag(S[:5]) @ Vt[:5, :]

print(f"Noisy error:    {np.linalg.norm(noisy - clean):.4f}")
print(f"Denoised error: {np.linalg.norm(denoised - clean):.4f}")
print(f"Improvement:    {(1 - np.linalg.norm(denoised - clean) / np.linalg.norm(noisy - clean)):.1%}")
```

### Step 5: Pseudoinverse

```python
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
b = np.array([3, 5, 6], dtype=float)

U, S, Vt = np.linalg.svd(A, full_matrices=False)
rcond = np.finfo(float).eps * max(A.shape)
cutoff = rcond * S[0]
S_inv = np.diag([1.0 / s if s > cutoff else 0.0 for s in S])
A_pinv = Vt.T @ S_inv @ U.T

x_svd = A_pinv @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
x_pinv = np.linalg.pinv(A) @ b

print(f"SVD pseudoinverse solution:  {x_svd}")
print(f"np.linalg.lstsq solution:   {x_lstsq}")
print(f"np.linalg.pinv solution:    {x_pinv}")
```

## Use It

Full working demos are in `code/svd.py`. Run it to see SVD applied to image compression, recommendation systems, latent semantic analysis, and noise reduction.

```bash
python svd.py
```

The Julia version in `code/svd.jl` demonstrates the same concepts using Julia's native `svd()` function and `LinearAlgebra` package.

```bash
julia svd.jl
```

## Ship It

This lesson produces:
- `outputs/skill-svd.md` - a skill for knowing when and how to apply SVD in real projects

## Exercises

1. Implement an educational SVD without power iteration. Compute the eigendecomposition of `A^T A` to get `V` and the singular values, then compute `u_i = A v_i / sigma_i` only for singular values above a tolerance. Complete an orthonormal basis separately if you want the full `U`. Compare numerical accuracy with your power iteration version and NumPy, especially on an ill-conditioned matrix.

2. Load a real grayscale image (or convert one to grayscale). Compress it at ranks 1, 5, 10, 25, 50, 100. For each rank, compute the compression ratio and the relative error. Find the rank where the image becomes visually acceptable.

3. Build a tiny recommendation system. Create a 10x8 user-movie ratings matrix with some known entries. Fill missing entries with row means. Compute SVD and reconstruct a rank-3 approximation. Use the reconstructed matrix to predict the missing ratings. Verify that the predictions are reasonable.

4. Create a 100x50 document-term matrix with 3 synthetic topics. Each topic has 5 associated terms. Add noise. Apply SVD and verify that the top 3 singular values are much larger than the rest. Project documents into the 3D latent space and check that documents from the same topic cluster together.

5. Generate a clean low-rank matrix (rank 3, size 50x40) and add Gaussian noise at different levels (sigma = 0.1, 0.5, 1.0, 2.0). For each noise level, find the optimal truncation rank by sweeping k from 1 to 40 and measuring reconstruction error against the clean matrix. Plot how the optimal k changes with noise level.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| SVD | "Factor any matrix" | Decompose A into U Sigma V^T where U and V are orthogonal and Sigma is diagonal with non-negative entries. Works for any matrix of any shape. |
| Singular value | "How important this component is" | The i-th diagonal entry of Sigma. Measures how much the matrix stretches along the i-th principal direction. Always non-negative, sorted in decreasing order. |
| Left singular vector | "Output direction" | A column of U. The direction in output space that the i-th right singular vector maps to (after scaling by sigma_i). |
| Right singular vector | "Input direction" | A column of V. The direction in input space that the matrix maps to the i-th left singular vector (after scaling by sigma_i). |
| Truncated SVD | "Low-rank approximation" | Keep only the top k singular values and their vectors. Produces a best rank-at-most-k approximation in spectral and Frobenius norm (Eckart-Young-Mirsky theorem). |
| Rank | "True dimensionality" | The number of non-zero singular values. Tells you how many independent directions the matrix actually uses. |
| Pseudoinverse | "Generalized inverse" | `V Sigma+ U^T`. Inverts singular values above a numerical tolerance and leaves the rest at zero. Returns the minimum-norm least-squares solution. |
| Condition number | "How sensitive to errors" | For a full-rank matrix, `sigma_max / sigma_min`; with an exact zero singular value it is infinite. A large condition number signals sensitivity in solving or inversion, not necessarily that every forward multiplication produces a wild output. |
| Latent factor | "Hidden variable" | A dimension in the low-rank space discovered by SVD. In recommendations, a latent factor might correspond to genre preference. In NLP, it might correspond to a topic. |
| Frobenius norm | "Total matrix size" | Square root of the sum of squared entries. Equals the square root of the sum of squared singular values. Used to measure approximation error. |
| Eckart-Young-Mirsky theorem | "SVD gives the best compression" | For target rank k, truncated SVD minimizes spectral- and Frobenius-norm error over matrices of rank at most k; ties can make the optimizer non-unique. |
| Power iteration | "Find the biggest eigenvector" | Repeatedly multiply a random vector by the matrix and normalize. Converges to the eigenvector with the largest eigenvalue. The building block of many SVD algorithms. |

## Further Reading

- [Gilbert Strang: Linear Algebra and Its Applications, Chapter 7](https://math.mit.edu/~gs/linearalgebra/) - thorough treatment of SVD with applications
- [3Blue1Brown: But what is the SVD?](https://www.youtube.com/watch?v=vSczTbgc8Rc) - geometric intuition for SVD
- [We Recommend a Singular Value Decomposition](https://www.ams.org/publicoutreach/feature-column/fcarc-svd) - accessible overview from the American Mathematical Society
- [Netflix Prize and Matrix Factorization](https://sifter.org/~simon/journal/20061211.html) - Simon Funk's original blog post on SVD for recommendations
- [Latent Semantic Analysis](https://en.wikipedia.org/wiki/Latent_semantic_analysis) - the original NLP application of SVD
- [Numerical Linear Algebra by Trefethen and Bau](https://people.maths.ox.ac.uk/trefethen/text.html) - the gold standard for understanding SVD algorithms and their numerical properties
