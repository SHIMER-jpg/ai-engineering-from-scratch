# Linear Systems

> Solving Ax = b is the oldest problem in mathematics that still runs your neural network.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors & Matrices), 03 (Matrix Transformations)
**Time:** ~120 minutes

## Learning Objectives

- Solve Ax = b using Gaussian elimination with partial pivoting and back substitution
- Factor matrices with LU, QR, and Cholesky decompositions and explain when each is appropriate
- Derive the normal equations for least squares and connect them to linear and ridge regression
- Diagnose ill-conditioned systems using the condition number and apply regularization to stabilize them

## The Problem

Closed-form linear regression and least-squares fitting reduce to linear systems; iterative training methods seek the same optimum without necessarily forming or directly solving the normal equations. A neural layer computing `y = Wx + b` applies a linear map but does not, by itself, solve for an unknown. Regularization changes the system being optimized. Exact Gaussian-process inference factors a kernel matrix, and Mahalanobis distance is best computed by solving with a covariance matrix rather than explicitly inverting it.

The equation Ax = b appears everywhere. A is a matrix of known coefficients. b is a vector of known outputs. x is the vector of unknowns you want to find. In linear regression, A is your data matrix, b is your target vector, and x is the weight vector. The entire model reduces to: find x such that Ax is as close to b as possible.

This lesson builds the main direct and iterative methods for this setting from scratch. You will understand why some methods are fast and others are stable, why some work only for square systems and others handle overdetermined ones, and how the condition number bounds the sensitivity of an answer to perturbations.

## The Concept

### What Ax = b means geometrically

A system of linear equations has two complementary geometric interpretations. In the **row picture**, each equation defines a hyperplane in the space of unknowns, and a solution is a point shared by every hyperplane. In the **column picture**, the matrix maps an input vector `x` to an output vector `b`; solving asks which input lands on `b`.

```text
2x + y = 5          Two lines in 2D.
x - y  = 1          They intersect at x=2, y=1.
```

```mermaid
graph LR
    A["2x + y = 5"] --- S["Solution: (2, 1)"]
    B["x - y = 1"] --- S
```

Three things can happen:

```mermaid
graph TD
    subgraph "One Solution"
        A1["Lines intersect at a single point"]
    end
    subgraph "No Solution"
        A2["Lines are parallel — no intersection"]
    end
    subgraph "Infinite Solutions"
        A3["Lines are identical — every point is a solution"]
    end
```

For a **square** matrix, one solution for every `b` is equivalent to `A` being invertible. More generally, the possibilities depend on both the null space and whether `b` lies in the column space of `A`:

- If `b` is in the column space and the null space contains only zero, the solution is unique.
- If `b` is outside the column space, the system is inconsistent and has no exact solution.
- If `b` is in the column space and the null space contains a nonzero vector, there are infinitely many solutions: adding any null-space vector leaves `Ax` unchanged.

Having more equations than unknowns makes an exact solution less likely, not impossible. In ML, noisy targets usually place `b` outside the column space, so least squares finds the closest attainable output.

### Column picture vs row picture

There are two ways to read Ax = b.

**Row picture.** Each row of A defines one equation. Each equation is a hyperplane. The solution is where they all intersect.

**Column picture.** Each column of A is a vector. The question becomes: what linear combination of the columns of A produces b?

```text
A = | 2  1 |    b = | 5 |
    | 1 -1 |        | 1 |

Row picture: solve 2x + y = 5 and x - y = 1 simultaneously.

Column picture: find x1, x2 such that:
  x1 * [2, 1] + x2 * [1, -1] = [5, 1]
  2 * [2, 1] + 1 * [1, -1] = [4+1, 2-1] = [5, 1]   check.
```

The column space is the set of every output `Ax` that the matrix can produce. If `b` lies in it, the system has an exact solution. If not, least squares chooses `x` so that `Ax` is the orthogonal projection of `b` onto the column space. It is the projected vector `Ax`, not necessarily `x` itself, that is unique when columns are dependent.

### Gaussian elimination

Gaussian elimination transforms Ax = b into an upper triangular system Ux = c that you solve by back substitution. It is the most direct method.

The algorithm:

```text
1. For each column k (the pivot column):
   a. Find the largest entry in column k at or below row k (partial pivoting).
   b. Swap that row with row k.
   c. For each row i below k:
      - Compute multiplier m = A[i][k] / A[k][k]
      - Subtract m times row k from row i.
2. Back substitute: solve from the last equation upward.
```

Example:

The arithmetic below shows the row operations without pivoting. A partial-pivoting implementation would first swap the first two rows because `4` is the largest-magnitude candidate in column 1; the exact solution is unchanged, but the numerical path is safer.

```text
Original:
| 2  1  1 | 8 |       R2 = R2 - (2)R1     | 2  1   1 |  8 |
| 4  3  3 |20 |  -->  R3 = R3 - (1)R1 --> | 0  1   1 |  4 |
| 2  3  1 |12 |                            | 0  2   0 |  4 |

                       R3 = R3 - (2)R2     | 2  1   1 |  8 |
                                       --> | 0  1   1 |  4 |
                                           | 0  0  -2 | -4 |

Back substitute:
  -2 * x3 = -4    -->  x3 = 2
  x2 + 2  = 4     -->  x2 = 2
  2*x1 + 2 + 2 = 8 --> x1 = 2
```

Gaussian elimination for a dense `n x n` matrix costs on the order of `n^3` operations. A `1000 x 1000` solve therefore takes hundreds of millions of arithmetic operations, depending on what is counted. For multiple right-hand sides with the same `A`, save the factorization instead of repeating elimination.

### Partial pivoting: why it matters

Without pivoting, Gaussian elimination can fail or produce garbage. If a pivot element is zero, you divide by zero. If it is small, you amplify rounding errors.

```text
Bad pivot:                       With partial pivoting:
| 0.001  1 | 1.001 |            Swap rows first:
| 1      1 | 2     |            | 1      1 | 2     |
                                 | 0.001  1 | 1.001 |
m = 1/0.001 = 1000              m = 0.001/1 = 0.001
R2 = R2 - 1000*R1               R2 = R2 - 0.001*R1
| 0.001  1     | 1.001   |      | 1      1     | 2     |
| 0     -999   | -999.0  |      | 0      0.999 | 0.999 |

x2 = 1.000 (correct)            x2 = 1.000 (correct)
x1 = (1.001 - 1)/0.001          x1 = (2 - 1)/1 = 1.000 (correct)
   = 0.001/0.001 = 1.000        Stable because the multiplier is small.
```

In floating-point arithmetic, the unpivoted version can lose significant digits. Partial pivoting selects the largest-magnitude candidate **in the current column**, keeping each elimination multiplier at most one. This is highly reliable in practice, but it is not an absolute stability guarantee: rare matrices exhibit large growth, and badly scaled or ill-conditioned systems may still require scaling, complete pivoting, or a different factorization. Pivoting stabilizes the algorithm; it cannot repair an inherently sensitive problem.

### LU decomposition

LU decomposition factors A into a lower triangular matrix L and an upper triangular matrix U: A = LU. The L matrix stores the multipliers from Gaussian elimination. The U matrix is the result of elimination.

```text
A = L @ U

| 2  1  1 |   | 1  0  0 |   | 2  1   1 |
| 4  3  3 | = | 2  1  0 | @ | 0  1   1 |
| 2  3  1 |   | 1  2  1 |   | 0  0  -2 |
```

Why factor instead of just eliminating? Because once you have L and U, solving Ax = b for any new b costs only O(n^2):

```text
Ax = b
LUx = b
Let y = Ux:
  Ly = b    (forward substitution, O(n^2))
  Ux = y    (back substitution, O(n^2))
```

The `O(n^3)` cost is paid once during factorization. Every subsequent dense triangular solve is `O(n^2)`. For many right-hand sides, this replaces repeated cubic factorizations with one factorization plus inexpensive quadratic solves; the exact speedup depends on both matrix size and number of right-hand sides.

With partial pivoting, the correct factorization is `PA = LU`, where `P` records row swaps. Consequently, solving `Ax = b` means solving `Ly = Pb` followed by `Ux = y`; omitting `P` solves a different system.

### QR decomposition

QR decomposition factors `A` into a matrix `Q` with orthonormal columns and an upper triangular (or upper trapezoidal) matrix `R`: `A = QR`.

A square orthogonal matrix has `Q^T Q = QQ^T = I` and preserves lengths and angles. A reduced rectangular `Q` has orthonormal columns and preserves lengths when mapping coefficient vectors into its column space, but it is not an orthogonal matrix in the square-matrix sense.

```text
A = Q @ R

Q has orthonormal columns: Q^T Q = I
R is upper triangular

For a square nonsingular system:
  QRx = b
  Rx = Q^T b    (just multiply by Q^T, no inversion needed)
  Back substitute to get x.
```

For a tall `m x n` matrix with `m >= n`, reduced QR has `Q` of shape `m x n` and `R` of shape `n x n`; `Q^T Q = I_n`, but generally `QQ^T != I_m`. If `A` has full column rank, the least-squares solution satisfies `Rx = Q^T b`. QR avoids forming `A^T A` and is therefore much safer than the normal equations.

Gram-Schmidt explains the geometry by building `Q` column by column:

```text
Given columns a1, a2, ... of A:

q1 = a1 / ||a1||

q2 = a2 - (a2 . q1) * q1        (subtract projection onto q1)
q2 = q2 / ||q2||                (normalize)

q3 = a3 - (a3 . q1) * q1 - (a3 . q2) * q2
q3 = q3 / ||q3||

R[i][j] = qi . aj    for i <= j
```

Each step removes the component along all previous q vectors, leaving only the new orthogonal direction.

This formula is **classical Gram-Schmidt**, which can lose orthogonality when columns are nearly dependent. Modified Gram-Schmidt is better, while production QR routines usually use Householder reflections for stronger numerical stability.

### Cholesky decomposition

When A is symmetric (A = A^T) and positive definite (all eigenvalues positive), you can factor it as A = L L^T where L is lower triangular. This is the Cholesky decomposition.

```text
A = L @ L^T

| 4  2 |   | 2  0 |   | 2  1 |
| 2  5 | = | 1  2 | @ | 0  2 |

L[i][i] = sqrt(A[i][i] - sum(L[i][k]^2 for k < i))
L[i][j] = (A[i][j] - sum(L[i][k]*L[j][k] for k < j)) / L[j][j]    for i > j
```

Cholesky uses about half the leading-order arithmetic of dense LU and stores only one triangular factor. It succeeds only when the matrix is symmetric positive definite (SPD), meaning `z^T A z > 0` for every nonzero vector `z`:

- Covariance matrices are symmetric positive semidefinite; they may be singular. Adding a positive diagonal term can make them positive definite.
- Kernel Gram matrices are positive semidefinite and become positive definite only under additional conditions; Gaussian-process implementations commonly add diagonal noise or jitter.
- The Hessian of a twice-differentiable convex function is positive semidefinite. Strict positive definiteness requires stronger curvature assumptions.
- A^T A is always symmetric positive semi-definite.

In Gaussian processes, you factor the kernel matrix K with Cholesky, then solve K alpha = y to get the predictive mean. The Cholesky factor also gives you the log-determinant for the marginal likelihood: log det(K) = 2 * sum(log(diag(L))).

### Least squares: when Ax = b has no exact solution

If `A` is `m x n` with `m > n`, the system is overdetermined. An exact solution can exist, but noisy data usually make it inconsistent. Least squares works in either case by minimizing the squared residual:

```text
minimize ||Ax - b||^2

This is the sum of squared residuals:
  sum((A[i,:] @ x - b[i])^2 for i in range(m))
```

The minimizer satisfies the normal equations:

```text
A^T A x = A^T b
```

Geometrically, the residual `r = b - Ax` is perpendicular to every column of `A`, so `A^T r = 0`; rearranging gives the normal equations. The minimizer `x` is unique only when `A` has full column rank. Otherwise many coefficient vectors can produce the same closest point.

Derivation: expand ||Ax - b||^2 = (Ax - b)^T (Ax - b) = x^T A^T A x - 2 x^T A^T b + b^T b. Take the gradient with respect to x, set it to zero: 2 A^T A x - 2 A^T b = 0.

```text
Original system (overdetermined, 4 equations, 2 unknowns):
| 1  1 |         | 3 |
| 1  2 | x     = | 5 |       No exact x satisfies all 4 equations.
| 1  3 |         | 6 |
| 1  4 |         | 8 |

Normal equations:
A^T A = | 4  10 |    A^T b = | 22 |
        | 10 30 |            | 63 |

Solve: x = [1.5, 1.6]

This is linear regression. x[0] is the intercept, x[1] is the slope.
```

### Normal equations = linear regression

The connection is exact. In linear regression, your data matrix X has one row per sample and one column per feature. Your target vector y has one entry per sample. The weight vector w satisfies:

```text
X^T X w = X^T y
w = (X^T X)^(-1) X^T y
```

The inverse formula is valid only when `X` has full column rank, and software should solve the system rather than explicitly construct an inverse. Production linear-regression routines generally use a QR-, SVD-, or least-squares solver instead of forming the inverse shown here.

Add a regularization term lambda * I to the matrix and you get ridge regression:

```text
(X^T X + lambda * I) w = X^T y
w = (X^T X + lambda * I)^(-1) X^T y
```

For `lambda > 0`, regularizing every coefficient makes `X^T X + lambda I` symmetric positive definite, so Cholesky applies even if `X` is rank deficient. It improves conditioning and shrinks weights, which can reduce variance. In practice, an intercept is often excluded from the penalty; the resulting penalty matrix is not simply `lambda I`.

### Pseudoinverse (Moore-Penrose)

The pseudoinverse A+ generalizes matrix inversion to non-square and singular matrices. For any matrix A:

```text
x = A+ b

where A+ = V Sigma+ U^T    (computed via SVD)
```

Sigma+ is formed by taking the reciprocal of each nonzero singular value and transposing the result. If A = U Sigma V^T, then A+ = V Sigma+ U^T.

```text
A = U Sigma V^T        (SVD)

Sigma = | 5  0 |       Sigma+ = | 1/5  0  0 |
        | 0  2 |                | 0  1/2  0 |
        | 0  0 |

A+ = V Sigma+ U^T
```

The pseudoinverse gives the unique minimum-Euclidean-norm vector among all least-squares minimizers. If the system has:
- One solution: A+ b gives it.
- No solution: A+ b gives the least-squares solution.
- Infinite solutions: A+ b gives the one with the smallest ||x||.

`np.linalg.pinv` computes the pseudoinverse from an SVD and discards singular values below a tolerance. `np.linalg.lstsq` delegates to a LAPACK least-squares driver; its exact numerical route is an implementation detail, so use its documented rank and cutoff behavior rather than assuming a literal inverse.

### Condition number

The condition number measures worst-case sensitivity to small relative perturbations. It depends on the chosen norm. In the matrix 2-norm, for a nonsingular square matrix:

```text
kappa(A) = ||A|| * ||A^(-1)|| = sigma_max / sigma_min
```

where sigma_max and sigma_min are the largest and smallest singular values.

```text
Well-conditioned (kappa ~ 1):        Ill-conditioned (kappa ~ 10^15):
Small change in b -->                Some small changes in b -->
small change in x                    potentially huge change in x

| 2  0 |   kappa = 2/1 = 2          | 1   1          |   kappa ~ 10^15
| 0  1 |   modest sensitivity       | 1   1+10^(-15) |   answer may be unreliable
```

For rectangular full-rank matrices, the 2-norm condition number is still `sigma_max / sigma_min`; it is infinite when the relevant smallest singular value is zero. A condition number near `10^k` means that **in the worst case** up to roughly `k` decimal digits may be lost. There is no universal threshold such as `kappa < 100`: acceptable sensitivity depends on data uncertainty, scaling, algorithm, precision, and required accuracy.

In ML, ill-conditioning often happens when feature columns are nearly collinear or badly scaled. Forming the normal equations squares the 2-norm condition number: `kappa_2(X^T X) = kappa_2(X)^2` for full-column-rank `X`. Ridge changes the eigenvalues of `X^T X` from `sigma_i^2` to `sigma_i^2 + lambda`, so its condition number becomes `(sigma_max^2 + lambda) / (sigma_min^2 + lambda)` when every coefficient is penalized.

### Iterative methods: conjugate gradient

For very large sparse systems (millions of unknowns), direct methods like LU or Cholesky are too expensive. Iterative methods approximate the solution by improving a guess over many iterations.

Conjugate gradient (CG) solves Ax = b when A is symmetric positive definite. It finds the exact solution in at most n iterations (in exact arithmetic), but typically converges much faster if the eigenvalues of A are clustered.

```text
Algorithm sketch:
  x0 = initial guess (often zero)
  r0 = b - A x0           (residual)
  p0 = r0                 (search direction)

  For k = 0, 1, 2, ...:
    alpha = (rk . rk) / (pk . A pk)
    x_{k+1} = xk + alpha * pk
    r_{k+1} = rk - alpha * A pk
    beta = (r_{k+1} . r_{k+1}) / (rk . rk)
    p_{k+1} = r_{k+1} + beta * pk
    if ||r_{k+1}|| < tolerance: stop
```

CG requires `A` itself to be SPD; symmetry alone is not enough. In floating-point arithmetic it may take more than `n` iterations or stagnate, so implementations stop by a relative residual criterion and commonly use a preconditioner. CG is used in:
- Large-scale optimization (Newton-CG method)
- Solving PDE discretizations
- Kernel methods where the kernel matrix is too large to factor
- Preconditioning for other iterative solvers

The convergence rate depends on the condition number. Better conditioned systems converge faster, which is another reason regularization helps.

### The full picture: which method when

| Method | Requirements | Cost | Use case |
|--------|-------------|------|----------|
| Gaussian elimination | Square `A`; detects singular/inconsistent cases if implemented fully | `O(n^3)` | One-off dense square solve |
| LU decomposition | Square `A`; pivoted LU for general dense matrices | `O(n^3)` factor + `O(n^2)` per right-hand side | Repeated dense solves with the same `A` |
| QR decomposition | Usually `m >= n`; full-column-rank triangular solve | `O(mn^2)` | Stable full-rank least squares without forming `A^T A` |
| Cholesky | Symmetric positive definite A | O(n^3/3) | Covariance matrices, Gaussian processes, ridge regression |
| Normal equations | `m >= n`, preferably well-conditioned and full column rank | `O(mn^2 + n^3)` | Small, well-conditioned least squares; condition number is squared |
| SVD / pseudoinverse | Any `A` | About `O(mn min(m,n))` | Rank-deficient systems, diagnostics, minimum-norm solutions |
| Conjugate gradient | SPD `A`, most useful when sparse or matrix-free | `O(k * nnz(A))` for sparse `A` | Large SPD systems, where `k` is the iteration count |

### Connection to ML

Every method in this lesson appears in production ML:

**Linear regression.** The least-squares optimum satisfies `X^T X w = X^T y`, but robust implementations usually solve the original least-squares problem with QR or SVD. Cholesky on the normal equations can be efficient for small, well-conditioned, full-column-rank problems; SVD is appropriate when rank may be deficient.

**Ridge regression.** When every coefficient is penalized, it adds `lambda I` to `X^T X`. For `lambda > 0`, the resulting matrix is SPD and can be solved by Cholesky. If an intercept is left unpenalized, check the resulting system rather than assuming the same formula.

**Gaussian processes.** The predictive mean requires solving K alpha = y where K is the kernel matrix. Cholesky factorization of K is the standard approach. The log marginal likelihood uses log det(K) = 2 sum(log(diag(L))).

**Neural network initialization.** Orthogonal initialization can use QR decomposition to create a matrix with orthonormal rows or columns, depending on its shape. It helps preserve signal scale at initialization, though nonlinearities and later training still affect signal propagation.

**Preconditioning.** CG requires an SPD preconditioner; incomplete Cholesky is a common choice. Incomplete LU is widely used with other Krylov solvers, but a generic ILU factorization does not automatically satisfy CG's symmetry and definiteness requirements.

**Feature engineering.** The singular values or condition number of `X` reveal near-collinearity without the extra squaring caused by `X^T X`. If conditioning is poor, rescale features, remove redundant directions, use a rank-revealing solver, or regularize.

```figure
linear-system-conditioning
```

## Build It

### Step 1: Gaussian elimination with partial pivoting

```python
import numpy as np

def gaussian_elimination(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for k in range(n):
        max_row = k + np.argmax(np.abs(Ab[k:, k]))
        Ab[[k, max_row]] = Ab[[max_row, k]]

        if abs(Ab[k, k]) < 1e-12:
            raise ValueError(f"Matrix is singular or nearly singular at pivot {k}")

        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - Ab[i, i+1:n] @ x[i+1:n]) / Ab[i, i]

    return x
```

### Step 2: LU decomposition

```python
def lu_decompose(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    P = np.eye(n)

    for k in range(n):
        max_row = k + np.argmax(np.abs(U[k:, k]))
        if max_row != k:
            U[[k, max_row]] = U[[max_row, k]]
            P[[k, max_row]] = P[[max_row, k]]
            if k > 0:
                L[[k, max_row], :k] = L[[max_row, k], :k]

        if abs(U[k, k]) < 1e-12:
            raise ValueError(f"Matrix is singular or nearly singular at pivot {k}")

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    return P, L, U

def lu_solve(P, L, U, b):
    n = len(b)
    Pb = P @ b.astype(float)

    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x
```

### Step 3: Cholesky decomposition

```python
def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)

    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("Matrix is not positive definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]

    return L
```

### Step 4: Least squares via normal equations

```python
def least_squares_normal(A, b):
    AtA = A.T @ A
    Atb = A.T @ b
    return gaussian_elimination(AtA, Atb)

def ridge_regression(A, b, lam):
    n = A.shape[1]
    AtA = A.T @ A + lam * np.eye(n)
    Atb = A.T @ b
    L = cholesky(AtA)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (Atb[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L.T[i, i+1:] @ x[i+1:]) / L.T[i, i]
    return x
```

### Step 5: Condition number

```python
def condition_number(A):
    U, S, Vt = np.linalg.svd(A)
    return np.inf if S[-1] == 0 else S[0] / S[-1]
```

## Use It

Putting the pieces together for linear regression and ridge regression on real data:

```python
np.random.seed(42)
X_raw = np.random.randn(100, 3)
w_true = np.array([2.0, -1.0, 0.5])
y = X_raw @ w_true + np.random.randn(100) * 0.1

X = np.column_stack([np.ones(100), X_raw])

w_ols = least_squares_normal(X, y)
print(f"OLS weights (ours):    {w_ols}")

w_np = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"OLS weights (numpy):   {w_np}")
print(f"Max difference: {np.max(np.abs(w_ols - w_np)):.2e}")

w_ridge = ridge_regression(X, y, lam=1.0)
print(f"Ridge weights (ours):  {w_ridge}")

# NumPy production equivalent: solve the regularized SPD system directly.
penalty = np.eye(X.shape[1])
w_ridge_np = np.linalg.solve(X.T @ X + penalty, X.T @ y)
print(f"Ridge weights (NumPy): {w_ridge_np}")
```

## Ship It

This lesson produces:
- `code/linear_systems.py` containing from-scratch implementations of Gaussian elimination, LU decomposition, Cholesky decomposition, least squares, and ridge regression
- A working demonstration that the from-scratch solvers agree with NumPy's production linear-algebra routines

## Exercises

1. Solve the system `[[1,2,3],[4,5,6],[7,8,10]] x = [6, 15, 27]` using your Gaussian elimination, your LU solver, and `np.linalg.solve`. Verify all three give the same answer within floating-point tolerance.

2. Generate a 50x5 random matrix X and target y = X @ w_true + noise. Solve for w using normal equations, QR (via `np.linalg.qr`), SVD (via `np.linalg.svd`), and `np.linalg.lstsq`. Compare all four solutions. Measure the condition number of X^T X and explain how it affects which method you trust.

3. Create a nearly singular matrix by making two columns almost identical (e.g., column 2 = column 1 + 1e-10 * noise). Compute its condition number. Solve Ax = b with and without regularization (add 0.01 * I). Compare the solutions and residuals. Explain why regularization helps.

4. Implement the conjugate gradient algorithm for a 100x100 random symmetric positive definite matrix. Count how many iterations it takes to converge to tolerance 1e-8. Compare with the theoretical maximum of n iterations.

5. Time your Cholesky solver vs your LU solver vs `np.linalg.solve` on symmetric positive definite matrices of size 10, 50, 200, 500. Plot the results. Compare the wall-clock timings with the theoretical fact that Cholesky uses about half the leading-order arithmetic of LU; Python overhead and optimized library kernels need not produce a 2x timing ratio.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Linear system | "Solve for x" | A set of linear equations Ax = b. Finding x means finding the input that produces output b under transformation A. |
| Gaussian elimination | "Row reduce" | Systematically zero out entries below the diagonal using row operations, producing an upper triangular system solvable by back substitution. O(n^3). |
| Partial pivoting | "Swap rows for stability" | Before eliminating in column k, swap the row with the largest absolute candidate in that column into the pivot position. Usually controls multiplier growth, but cannot fix ill-conditioning. |
| LU decomposition | "Factor into triangles" | With pivoting, write `PA = LU`: `P` records row swaps, `L` stores multipliers, and `U` is upper triangular. Amortizes the `O(n^3)` factorization over multiple solves. |
| QR decomposition | "Orthogonal factorization" | Write A = QR where Q has orthonormal columns and R is upper triangular. More stable than LU for least squares. |
| Cholesky decomposition | "Square root of a matrix" | For SPD `A`, write `A = LL^T`. It uses about half the leading-order arithmetic of LU. Covariance and kernel matrices may need diagonal noise to become positive definite. |
| Least squares | "Best fit when exact is impossible" | Minimize `||Ax - b||^2`. Geometrically, `Ax` is the projection of `b` onto the column space; the method also applies when an exact solution exists. |
| Normal equations | "The calculus shortcut" | `A^T A x = A^T b` follows by setting the least-squares gradient to zero. Forming it squares the condition number, so QR or SVD is often safer. |
| Pseudoinverse | "Inversion for non-square matrices" | A+ = V Sigma+ U^T via SVD. Gives the minimum-norm least-squares solution for any matrix, square or rectangular, singular or not. |
| Condition number | "How trustworthy is this answer" | In the 2-norm, `kappa = sigma_max / sigma_min`. It bounds worst-case relative sensitivity; digit loss is a worst-case estimate, not a guarantee. |
| Ridge regression | "Regularized least squares" | Solve `(X^T X + lambda I)w = X^T y` when all coefficients are penalized. This improves conditioning and shrinks weights, which can reduce overfitting. |
| Conjugate gradient | "Iterative Ax=b for big matrices" | An iterative solver for SPD systems. It converges in at most `n` steps only in exact arithmetic; finite precision, tolerance, conditioning, and preconditioning govern practical behavior. |
| Overdetermined system | "More data than parameters" | `m > n` in an `m`-by-`n` system. An exact solution may exist, but noisy systems are often inconsistent, so least squares finds the best approximation. |
| Back substitution | "Solve from the bottom up" | Given an upper triangular system, solve the last equation first, then substitute backward. O(n^2). |
| Forward substitution | "Solve from the top down" | Given a lower triangular system, solve the first equation first, then substitute forward. O(n^2). Used in the L step of LU solves. |

## Further Reading

- [MIT 18.06: Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang) -- the definitive course on linear systems and matrix factorizations
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) (Trefethen & Bau) -- the standard reference for understanding numerical stability, conditioning, and why algorithms fail
- [Matrix Computations](https://www.cs.cornell.edu/cv/GolubVanLoan4/golubandvanloan.htm) (Golub & Van Loan) -- the encyclopedic reference for every matrix algorithm
- [3Blue1Brown: Inverse Matrices](https://www.3blue1brown.com/lessons/inverse-matrices) -- visual intuition for what solving Ax = b means geometrically
