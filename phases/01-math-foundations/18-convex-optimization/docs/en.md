# Convex Optimization

> Convex problems have one valley. Neural networks have millions. Knowing the difference matters.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 04 (Calculus for ML), 08 (Optimization)
**Time:** ~90 minutes

## Learning Objectives

- Test whether a function is convex using the definition, second derivative, and Hessian criteria
- Implement Newton's method and compare its quadratic convergence against gradient descent
- Solve constrained optimization problems using Lagrange multipliers and interpret KKT conditions
- Explain why neural network loss landscapes are non-convex yet SGD still finds good solutions

## The Problem

Lesson 08 taught you gradient descent, momentum, and Adam. Those optimizers can be applied to many surfaces, but non-convex problems do not inherit the global guarantees developed in this lesson. An iterate can enter a poor basin, linger near a saddle or plateau, or fail to converge if its step sizes are unsuitable. First-order stochastic methods remain practical workhorses because global optimization and full second-order methods are generally infeasible at neural-network scale.

But many problems in machine learning are convex *with respect to their trainable parameters*: ordinary linear and logistic regression, common SVM formulations, LASSO, and ridge regression. For these, something stronger exists: every local minimum is global. That property does not mean every optimizer automatically converges, nor that the minimizer is unique; convergence still depends on the algorithm, step sizes, smoothness, and whether the objective has flat directions.

Understanding convexity does three things. First, it tells you when your problem is easy (convex) versus hard (non-convex). Second, it gives you faster tools like Newton's method for convex problems. Third, it explains concepts that appear throughout ML: regularization as a constraint, duality in SVMs, and why deep learning works despite violating every nice property convexity gives you.

## The Concept

### Convex sets

A set S is convex if for any two points in S, the line segment between them also lies entirely in S.

The expression `t*x + (1-t)*y` is a **convex combination** of `x` and `y`: the non-negative weights `t` and `1-t` add to 1, so as `t` moves from 0 to 1 the point travels along the segment from `y` to `x`. More generally, a convex combination is `sum(a_i*x_i)` with every `a_i >= 0` and `sum(a_i) = 1`.

| Convex sets | Not convex |
|---|---|
| **Rectangle**: any two points inside can be connected by a line segment that stays inside | **Star/crescent shape**: a line between two interior points can pass outside the set |
| **Triangle**: same property holds for all interior points | **Donut/annulus**: the hole means some line segments leave the set |
| The line segment between any two points stays within the set | The line segment between some pairs of points exits the set |

Formal test: for any points x, y in S and any t in [0, 1], the point tx + (1-t)y is also in S.

Examples of convex sets:
- A line, a plane, all of R^n
- A ball (circle, sphere, hypersphere)
- A halfspace: {x : a^T x <= b}
- The intersection of any number of convex sets

Examples of non-convex sets:
- A donut (annulus)
- The union of two disjoint circles
- Any set with a "dent" or "hole"

### Convex functions

A function f is convex if its domain is a convex set and for any two points x, y in its domain and any t in [0, 1]:

```text
f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y)
```

Geometrically: the line segment between any two points on the graph lies above or on the graph.

| Property | Convex function | Non-convex function |
|---|---|---|
| **Line segment test** | The line between any two points on the graph lies **above or on** the curve | The line between some points on the graph dips **below** the curve |
| **Shape** | Single bowl/valley curving upward | Multiple peaks and valleys with mixed curvature |
| **Local minima** | Every local minimum is the global minimum | Multiple local minima may exist at different heights |

Common convex functions:
- f(x) = x^2 (parabola)
- f(x) = |x| (absolute value)
- f(x) = e^x (exponential)
- f(x) = max(0, x) (ReLU, though piecewise linear)
- f(x) = -log(x) for x > 0 (negative log)
- Any linear function f(x) = a^T x + b (both convex and concave)

### Testing for convexity

Three practical tests, from easiest to most rigorous.

**Test 1: Second derivative test (1D).** If `f` is twice differentiable on an interval and `f''(x) >= 0` throughout that interval, then `f` is convex there. For a twice-differentiable convex function, the same condition is also necessary.

- f(x) = x^2: f''(x) = 2 >= 0. Convex.
- f(x) = x^3: f''(x) = 6x. Negative for x < 0. Not convex.
- f(x) = e^x: f''(x) = e^x > 0. Convex.

**Test 2: Hessian test (multivariate).** If `f` is twice differentiable on an open convex domain, then `f` is convex exactly when its Hessian `H(x)` is positive semidefinite at every point in that domain. Checking one point only describes local curvature; it does not prove global convexity. For nonsmooth functions such as `abs(x)` or ReLU, use the definition or first-order/subgradient tests instead.

**Test 3: Definition test.** Check the inequality f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y) directly. Useful for functions where derivatives are hard to compute.

### Why convexity matters

The central theorem of convex optimization:

**For a convex function, every local minimum is a global minimum.**

This rules out a bad local minimum. It does **not** say every downhill method converges: gradient descent still needs appropriate step sizes and regularity assumptions. A convex function may also have a flat set of global minimizers. A **strictly** convex objective has at most one minimizer; strong convexity gives an even stronger curvature bound and useful convergence rates.

```mermaid
graph LR
    subgraph "Convex: ONE answer"
        direction TB
        C1["Every local minimum is global"] --> C2["Suitable algorithms can have global guarantees"]
    end
    subgraph "Non-convex: MANY traps"
        direction TB
        N1["Loss surface has multiple valleys and peaks"] --> N2["Gradient descent may get stuck in a local minimum"]
        N2 --> N3["Global minimum might be missed"]
    end
```

Consequences:
- No need for random restarts
- Convergence rates can be proved under explicit smoothness and step-size assumptions
- Convergence proofs are possible (rate depends on function properties)
- The solution is unique only under stricter conditions, such as strict or strong convexity

### Convex vs non-convex in ML

| Problem | Convex? | Why |
|---------|---------|-----|
| Linear regression (MSE) | Yes | Loss is quadratic in the linear model's weights |
| Logistic regression | Yes | Negative log-likelihood is convex in linear logits/weights |
| Linear/kernel SVM training | Yes | Hinge loss plus a convex regularizer yields a convex program |
| LASSO (L1 regression) | Yes | Sum of convex functions is convex |
| Ridge regression (L2) | Yes | Quadratic + quadratic = convex |
| Typical multilayer neural network training | Usually no | Composed trainable layers make the objective non-convex in all weights jointly |
| k-means clustering | No | Discrete assignment step |
| Matrix factorization | No | Product of unknowns |

Convexity is always relative to the variables being optimized. A loss may be convex in the final linear layer while earlier layers are frozen, yet non-convex when all layers train jointly. Architecture, loss, regularizer, and parameterization all matter.

### The Hessian matrix

The Hessian H of a function f: R^n -> R is the n x n matrix of second partial derivatives.

```text
H[i][j] = d^2 f / (dx_i dx_j)
```

For f(x, y) = x^2 + 3xy + y^2:

```text
df/dx = 2x + 3y       d^2f/dx^2 = 2      d^2f/dxdy = 3
df/dy = 3x + 2y       d^2f/dydx = 3      d^2f/dy^2 = 2

H = [ 2  3 ]
    [ 3  2 ]
```

For this example the eigenvalues are `5` and `-1`, so one direction curves upward and another downward: the surface is a saddle, not convex. More generally, at a stationary point:
- Eigenvalues all positive: a strict local minimum
- Eigenvalues all negative: a strict local maximum
- Mixed signs: a saddle point
- Zero eigenvalues: the second-order test is inconclusive in those directions; higher-order behavior may still curve or be flat

For a twice-differentiable function on an open convex domain, global convexity requires the Hessian to be positive semidefinite (all eigenvalues `>= 0`) everywhere, not just at one point.

### Newton's method

Gradient descent uses first-order information (the gradient). Newton's method uses second-order information (the Hessian). It fits a quadratic approximation at the current point and jumps directly to the minimum of that quadratic.

```text
Update rule:
  x_new = x - H^(-1) * gradient

Compare to gradient descent:
  x_new = x - lr * gradient
```

Newton's method replaces the scalar learning rate with a curvature-aware direction. In practice, solve the linear system `H p = gradient` and set `x_new = x - p`; explicitly forming `H^(-1)` is slower and less numerically stable. Far from a solution, or when `H` is indefinite or singular, a full Newton step can increase the objective or be undefined. **Damped Newton** uses `x_new = x - alpha*p` with a line search or trust region to choose `alpha` and obtain safer global progress.

```mermaid
graph TD
    subgraph "Gradient Descent"
        GD1["Start"] --> GD2["Step 1"]
        GD2 --> GD3["Step 2"]
        GD3 --> GD4["..."]
        GD4 --> GD5["Step ~500: Converged"]
        GD_note["Follows gradient blindly — many small steps"]
    end
    subgraph "Newton's Method"
        NM1["Start"] --> NM2["Step 1"]
        NM2 --> NM3["..."]
        NM3 --> NM4["Step ~5: Converged"]
        NM_note["Uses curvature for optimal steps"]
    end
```

Advantages:
- Quadratic local convergence when the Hessian is nonsingular and sufficiently smooth and the starting point is close enough
- Curvature-aware directions that can handle elongated valleys efficiently
- Invariance to invertible affine changes of coordinates for the ideal full-step method

Disadvantages:
- Computing the Hessian costs O(n^2) memory and O(n^3) to invert
- For a neural network with 1 million weights, that is 10^12 entries and 10^18 operations
- Not practical for deep learning
- Usually needs damping, a line search, or a trust region away from the solution

### Constrained optimization

Unconstrained optimization: minimize f(x) over all x.
Constrained optimization: minimize f(x) subject to constraints.

Real problems have constraints. You want to minimize cost but your budget is limited. You want to minimize error but your model complexity is bounded.

The **feasible set** is the set of points satisfying every constraint. A constrained optimum must be feasible; if the feasible set is empty, the problem has no solution. A convex optimization problem minimizes a convex objective over a convex feasible set—for example, convex inequality constraints `g_i(x) <= 0` together with affine equality constraints `h_j(x) = 0`.

```mermaid
graph LR
    subgraph "Unconstrained"
        U1["Loss function"] --> U2["Free minimum: lowest point of the loss surface"]
    end
    subgraph "Constrained"
        C1["Loss function"] --> C2["Constrained minimum: lowest point within the feasible region"]
        C3["Constraint boundary limits the search space"]
    end
```

### Lagrange multipliers

The method of Lagrange multipliers combines the objective and constraints into a function whose stationarity equations encode a constrained candidate. It does not mean that one simply minimizes the Lagrangian jointly over both `x` and the multiplier.

Problem: minimize f(x) subject to g(x) = 0.

Introduce a new variable (the Lagrange multiplier `lambda`) and form:

```text
L(x, lambda) = f(x) + lambda * g(x)
```

Using `f - lambda*g` is equally valid for an equality constraint; it only flips the sign of `lambda`. For inequalities, the sign convention and inequality direction must be paired consistently: with `g(x) <= 0` in a minimization problem, use `L = f + lambda*g` and require `lambda >= 0`.

At the solution, the gradient of L is zero:

```text
dL/dx = df/dx + lambda * dg/dx = 0
dL/dlambda = g(x) = 0
```

Geometric intuition: at a regular constrained minimum, where `grad g` is nonzero, the gradient of `f` must be parallel to the gradient of the constraint `g`. If it had a component tangent to the constraint surface, you could move feasibly and reduce `f` further. These equations produce candidates that must still be checked for feasibility and optimality.

```mermaid
graph LR
    A["Contours of f(x,y): concentric ellipses"] --- S["Solution point"]
    B["Constraint curve g(x,y) = 0"] --- S
    S --- C["At the solution, gradient of f is parallel to gradient of g"]
```

Example: minimize f(x,y) = x^2 + y^2 subject to x + y = 1.

```text
L = x^2 + y^2 + lambda(x + y - 1)

dL/dx = 2x + lambda = 0  =>  x = -lambda/2
dL/dy = 2y + lambda = 0  =>  y = -lambda/2
dL/dlambda = x + y - 1 = 0

From first two: x = y
Substituting: 2x = 1, so x = y = 0.5, lambda = -1
```

The closest point on the line x + y = 1 to the origin is (0.5, 0.5).

### KKT conditions

The Karush-Kuhn-Tucker conditions extend Lagrange multipliers to inequality constraints.

Problem: minimize f(x) subject to g_i(x) <= 0 for i = 1, ..., m.

Using `L = f + sum(lambda_i*g_i)` for inequalities, the KKT conditions are:

```text
1. Stationarity:    df/dx + sum(lambda_i * dg_i/dx) = 0
2. Primal feasibility:  g_i(x) <= 0  for all i
3. Dual feasibility:    lambda_i >= 0  for all i
4. Complementary slackness:  lambda_i * g_i(x) = 0  for all i
```

Equality constraints `h_j(x) = 0` add terms `nu_j*h_j(x)` to the Lagrangian; their multipliers `nu_j` have no sign restriction. KKT conditions are necessary for a local optimum only under a **constraint qualification** (a regularity condition on the active constraints). For a differentiable convex problem, KKT conditions are sufficient for global optimality; under a condition such as Slater's condition, an optimum also satisfies them.

Complementary slackness is the key insight: if `g_i(x) < 0`, then `lambda_i = 0`; if `lambda_i > 0`, then `g_i(x) = 0`. An active constraint may still have a zero multiplier, so “active” and “positive multiplier” are not exact synonyms.

KKT conditions are central to SVMs. Training points with positive dual coefficients are support vectors and contribute to the decision function. In a soft-margin SVM, KKT conditions also distinguish points outside the margin, on the margin, and inside or violating it; merely lying on an active inequality is not by itself enough to conclude that its coefficient is positive.

### Regularization as constrained optimization

L1 and L2 penalties can often be interpreted through equivalent constrained problems. Under convexity and regularity assumptions, a penalty strength `lambda` corresponds to some constraint radius `t` (and conversely for solutions on the relevant trade-off frontier). The numerical values of `lambda` and `t` are not equal, and the correspondence need not be one-to-one when solutions are non-unique or a constraint is inactive.

**L2 regularization (Ridge):**

```text
minimize  Loss(w)  subject to  ||w||^2 <= t

Equivalent unconstrained form:
minimize  Loss(w) + lambda * ||w||^2
```

The constraint ||w||^2 <= t defines a ball (circle in 2D, sphere in 3D). The solution is where the loss contours first touch this ball.

**L1 regularization (LASSO):**

```text
minimize  Loss(w)  subject to  ||w||_1 <= t

Equivalent unconstrained form:
minimize  Loss(w) + lambda * ||w||_1
```

The constraint ||w||_1 <= t defines a diamond (rotated square in 2D).

| Property | L2 constraint (circle) | L1 constraint (diamond) |
|---|---|---|
| **Constraint shape** | Circle (sphere in higher dims) | Diamond (rotated square in 2D) |
| **Where loss contour touches** | Smooth boundary — any point on the circle | Corner — aligned with an axis |
| **Solution behavior** | Weights are small but nonzero | Some weights are exactly zero (sparse) |
| **Result** | Weight shrinkage | Feature selection |

This geometry explains why L1 **tends** to produce sparse models while L2 tends to shrink weights smoothly. Exact sparsity also depends on the loss, data, and penalty strength; it is not guaranteed in every problem.

### Duality

Every optimization problem for which a Lagrangian is formed has a companion dual. **Weak duality** always says that every dual-feasible value is a lower bound on the primal optimum for this minimization convention. Equality of optimal values is **strong duality**; convexity alone is not enough, but convex problems satisfying a regularity condition such as Slater's condition commonly have it.

The Lagrangian dual function:

```text
Primal: minimize f(x) subject to g(x) <= 0
Lagrangian: L(x, lambda) = f(x) + lambda * g(x)
Dual function: d(lambda) = inf_x L(x, lambda)
Dual problem: maximize d(lambda) subject to lambda >= 0
```

The `inf` matters: for some multipliers the Lagrangian has no attained minimum, but its greatest lower bound still defines the dual function. Equality constraints would add unrestricted multipliers.

Why duality matters:
- The dual problem is sometimes easier to solve than the primal
- SVMs are solved in their dual form, where the problem depends on dot products between data points (enabling the kernel trick)
- The dual provides a lower bound on the primal optimum, useful for checking solution quality

For a hard-margin SVM specifically:

```text
Primal: minimize 0.5*||w||^2 subject to
        y_i(w^T x_i + b) >= 1 for all i

Dual:   maximize sum(alpha_i) - 0.5 * sum_ij(alpha_i * alpha_j * y_i * y_j * x_i^T x_j)
        subject to alpha_i >= 0 and sum(alpha_i * y_i) = 0

The dual only involves dot products x_i^T x_j.
Replace x_i^T x_j with K(x_i, x_j) to get the kernel trick.
```

### Why deep learning works despite non-convexity

Neural network loss functions are generally non-convex, so convex guarantees do not apply. Nevertheless, stochastic gradient methods often find useful solutions. There is no single complete explanation; the following are useful empirical and theoretical clues, not universal laws.

**Many discovered minima are good enough.** In sufficiently overparameterized models, many parameter settings can achieve low training loss, and empirical mode-connectivity results often reveal low-loss paths between trained solutions. Bad local minima can still exist, and good training loss does not guarantee good generalization.

**Saddle points can be an important obstacle.** A saddle point has both rising and falling curvature directions. High dimension creates many opportunities for negative curvature, but Hessian eigenvalue signs are not independent random coin flips, so the often-quoted `2^(-n)` argument is not a general probability law. Stochastic gradients can help leave some saddle regions, though plateaus and ill-conditioning can also slow training.

**Overparameterization changes the landscape.** Extra parameters can create many low-loss solutions and connected valleys, and some wide-network regimes have stronger optimization theory. It does not automatically make every landscape smooth or eliminate bad behavior.

**Loss landscape structure:**

| Property | Low-dimensional space | High-dimensional space |
|---|---|---|
| **Landscape** | Many isolated peaks and valleys | Smoothly connected valleys |
| **Minima** | Easy to visualize as isolated basins | May form broad or connected low-loss regions |
| **Navigation** | Geometry can be inspected directly | Many descent directions may exist, but guarantees remain limited |
| **Critical points** | Mix of minima, maxima, and saddles | Saddles and near-flat directions are common in many models |

**Stochastic noise can act as implicit regularization.** Mini-batch SGD adds structured noise and may bias training toward some regions of parameter space. “Flatness” depends on parameterization, and sharp minima do not universally imply poor generalization, so this is a useful heuristic rather than a theorem.

### Second-order methods in practice

Pure Newton's method is impractical for large models. Several approximations make second-order information usable.

**L-BFGS (Limited-memory BFGS):** Builds an implicit inverse-Hessian approximation from the last `m` steps and gradient differences. It requires `O(mn)` memory instead of `O(n^2)`. It is common in smooth classical ML and is occasionally used for smaller full-batch neural-network problems, though stochastic first-order methods dominate large-scale deep learning.

**Natural gradient:** Uses the Fisher information matrix as a metric on a model's probability distributions. Under standard likelihood regularity conditions, the Fisher is related to the expected negative Hessian of the log-likelihood, but it is not simply the Hessian of an arbitrary training loss. K-FAC approximates layerwise Fisher or generalized Gauss-Newton blocks with Kronecker factors.

**Hessian-free optimization:** Uses an iterative linear solver such as conjugate gradient to approximately solve a curvature system without forming the Hessian. It needs Hessian-vector products, whose cost is typically a small multiple of a gradient evaluation, rather than an `O(n^2)` stored matrix.

**Diagonal curvature approximations:** Adam tracks an exponential average of squared gradients. This is a diagonal adaptive preconditioner, **not** generally the Hessian diagonal. Methods such as AdaHessian instead estimate Hessian-diagonal information with Hessian-vector products and stochastic estimators.

| Method | Memory | Per-step cost | When to use |
|--------|--------|--------------|-------------|
| Gradient descent | O(n) | O(n) | Baseline, large models |
| Newton's method | O(n^2) | O(n^3) | Small convex problems |
| L-BFGS | O(mn) | O(mn) | Medium convex problems |
| Adam | O(n) | O(n) | Deep learning default |
| K-FAC | Structured, model-dependent | More than a gradient step; avoids a full dense Hessian | Research, selected large-batch settings |

```figure
convex-vs-nonconvex
```

## Build It

### Step 1: Convexity checker

Build a function that searches empirically for violations of convexity by sampling points and checking the definition. Finding a violation disproves convexity on the sampled domain; finding none is evidence, not a proof over infinitely many points.

```python
import random
import math

def check_convexity(f, dim, bounds=(-5, 5), samples=1000):
    violations = 0
    for _ in range(samples):
        x = [random.uniform(*bounds) for _ in range(dim)]
        y = [random.uniform(*bounds) for _ in range(dim)]
        t = random.uniform(0, 1)
        mid = [t * xi + (1 - t) * yi for xi, yi in zip(x, y)]
        lhs = f(mid)
        rhs = t * f(x) + (1 - t) * f(y)
        if lhs > rhs + 1e-10:
            violations += 1
    return violations == 0, violations
```

### Step 2: Newton's method for 2D

Implement Newton's method using an explicit Hessian. Compare convergence speed against gradient descent.

This intentionally small implementation uses full, undamped steps and a hand-written `2 x 2` inverse. Use it only where the Hessian remains nonsingular and positive definite. A production solver would solve a linear system and add a line search or trust region.

```python
def newtons_method(f, grad_f, hessian_f, x0, steps=50, tol=1e-12):
    x = list(x0)
    history = [x[:]]
    for _ in range(steps):
        g = grad_f(x)
        H = hessian_f(x)
        det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
        if abs(det) < 1e-15:
            break
        H_inv = [
            [H[1][1] / det, -H[0][1] / det],
            [-H[1][0] / det, H[0][0] / det],
        ]
        dx = [
            H_inv[0][0] * g[0] + H_inv[0][1] * g[1],
            H_inv[1][0] * g[0] + H_inv[1][1] * g[1],
        ]
        x = [x[0] - dx[0], x[1] - dx[1]]
        history.append(x[:])
        if sum(gi ** 2 for gi in g) < tol:
            break
    return history
```

### Step 3: Lagrange multiplier solver

Explore an equality-constrained problem with simultaneous descent in `x` and ascent in `lambda`. The Lagrangian is a saddle problem—minimize over `x`, maximize over `lambda`—so this simple primal-dual iteration is illustrative, not a general-purpose solver and may oscillate or diverge without suitable step sizes and problem structure.

```python
def lagrange_solve(f_grad, g_val, g_grad, x0, lr=0.01,
                   lr_lambda=0.01, steps=5000):
    x = list(x0)
    lam = 0.0
    history = []
    for _ in range(steps):
        fg = f_grad(x)
        gv = g_val(x)
        gg = g_grad(x)
        x = [
            xi - lr * (fgi + lam * ggi)
            for xi, fgi, ggi in zip(x, fg, gg)
        ]
        lam = lam + lr_lambda * gv
        history.append((x[:], lam, gv))
    return history
```

### Step 4: Compare first-order vs second-order

Run gradient descent and Newton's method on the same quadratic function. Count the steps to convergence.

```python
def quadratic(x):
    return 5 * x[0] ** 2 + x[1] ** 2

def quadratic_grad(x):
    return [10 * x[0], 2 * x[1]]

def quadratic_hessian(x):
    return [[10, 0], [0, 2]]
```

Newton's method will converge in 1 step (it is exact for quadratics). Gradient descent will take hundreds of steps because the eigenvalues of the Hessian differ by a factor of 5, creating an elongated valley.

## Use It

Convexity analysis applies directly when choosing ML models and solvers.

For convex problems (logistic regression, SVMs, LASSO):
- Use a solver designed for the objective and constraints, or the scratch routines from this lesson for small educational problems
- Expect global optimality guarantees when the solver assumptions hold; uniqueness requires stricter conditions
- Second-order or quasi-Newton methods can be practical for small and medium smooth problems

For non-convex problems (neural networks):
- Use first-order methods (SGD, Adam)
- Accept that the solution depends on initialization and randomness
- Use overparameterization, noise, and learning rate schedules as implicit regularization
- Evaluate solutions by training stability and held-out performance rather than assuming the global training minimum is necessary or sufficient.

```python
import numpy as np

def fit_ridge(X, y, penalty=0.1):
    """Minimize ||y - Xw||^2 + penalty*||w||^2."""
    n_features = X.shape[1]
    system = X.T @ X + penalty * np.eye(n_features)
    return np.linalg.solve(system, X.T @ y)

w = fit_ridge(X, y)
```

Ridge has a closed-form linear-system solution, so no generic optimizer is needed here. With `penalty > 0`, the system matrix is positive definite and the minimizer is unique.

For SVMs, the dual formulation lets you use the kernel trick:

```python
import numpy as np

def rbf_kernel_matrix(X, gamma=1.0):
    differences = X[:, None, :] - X[None, :, :]
    squared_distances = np.sum(differences ** 2, axis=2)
    return np.exp(-gamma * squared_distances)

K = rbf_kernel_matrix(X_train)
# A dual SVM solver uses K[i, j] wherever the linear dual used x_i^T x_j.
```

This builds the Gram matrix used by the dual; it does not by itself solve the constrained dual problem. Once a solver finds coefficients `alpha`, entries with `alpha_i > 0` identify the support vectors (up to numerical tolerance).

## Exercises

1. **Convexity gallery.** Test these functions for convexity using the checker: f(x) = x^4, f(x) = sin(x), f(x,y) = x^2 + y^2, f(x,y) = x*y, f(x) = max(x, 0). Explain why each result makes sense.

2. **Newton vs gradient descent race.** Run both methods on f(x,y) = 50*x^2 + y^2 from the starting point (10, 10). How many steps does each need to reach loss < 1e-10? What happens to gradient descent when the condition number (ratio of largest to smallest Hessian eigenvalue) increases?

3. **Lagrange multiplier geometry.** Minimize f(x,y) = (x-3)^2 + (y-3)^2 subject to x + 2y = 4. Verify the solution by checking that the gradient of f is parallel to the gradient of g at the solution.

4. **Regularization constraint.** Implement L1-constrained optimization: minimize (x-3)^2 + (y-2)^2 subject to |x| + |y| <= 1. Show that the solution has one coordinate equal to zero (sparsity from the diamond constraint).

5. **Hessian eigenvalue analysis.** Compute the Hessian of the Rosenbrock function at (1,1) and at (-1,1). Compute eigenvalues at both points. What do the eigenvalues tell you about the curvature at the minimum versus far from it?

## Key Terms

| Term | What it means |
|------|---------------|
| Convex set | A set where the line segment between any two points in the set stays inside the set |
| Convex function | A function on a convex domain whose graph lies below every chord. For a twice-differentiable function on an open convex domain, this is equivalent to a positive-semidefinite Hessian everywhere |
| Local minimum | A point lower than all nearby points. For convex functions, every local minimum is the global minimum |
| Global minimum | The lowest point of a function over its entire domain |
| Hessian matrix | The matrix of all second partial derivatives. Encodes curvature information |
| Positive semidefinite | A symmetric matrix `H` with `v^T H v >= 0` for every vector `v`; equivalently, all its eigenvalues are non-negative |
| Condition number | For a positive-definite Hessian, the ratio of largest to smallest eigenvalue. A high ratio means uneven curvature and can slow gradient descent |
| Newton's method | Second-order optimizer that solves a Hessian system for a curvature-aware step. Quadratic convergence is local and requires regularity assumptions |
| Lagrange multiplier | A variable that weights a constraint in the Lagrangian and exposes constrained stationarity or sensitivity |
| KKT conditions | Stationarity, feasibility, and complementarity conditions. They require a constraint qualification to be necessary and convexity assumptions to certify a global optimum |
| Complementary slackness | For `g_i(x) <= 0`, `lambda_i*g_i(x) = 0`: a slack constraint has zero multiplier, and a positive multiplier implies an active constraint |
| Duality | The dual maximizes lower bounds on a minimization primal. Weak duality always holds; strong duality needs additional conditions |
| Strong duality | Primal and dual optimal values are equal. Holds for convex problems satisfying Slater's condition |
| L-BFGS | Approximate second-order method that stores the last m gradient differences instead of the full Hessian |
| Saddle point | A point where the gradient is zero but it is a minimum in some directions and a maximum in others |
| Overparameterization | Using more trainable parameters than are minimally needed, often creating many equivalent or low-loss solutions; it does not by itself guarantee easy optimization or generalization |

## Further Reading

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) - the standard textbook, freely available online
- [Bottou, Curtis, Nocedal: Optimization Methods for Large-Scale Machine Learning (2018)](https://arxiv.org/abs/1606.04838) - bridges convex optimization theory and deep learning practice
- [Choromanska et al.: The Loss Surfaces of Multilayer Networks (2015)](https://arxiv.org/abs/1412.0233) - why non-convex neural network landscapes are not as bad as they seem
- [Nocedal & Wright: Numerical Optimization](https://link.springer.com/book/10.1007/978-0-387-40065-5) - comprehensive reference for Newton's method, L-BFGS, and constrained optimization
