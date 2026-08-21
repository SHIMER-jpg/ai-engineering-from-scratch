# Calculus for Machine Learning

> Derivatives tell you which way is downhill. That is all a neural network needs to learn.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 01-03
**Time:** ~60 minutes

## Learning Objectives

- Compute numerical and analytical derivatives for common ML functions (x^2, sigmoid, cross-entropy)
- Implement gradient descent from scratch to minimize a loss function in 1D and 2D
- Derive the gradient of a linear regression model and train it via manual weight updates
- Explain the Hessian matrix, Taylor series approximations, and their connection to optimization methods

## The Problem

You have a neural network with millions of weights. Each weight is a knob. You need to figure out which direction to turn every single knob to make the model slightly less wrong. Calculus gives you that direction.

Without calculus, training a neural network would mean trying changes without a local signal about their effect. Derivatives provide that local signal: they estimate how a tiny change to each weight changes the loss. A gradient step is therefore informed, although it is not guaranteed to improve the loss if the step is too large or the gradient is noisy.

## The Concept

### What is a derivative?

A derivative measures the rate of change. For a function y = f(x), the derivative f'(x) tells you: if you nudge x by a tiny amount, how much does y change?

Before the derivative, start with an ordinary slope between two points. If the input changes from `x` to `x + h`, the output changes by `f(x + h) - f(x)`, so the slope of the secant line through those points is

```text
[f(x + h) - f(x)] / h
```

The symbol `h` is the horizontal distance between the points. A **limit** asks what value this slope approaches as `h` gets arbitrarily close to zero; it does not mean substituting `h = 0`, which would divide by zero. As the second point approaches the first, the secant line approaches the tangent line. Geometrically, the derivative is the slope of that tangent line.

```mermaid
graph LR
    A["Two separated points"] --> B["Secant slope: average change"]
    B -->|"h approaches 0"| C["Tangent slope: instantaneous change"]
    C --> D["Derivative f'(x)"]
```

**f(x) = x^2:**

| x | f(x) | f'(x) (slope) |
|---|------|---------------|
| 0 | 0    | 0 (flat, at the bottom) |
| 1 | 1    | 2 |
| 2 | 4    | 4 (tangent line slope at this point) |
| 3 | 9    | 6 |

At x=2, the slope is 4. If you move x a tiny bit to the right, y increases by about 4 times that amount. At x=0, the slope is 0. You are at the bottom of the bowl.

The formal definition:

```text
f'(x) = lim   f(x + h) - f(x)
        h->0  -----------------
                     h
```

In code, you approximate the limit with a small nonzero `h`. That is a numerical derivative. Making `h` smaller does not always make the answer better: if it is extremely small, floating-point rounding can dominate.

### Partial derivatives: one variable at a time

Real functions have many inputs. A neural network loss depends on thousands of weights. A partial derivative holds all variables constant except one, then takes the derivative with respect to that one.

```text
f(x, y) = x^2 + 3xy + y^2

df/dx = 2x + 3y     (treat y as a constant)
df/dy = 3x + 2y     (treat x as a constant)
```

Each partial derivative answers: if I nudge just this one weight, how does the loss change?

### The gradient: vector of all partial derivatives

The gradient collects every partial derivative into one vector. For a function f(x, y, z), the gradient is:

```text
grad f = [df/dx, df/dy, df/dz]
```

The partial derivatives become the components of one vector because each one measures change along one coordinate axis. Together, they predict the change caused by a small vector step `delta`:

```text
f(x + delta) - f(x) ~= grad f dot delta
```

With ordinary Euclidean distance, the gradient points in the direction of steepest local ascent. To decrease a function locally, go in the opposite direction. This statement depends on how distance is measured; throughout this lesson, it is Euclidean distance.

**Contour plot of f(x,y) = x^2 + y^2:**

The function forms a bowl shape with concentric circles as contour lines. The minimum is at (0, 0).

| Point | grad f | -grad f (descent direction) |
|-------|--------|----------------------------|
| (1, 1) | [2, 2] (points uphill, away from minimum) | [-2, -2] (points downhill, toward minimum) |
| (0, 0) | [0, 0] (flat, at the minimum) | [0, 0] |

This is gradient descent in a picture. Compute the gradient, negate it, take a step.

### The connection to optimization

Training a neural network is optimization. You have a loss function L(w1, w2, ..., wn) that measures how wrong the model is. You want to minimize it.

```text
Gradient descent update rule:

  w_new = w_old - learning_rate * dL/dw

For every weight:
  1. Compute the partial derivative of loss with respect to that weight
  2. Subtract a small multiple of it from the weight
  3. Repeat
```

The learning rate controls step size. Too big and you overshoot. Too small and you crawl.

**Loss landscape (1D slice):**

The loss function L(w) forms a curve with peaks and valleys as the weight w varies.

| Feature | Description |
|---------|-------------|
| Global minimum | The lowest point on the entire curve -- the best solution |
| Local minimum | A valley that is lower than its neighbors but not the lowest overall |
| Slope | Gradient descent follows the local negative slope from its chosen starting point |

Gradient descent follows a local downhill direction, not a map to the global minimum. In neural networks, saddle points, flat regions, noisy gradients, and badly scaled directions can matter as much as local minima. Momentum, adaptive optimizers, normalization, and learning-rate schedules help, but none guarantees the best solution.

### Numerical vs analytical derivatives

There are two ways to compute a derivative.

Analytical: apply calculus rules by hand. For f(x) = x^2, the derivative is f'(x) = 2x. Exact. Fast.

Numerical: approximate using the definition. Compute f(x+h) and f(x-h) for a tiny h, then use the difference.

```text
Numerical (central difference):

f'(x) ~= f(x + h) - f(x - h)
          -----------------------
                  2h

h must balance truncation error against floating-point rounding
```

Numerical derivatives are slower and require the function to be defined near the point; they are mainly useful for checking gradients. Analytical derivatives use symbolic rules. Neural network frameworks use a third approach: automatic differentiation, which applies those derivative rules to the operations actually executed. Its results are exact up to floating-point arithmetic, not symbolic algebra. The next lesson builds automatic differentiation from scratch; Phase 3 then uses it to train neural networks.

### Derivatives by hand for simple functions

These are the derivatives you will see over and over in ML.

```text
Function        Derivative       Used in
--------        ----------       -------
f(x) = x^2     f'(x) = 2x      Loss functions (MSE)
f(x) = wx + b  f'(w) = x        Linear layer (gradient w.r.t. weight)
                f'(b) = 1        Linear layer (gradient w.r.t. bias)
                f'(x) = w        Linear layer (gradient w.r.t. input)
f(x) = e^x     f'(x) = e^x     Softmax, attention
f(x) = ln(x)   f'(x) = 1/x     Cross-entropy loss
f(x) = 1/(1+e^-x)  f'(x) = f(x)(1-f(x))   Sigmoid activation
```

For f(x) = x^2:

```text
f(x) = x^2    f'(x) = 2x

  x    f(x)   f'(x)   meaning
  -2    4      -4      slope tilts left (decreasing)
  -1    1      -2      slope tilts left (decreasing)
   0    0       0      flat (minimum!)
   1    1       2      slope tilts right (increasing)
   2    4       4      slope tilts right (increasing)
```

For f(w) = wx + b with x=3, b=1:

```text
f(w) = 3w + 1    f'(w) = 3

The derivative with respect to w is just x.
If x is big, a small change in w causes a big change in output.
```

### The chain rule

When functions are composed, a change passes through each stage. The chain rule multiplies the local rates of change to get the total rate.

```text
If y = f(g(x)), then dy/dx = f'(g(x)) * g'(x)

Example: y = (3x + 1)^2
  outer: f(u) = u^2       f'(u) = 2u
  inner: g(x) = 3x + 1    g'(x) = 3
  dy/dx = 2(3x + 1) * 3 = 6(3x + 1)
```

Neural networks are compositions: input -> linear -> activation -> linear -> activation -> loss. Backpropagation applies the chain rule repeatedly from the scalar loss toward earlier variables while reusing intermediate results.

With several inputs or paths, derivatives do not form only one chain. If `z` affects the loss through multiple children, the contributions add:

```text
dL/dz = sum over children c of (dL/dc) * (dc/dz)
```

This is the multivariable chain rule. The later computation-graph section makes that bookkeeping visible.

### The Hessian Matrix

The gradient is made from first derivatives; differentiating those components again produces second derivatives. The Hessian organizes them into a matrix and describes local curvature: how the gradient itself changes as you move.

The Hessian is the matrix of second-order partial derivatives. For a function f(x1, x2, ..., xn), entry (i, j) of the Hessian is:

```text
H[i][j] = partial^2 f / (partial x_i partial x_j)
```

For a 2-variable function f(x, y):

```text
H = | d^2f/dx^2    d^2f/dxdy |
    | d^2f/dydx    d^2f/dy^2 |
```

The diagonal entries measure curvature along individual coordinate axes. The off-diagonal entries measure interaction: whether changing one variable changes the slope with respect to another. For sufficiently smooth functions, the two mixed partials are equal, so the Hessian is symmetric and has real eigenvalues.

**What a nondegenerate Hessian tells you at a critical point (where gradient = 0):**

| Hessian property | Meaning | Example surface |
|-----------------|---------|-----------------|
| Positive definite (all eigenvalues > 0) | Local minimum | Bowl pointing up |
| Negative definite (all eigenvalues < 0) | Local maximum | Bowl pointing down |
| Indefinite (mixed eigenvalues) | Saddle point | Horse saddle shape |

If some eigenvalues are zero, this test may be inconclusive; higher-order behavior can decide the point's type. Away from a critical point, Hessian signs describe curvature but do not by themselves label the point a minimum or maximum.

Why eigenvalues? For a symmetric Hessian, its orthonormal eigenvectors give perpendicular directions with no mixed curvature. The corresponding eigenvalue is the second derivative along that direction: positive bends upward, negative bends downward, and zero is locally flat to second order.

**Example:** f(x, y) = x^2 - y^2 (a saddle function)

```text
df/dx = 2x       df/dy = -2y
d^2f/dx^2 = 2    d^2f/dy^2 = -2    d^2f/dxdy = 0

H = | 2   0 |
    | 0  -2 |

Eigenvalues: 2 and -2 (one positive, one negative)
--> Saddle point at (0, 0)
```

Compare with f(x, y) = x^2 + y^2 (a bowl):

```text
H = | 2  0 |
    | 0  2 |

Eigenvalues: 2 and 2 (both positive)
--> Local minimum at (0, 0)
```

**Why the Hessian matters in ML:**

Newton's method builds a local quadratic model and chooses the stationary point of that model. Instead of using only slope, it accounts for curvature:

```text
Newton's update:    w_new = w_old - H^(-1) * gradient
Gradient descent:   w_new = w_old - lr * gradient
```

When the Hessian is invertible and positive definite near a minimum, this can rescale steep directions down and flatter directions up, giving very fast local convergence. Far from a minimum or with an indefinite Hessian, a raw Newton step may point somewhere unhelpful, so practical second-order methods use damping or trust regions. Implementations solve `H * step = gradient`; they generally do not form an explicit inverse.

The catch: for a neural network with N parameters, the Hessian is N x N. A model with 1 million parameters would need a 1 trillion-entry matrix. That is why we use approximations.

| Method | What it uses | Cost | Convergence |
|--------|-------------|------|-------------|
| Gradient descent | First derivatives only | O(N) optimizer state/work, plus gradient evaluation | Often linear locally under strong assumptions |
| Newton's method | Full Hessian and a linear solve | O(N^2) storage; dense solve O(N^3) | Can be quadratic locally under strong assumptions |
| L-BFGS | Limited gradient/step history | O(mN) for history size m | Often superlinear on smooth problems |
| Adam | Running first and second moments of each gradient coordinate | O(N) | Problem-dependent |
| Natural gradient | Fisher information geometry | Dense form can require O(N^2) storage | Problem-dependent |

Adam is widely used in deep learning because it adapts each parameter's update using running estimates of the gradient's first and uncentered second moments. It is **not** a diagonal Hessian approximation: squared gradients and second derivatives are different quantities. Natural gradient is also distinct from Newton's method; the Fisher information measures sensitivity between nearby predictive distributions, though it coincides with certain expected loss Hessians under specific assumptions.

### Taylor Series Approximation

A sufficiently differentiable function can be approximated locally by a polynomial, with a remainder that records the omitted error:

```text
f(x + h) = f(x) + f'(x)*h + (1/2)*f''(x)*h^2 + ... + remainder
```

Near `x`, including another valid term often improves the approximation, but not every infinitely differentiable function equals its infinite Taylor series. Optimization usually needs only the first one or two local terms, not convergence of the full series.

**Why Taylor series matter for ML:**

- **First-order Taylor motivates gradient descent.** The model `f(x + h) ~= f(x) + f'(x)h` predicts that a small step opposite the derivative decreases the function. The linear model has no finite minimum by itself, so the learning rate (or a trust-region/step-size constraint) limits the step.

- **Second-order Taylor motivates Newton's method.** Using `f(x + h) ~= f(x) + f'(x)h + (1/2)f''(x)h^2` gives a quadratic model. Setting that model's derivative to zero gives `h = -f'(x)/f''(x)` when `f''(x)` is nonzero. It is a local minimum of the model only when `f''(x) > 0`.

- **Loss function design.** MSE is smooth, and common cross-entropy implementations are smooth with respect to finite logits. Smoothness makes local derivative-based models useful, although it does not by itself make optimization easy or guarantee convergence.

```text
Approximation order    What it captures    Optimization method
-------------------    -----------------   -------------------
0th order (constant)   Just the value      Random search
1st order (linear)     Slope               Gradient descent
2nd order (quadratic)  Curvature           Newton's method
Higher orders          Finer structure     Rarely used in ML
```

The key insight: gradient-based optimization uses local information about the loss. Different optimizers turn that information into a step in different ways; they do not all literally minimize the same local approximation.

### Integrals in ML

Derivatives describe local change. Integrals reverse the viewpoint: they add infinitely many tiny contributions over a range. In one dimension, this accumulation is geometrically the signed area under a curve. For a nonnegative probability density, that signed area is ordinary area.

An integral can be understood as the limit of increasingly fine weighted sums:

```text
integral from a to b of f(x) dx ~= sum_i f(x_i) * delta_x
```

Here `dx` indicates the variable being accumulated over; it is not multiplication by a standalone number named `dx`.

In ML, you rarely compute integrals by hand, but the concept is everywhere:

**Probability.** For a continuous random variable with density p(x):
```text
P(a < X < b) = integral from a to b of p(x) dx
```
The area under the probability density curve between `a` and `b` is the probability of landing in that range. A density value can exceed 1; it is the total area over all possible values that must equal 1.

**Expected value.** The average outcome weighted by probability:
```text
E[f(X)] = integral of f(x) * p(x) dx
```
The expected loss over a continuous data distribution is an integral. For discrete outcomes, the corresponding operation is a sum. Training commonly minimizes an empirical average over sampled examples, which estimates the population expectation.

**KL divergence.** Measures how different two distributions are:
```text
KL(p || q) = integral of p(x) * log(p(x) / q(x)) dx
```
This expression assumes `q(x) > 0` wherever `p(x) > 0`; otherwise the divergence can be infinite. KL divergence is asymmetric: generally `KL(p || q) != KL(q || p)`. It appears in VAEs, knowledge distillation, and Bayesian inference.

**Normalization constants.** In Bayesian inference:
```text
p(w | data) = p(data | w) * p(w) / integral of p(data | w) * p(w) dw
```
The denominator is an integral over all possible parameter values. It is often intractable, which is why we use approximations like MCMC and variational inference.

| Integral concept | Where it appears in ML |
|-----------------|----------------------|
| Area under curve | Probability from density functions |
| Expected value | Loss functions, risk minimization |
| KL divergence | VAEs, policy optimization, distillation |
| Normalization | Continuous probability densities and Bayesian posteriors |
| Marginal likelihood | Model comparison, evidence lower bound (ELBO) |

Softmax also normalizes values, but over a finite set of classes, so its denominator is a **sum**, not an integral.

### Multivariable Chain Rule in a Computation Graph

The chain rule does not just apply to scalar functions in a line. In a neural network, variables fan out and merge. Here is how derivatives flow through a simple forward pass:

```mermaid
graph LR
    x["x (input)"] -->|"*w"| z1["z1 = w*x"]
    z1 -->|"+b"| z2["z2 = w*x + b"]
    z2 -->|"sigmoid"| a["a = sigmoid(z2)"]
    a -->|"loss fn"| L["L = -(y*log(a) + (1-y)*log(1-a))"]
```

The backward pass computes gradients right to left:

```mermaid
graph RL
    dL["dL/dL = 1"] -->|"dL/da"| da["dL/da = -y/a + (1-y)/(1-a)"]
    da -->|"da/dz2 = a(1-a)"| dz2["dL/dz2 = dL/da * a(1-a)"]
    dz2 -->|"dz2/dw = x"| dw["dL/dw = dL/dz2 * x"]
    dz2 -->|"dz2/db = 1"| db["dL/db = dL/dz2 * 1"]
```

Each arrow contributes a local derivative. For one path, multiply the local derivatives along that path. If a variable reaches the loss through multiple paths, sum those path contributions (the multivariable chain rule).

For this particular sigmoid plus binary-cross-entropy combination, multiplying the displayed local derivatives simplifies to `dL/dz2 = a - y`. Frameworks usually implement a numerically stable combined loss from logits rather than computing `log(sigmoid(z2))` directly.

This is all backpropagation is: the chain rule applied systematically through a computation graph, from output to inputs.

### The Jacobian matrix

The gradient described earlier belongs to a **scalar-valued** function: many inputs, one output. When a function instead maps a vector to a vector, each output has its own gradient with respect to the inputs. Stacking those output gradients as rows gives the Jacobian.

For f: R^n -> R^m, the Jacobian J is an m x n matrix:

| | x1 | x2 | ... | xn |
|---|---|---|---|---|
| f1 | df1/dx1 | df1/dx2 | ... | df1/dxn |
| f2 | df2/dx1 | df2/dx2 | ... | df2/dxn |
| ... | ... | ... | ... | ... |
| fm | dfm/dx1 | dfm/dx2 | ... | dfm/dxn |

For a small input change `delta_x`, the Jacobian gives the first-order output change:

```text
delta_f ~= J * delta_x
```

If a layer maps `R^n` to `R^m`, its Jacobian is `m x n`. With column-vector gradients and a scalar loss `L`, the chain rule sends an upstream gradient backward as

```text
grad_x L = J^T * grad_f L
```

Neural-network libraries usually do not construct the full Jacobian. Reverse-mode automatic differentiation computes this vector-Jacobian product efficiently. That is the shape-level reason a transpose appears; it is not an arbitrary matrix trick.

### Why this matters for neural networks

Every weight in a neural network gets a gradient. The gradient tells you how to adjust that weight to reduce the loss.

```mermaid
graph LR
    subgraph Forward["Forward Pass"]
        I["input"] --> W1["W1"] --> R["relu"] --> W2["W2"] --> S["softmax"] --> L["loss"]
    end
```

```mermaid
graph RL
    subgraph Backward["Backward Pass"]
        dL["dL/dloss"] --> dW2["dL/dW2"] --> d2["..."] --> dW1["dL/dW1"]
    end
```

Each weight update:

- `W1 = W1 - lr * dL/dW1`
- `W2 = W2 - lr * dL/dW2`

The forward pass computes the prediction and loss. The backward pass computes the gradient of the loss with respect to every weight. Then every weight takes a small step downhill. Repeat for millions of steps. That is deep learning.

```figure
derivative-tangent
```

## Build It

### Step 1: Numerical derivative from scratch

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def f(x):
    return x ** 2

for x in [-2, -1, 0, 1, 2]:
    numerical = numerical_derivative(f, x)
    analytical = 2 * x
    print(f"x={x:2d}  f'(x) numerical={numerical:.6f}  analytical={analytical:.1f}")
```

The numerical derivative matches the analytical one to many decimal places.

### Step 2: Partial derivatives and gradients

```python
def numerical_gradient(f, point, h=1e-7):
    gradient = []
    for i in range(len(point)):
        point_plus = list(point)
        point_minus = list(point)
        point_plus[i] += h
        point_minus[i] -= h
        partial = (f(point_plus) - f(point_minus)) / (2 * h)
        gradient.append(partial)
    return gradient

def f_multi(point):
    x, y = point
    return x**2 + 3*x*y + y**2

grad = numerical_gradient(f_multi, [1.0, 2.0])
print(f"Numerical gradient at (1,2): {[f'{g:.4f}' for g in grad]}")
print(f"Analytical gradient at (1,2): [2*1+3*2, 3*1+2*2] = [{2*1+3*2}, {3*1+2*2}]")
```

### Step 3: Gradient descent to find the minimum of f(x) = x^2

```python
x = 5.0
lr = 0.1
for step in range(20):
    grad = 2 * x
    x = x - lr * grad
    print(f"step {step:2d}  x={x:8.4f}  f(x)={x**2:10.6f}")
```

Starting at x=5, each step moves closer to x=0 (the minimum).

### Step 4: Gradient descent on a 2D function

```python
def f_2d(point):
    x, y = point
    return x**2 + y**2

point = [4.0, 3.0]
lr = 0.1
for step in range(30):
    grad = numerical_gradient(f_2d, point)
    point = [p - lr * g for p, g in zip(point, grad)]
    loss = f_2d(point)
    if step % 5 == 0 or step == 29:
        print(f"step {step:2d}  point=({point[0]:7.4f}, {point[1]:7.4f})  f={loss:.6f}")
```

### Step 5: Comparing numerical and analytical derivatives

```python
import math

test_functions = [
    ("x^2",      lambda x: x**2,          lambda x: 2*x),
    ("x^3",      lambda x: x**3,          lambda x: 3*x**2),
    ("sin(x)",   lambda x: math.sin(x),   lambda x: math.cos(x)),
    ("e^x",      lambda x: math.exp(x),   lambda x: math.exp(x)),
    ("1/x",      lambda x: 1/x,           lambda x: -1/x**2),
]

x = 2.0
print(f"{'Function':<12} {'Numerical':>12} {'Analytical':>12} {'Error':>12}")
print("-" * 50)
for name, f, df in test_functions:
    num = numerical_derivative(f, x)
    ana = df(x)
    err = abs(num - ana)
    print(f"{name:<12} {num:12.6f} {ana:12.6f} {err:12.2e}")
```

### Step 6: Computing the Hessian numerically

```python
def hessian_2d(f, x, y, h=1e-5):
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / (h ** 2)
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / (h ** 2)
    fxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h ** 2)
    return [[fxx, fxy], [fxy, fyy]]

def saddle(x, y):
    return x ** 2 - y ** 2

def bowl(x, y):
    return x ** 2 + y ** 2

H_saddle = hessian_2d(saddle, 0.0, 0.0)
H_bowl = hessian_2d(bowl, 0.0, 0.0)
print(f"Saddle Hessian: {H_saddle}")  # [[2, 0], [0, -2]] -- mixed signs
print(f"Bowl Hessian:   {H_bowl}")    # [[2, 0], [0, 2]]  -- both positive
```

The Hessian of the saddle function has eigenvalues 2 and -2 (mixed signs, confirming a saddle point). The bowl has eigenvalues 2 and 2 (both positive, confirming a minimum).

### Step 7: Taylor approximation in action

```python
import math

def taylor_approx(f, f_prime, f_double_prime, x0, h, order=2):
    result = f(x0)
    if order >= 1:
        result += f_prime(x0) * h
    if order >= 2:
        result += 0.5 * f_double_prime(x0) * h ** 2
    return result

x0 = 0.0
for h in [0.1, 0.5, 1.0, 2.0]:
    true_val = math.exp(h)
    t1 = taylor_approx(math.exp, math.exp, math.exp, x0, h, order=1)
    t2 = taylor_approx(math.exp, math.exp, math.exp, x0, h, order=2)
    print(f"h={h:.1f}  exp(h)={true_val:.4f}  order1={t1:.4f}  order2={t2:.4f}")
```

Near `x0 = 0`, `exp(h) ~= 1 + h` at first order and `exp(h) ~= 1 + h + h^2/2` at second order. The second-order model is visibly better nearby, while both lose accuracy as `h` grows. Gradient descent therefore needs a controlled step size: its local linear prediction becomes less reliable farther from the expansion point.

### Step 8: Why this matters for a neural network

```python
import random

random.seed(42)

w = random.gauss(0, 1)
b = random.gauss(0, 1)
lr = 0.01

xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]

for epoch in range(200):
    total_loss = 0
    dw = 0
    db = 0
    for x, y in zip(xs, ys):
        pred = w * x + b
        error = pred - y
        total_loss += error ** 2
        dw += 2 * error * x
        db += 2 * error
    dw /= len(xs)
    db /= len(xs)
    total_loss /= len(xs)
    w -= lr * dw
    b -= lr * db
    if epoch % 40 == 0 or epoch == 199:
        print(f"epoch {epoch:3d}  w={w:.4f}  b={b:.4f}  loss={total_loss:.6f}")

print(f"\nLearned: y = {w:.2f}x + {b:.2f}")
print(f"Actual:  y = 2x + 1")
```

Every gradient-based training loop follows this pattern: predict, compute loss, compute gradients, update weights.

## Use It

With NumPy, the same operations are faster and more concise:

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

w, b = np.random.randn(), np.random.randn()
lr = 0.01

for epoch in range(200):
    pred = w * x + b
    error = pred - y
    loss = np.mean(error ** 2)
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    w -= lr * dw
    b -= lr * db

print(f"Learned: y = {w:.2f}x + {b:.2f}")
```

You just built gradient descent from scratch. PyTorch automates the gradient computation, but the update loop is identical.

## Exercises

1. Implement `numerical_second_derivative(f, x)` using `numerical_derivative` called twice. Use a larger finite-difference step such as `h=1e-4` for the nested calculation, because second derivatives amplify rounding error. Verify that the second derivative of `x^3` at `x=2` is approximately 12.
2. Use gradient descent to find the minimum of f(x, y) = (x - 3)^2 + (y + 1)^2. Start from (0, 0). The answer should converge to (3, -1).
3. Add momentum to the gradient descent loop: maintain a velocity vector that accumulates past gradients. Compare convergence speed with and without momentum on f(x) = x^4 - 3x^2.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Derivative | "The slope" | The rate of change of a function at a point. Tells you how much the output changes per unit change in input. |
| Partial derivative | "Derivative of one variable" | The derivative with respect to one variable while all others are held constant. |
| Gradient | "Direction of steepest ascent" | A vector of all partial derivatives. Points in the direction that increases the function fastest. |
| Gradient descent | "Go downhill" | Subtract the gradient (times a learning rate) from the parameters to reduce the loss. The core of neural network training. |
| Learning rate | "Step size" | A scalar that controls how big each gradient descent step is. Too large: diverge. Too small: converge slowly. |
| Chain rule | "Multiply the derivatives" | The rule for differentiating composed functions: df/dx = df/dg * dg/dx. The mathematical basis of backpropagation. |
| Jacobian | "Matrix of derivatives" | When a function maps vectors to vectors, the Jacobian is the matrix of all partial derivatives of outputs with respect to inputs. |
| Numerical derivative | "Finite differences" | Approximating a derivative by evaluating the function at two nearby points and computing the slope between them. |
| Backpropagation | "Reverse-mode autodiff" | Computing gradients layer by layer from output to input using the chain rule. How neural networks learn. |
| Hessian | "Matrix of second derivatives" | The matrix of all second-order partial derivatives. Describes the curvature of a function. Positive definite Hessian at a critical point means local minimum. |
| Taylor series | "Polynomial approximation" | Approximating a function near a point using its derivatives: f(x+h) ~ f(x) + f'(x)h + (1/2)f''(x)h^2 + ... The basis for understanding why gradient descent and Newton's method work. |
| Integral | "Area under the curve" | The accumulation of a quantity over a range. In ML, integrals define probabilities, expected values, and KL divergence. |

## Further Reading

- [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/topics/calculus) - visual intuition for derivatives, integrals, and the chain rule
- [Stanford CS231n: Backpropagation](https://cs231n.github.io/optimization-2/) - how gradients flow through neural network layers
