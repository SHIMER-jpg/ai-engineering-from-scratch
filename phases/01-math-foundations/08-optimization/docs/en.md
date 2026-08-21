# Optimization

> Training a neural network is nothing more than finding the bottom of a valley.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 04-05 (Derivatives, Gradients)
**Time:** ~75 minutes

## Learning Objectives

- Implement vanilla gradient descent, SGD with momentum, and Adam from scratch
- Compare optimizer convergence on the Rosenbrock function and explain why Adam adapts per-weight learning rates
- Distinguish convex from non-convex loss landscapes and explain the role of saddle points in high dimensions
- Configure learning rate schedules (step decay, cosine annealing, warmup) for training stability

## The Problem

You have a model with adjustable numbers called **parameters** (weights and biases). Given an input, the parameters determine the model's prediction. A **loss function** assigns a number to the prediction: lower means better for the chosen training objective. Training usually minimizes the average loss over examples, sometimes plus a regularization penalty.

You also have gradients. The gradient contains one partial derivative per parameter and points in the direction of steepest local increase. Now you need a strategy for moving the parameters in the opposite direction.

The basic approach is simple: move opposite the gradient. Scale the step by some number called the learning rate. Repeat. This is gradient descent. But convergence depends on the function, starting point, and learning rate. Too large a learning rate can overshoot or diverge. Too small a learning rate can waste many steps. At an exact saddle point the gradient is zero, so plain deterministic gradient descent has no direction to move; near one, progress can be very slow.

Every optimizer in deep learning is an answer to the same question: how do you get to the bottom of the valley faster and more reliably?

## The Concept

### What optimization means

Optimization is finding the input values that minimize (or maximize) a function. In machine learning, the function being minimized is the **objective**. It often equals the training loss, but it may also include regularization. Its inputs are the model parameters, not the model's data inputs.

```text
minimize J(theta) where:
  theta = all trainable parameters (weights and biases)
  J     = training objective, often average loss + regularization
```

For a dataset with examples indexed by `i`, a common objective is

$$
J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i)+\lambda R(\theta).
$$

Here, $f_\theta(x_i)$ is the model prediction, $\ell$ measures its error against target $y_i$, and $R$ is an optional penalty. The data stay fixed during an update; the optimizer changes $\theta$.

### Gradient descent (vanilla)

The simplest optimizer computes the gradient of the objective with respect to every parameter. Move each parameter in the opposite direction of its gradient and scale the step by the learning rate.

```text
theta_next = theta - learning_rate * gradient
```

Why the minus sign? For a small displacement $\Delta\theta$, the first-order approximation is

$$
J(\theta+\Delta\theta)\approx J(\theta)+\nabla J(\theta)^T\Delta\theta.
$$

Choosing $\Delta\theta=-\eta\nabla J(\theta)$ gives

$$
J(\theta+\Delta\theta)\approx J(\theta)-\eta\lVert\nabla J(\theta)\rVert^2,
$$

which decreases the objective locally when the learning rate $\eta>0$ is small enough. This is a local argument, not a promise that every step or every training run will reach the best possible solution.

```mermaid
graph TD
    A["* Starting point (high loss)"] --> B["Moving downhill along gradient"]
    B --> C["Approaching minimum"]
    C --> D["o Minimum (low loss)"]
```

### Learning rate: the most important hyperparameter

The learning rate controls step size. It determines everything about convergence.

```mermaid
graph LR
    subgraph TooLarge["Too Large (lr = 1.0)"]
        A1["Step 1"] -->|overshoot| A2["Step 2"]
        A2 -->|overshoot| A3["Step 3"]
        A3 -->|diverging| A4["..."]
    end
    subgraph TooSmall["Too Small (lr = 0.0001)"]
        B1["Step 1"] -->|tiny step| B2["Step 2"]
        B2 -->|tiny step| B3["Step 3"]
        B3 -->|10,000 steps later| B4["Minimum"]
    end
    subgraph JustRight["Just Right (lr = 0.01)"]
        C1["Start"] --> C2["..."] --> C3["Converged in ~100 steps"]
    end
```

There is no universal formula for the right learning rate. It depends on the objective's curvature, parameter scaling, optimizer, batch size, and schedule. For some smooth convex objectives, theory gives safe bounds; neural-network training normally requires measurement and tuning. Values such as `0.001` for Adam or `0.01` for momentum SGD are starting guesses, not guarantees.

### SGD vs batch vs mini-batch

Batch gradient descent computes the gradient of the empirical objective over the entire training dataset before taking one step. It gives the exact gradient of that finite-data objective, but each step may be expensive.

Strictly, stochastic gradient descent (SGD) estimates the full-data gradient using one randomly sampled example and steps immediately. The estimate is noisy but cheap.

Mini-batch gradient descent estimates it using several sampled examples, then steps. Deep-learning code commonly calls this simply "SGD." Useful batch sizes range far beyond the examples below and depend on hardware and training dynamics.

| Variant | Batch size | Gradient quality | Speed per step | Noise |
|---------|-----------|-----------------|---------------|-------|
| Batch GD | Entire dataset | Exact for the empirical objective | Slow | None from sampling |
| SGD | 1 sample | Very noisy | Fast | High |
| Mini-batch | 32-256 | Good estimate | Balanced | Moderate |

The sampling noise in SGD and mini-batch methods is not necessarily a bug: it can perturb the optimizer out of some flat or unstable regions and acts as an implicit regularizer. It does not guarantee escape from every saddle point or improve every problem. Also note that an update rule is only stochastic when its gradient comes from sampled data; applying it to the exact Rosenbrock gradient below is deterministic.

### Momentum: the ball rolling downhill

Vanilla gradient descent only looks at the current gradient. If the gradient zigzags (common in narrow valleys), progress is slow. Momentum fixes this by accumulating past gradients into a velocity term.

```text
v = beta * v + gradient
w = w - lr * v
```

The analogy: a ball rolling downhill. It does not stop and restart at every bump. It builds speed in consistent directions and dampens oscillations.

```mermaid
graph TD
    subgraph Without["Without Momentum (zigzag, slow)"]
        W1["Start"] -->|left| W2[" "]
        W2 -->|right| W3[" "]
        W3 -->|left| W4[" "]
        W4 -->|right| W5[" "]
        W5 -->|left| W6[" "]
        W6 --> W7["Minimum"]
    end
    subgraph With["With Momentum (smooth, fast)"]
        M1["Start"] --> M2[" "] --> M3[" "] --> M4["Minimum"]
    end
```

`beta` (often 0.9) controls how much history to keep. Higher beta gives past gradients more influence and slows the response to direction changes. Libraries use a few algebraically equivalent momentum conventions, so the numerical meaning of the learning rate can differ slightly between formulations.

### Adam: adaptive learning rates

Different coordinates can have gradients on very different scales. Adam rescales the momentum-like update for each coordinate using a running estimate of that coordinate's squared gradients. This often makes optimization less sensitive to scale, although it does not determine a universally correct step size for each weight.

Adam (Adaptive Moment Estimation) tracks two things per weight:

1. First moment (m): running average of gradients (like momentum)
2. Second moment (v): running average of squared gradients (gradient magnitude)

```text
m = beta1 * m + (1 - beta1) * gradient
v = beta2 * v + (1 - beta2) * gradient^2

m_hat = m / (1 - beta1^t)    bias correction
v_hat = v / (1 - beta2^t)    bias correction

w = w - lr * m_hat / (sqrt(v_hat) + epsilon)
```

The division by `sqrt(v_hat)` normalizes each coordinate by its recent root-mean-square gradient. Coordinates with persistently larger squared gradients are scaled down relative to coordinates with smaller ones. `epsilon` prevents division by zero and affects numerical behavior when `v_hat` is tiny.

Why the hats? Because `m` and `v` start at zero, their early exponential averages are biased toward zero. After $t$ updates their expected scale is reduced by factors related to $1-\beta_1^t$ and $1-\beta_2^t$. Dividing by those factors removes this initialization bias under the usual stationary-gradient approximation.

Common defaults are `lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8`. They are useful baselines, but model family, precision, batch size, and objective can require different values.

### Learning rate schedules

A fixed learning rate is a compromise. A larger rate can make faster early progress, while a smaller late-training rate can reduce oscillation and refine the solution. **Warmup** does the reverse briefly at the start: it raises the rate gradually from a small value because early gradients and optimizer statistics can be poorly calibrated. After warmup, a decay schedule usually takes over.

Common schedules:

| Schedule | Formula | Use case |
|----------|---------|----------|
| Step decay | lr = lr * factor every N epochs | Simple, manual control |
| Exponential decay | $\eta_t=\eta_0\gamma^t$ | Smooth reduction |
| Cosine annealing | $\eta_t=\eta_{min}+\frac{1}{2}(\eta_{max}-\eta_{min})(1+\cos(\pi t/T))$ | Smooth decay over a planned interval |
| Warmup + decay | Linear ramp up, then decay | Large models, prevents early instability |

### Convex vs non-convex

A convex function has no misleading local minima: every local minimum is global, though there may be more than one global minimizer. A quadratic like $f(x)=x^2$ is convex. With appropriate smoothness, a suitable learning rate, and enough iterations, gradient descent has convergence guarantees; convexity alone does not mean every implementation always reaches a minimizer.

Neural-network objectives are generally non-convex. Depending on architecture, data, and parameterization, they can contain saddle points, flat directions, and multiple basins.

```mermaid
graph LR
    subgraph Convex["Convex: One valley, one answer"]
        direction TB
        CV1["High loss"] --> CV2["Global minimum"]
    end
    subgraph NonConvex["Non-convex: Multiple valleys, saddle points"]
        direction TB
        NC1["Start"] --> NC2["Local minimum"]
        NC1 --> NC3["Saddle point"]
        NC1 --> NC4["Global minimum"]
    end
```

In many large neural networks, optimization reaches useful solutions without proving that they are global minima. Saddle points and broad flat regions can slow training, while poor conditioning can cause severe zigzags. Momentum and mini-batch noise can help in some such regions, but neither guarantees escape. At an exact stationary point, a deterministic optimizer receiving an exactly zero gradient remains there unless another effect introduces a perturbation.

### Loss landscape visualization

The loss is a scalar function of all parameters. For a model with one million parameters, its domain is one-million-dimensional; its graph adds the loss as one more coordinate. We cannot view that graph directly, so we choose two directions $d_1,d_2$ in parameter space and plot

$$
(\alpha,\beta)\mapsto J(\theta_0+\alpha d_1+\beta d_2).
$$

This is only a two-dimensional slice. Its appearance depends on the chosen directions and their scaling, so it cannot reveal the entire landscape.

```mermaid
graph TD
    HL["High loss region"] --> SP["Saddle point"]
    HL --> LM["Local minimum"]
    SP --> LM
    SP --> GM["Global minimum"]
    LM -.->|"shallow barrier"| GM
    style HL fill:#ff6666,color:#000
    style SP fill:#ffcc66,color:#000
    style LM fill:#66ccff,color:#000
    style GM fill:#66ff66,color:#000
```

Flatness is sometimes associated with robustness and generalization, but raw "sharpness" changes under parameter rescaling and is not, by itself, a universal predictor. Likewise, momentum SGD sometimes generalizes better than Adam on particular tasks, but this is empirical and depends on tuning, regularization, architecture, and data—not a guaranteed consequence of SGD noise.

```figure
gradient-descent
```

## Build It

### Step 1: Define a test function

The Rosenbrock function is a classic optimization benchmark. Its minimum is at (1, 1) inside a narrow curved valley that is easy to find but hard to follow.

```text
f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
```

```python
def rosenbrock(params):
    x, y = params
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_gradient(params):
    x, y = params
    df_dx = -2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x)
    df_dy = 200 * (y - x ** 2)
    return [df_dx, df_dy]
```

### Step 2: Vanilla gradient descent

```python
class GradientDescent:
    def __init__(self, lr=0.001):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]
```

### Step 3: Momentum update

This class implements the momentum rule. It becomes momentum **SGD** when `grads` comes from a randomly sampled example or mini-batch. In the Rosenbrock comparison, `grads` is the exact analytic gradient, so this run is deterministic momentum gradient descent.

```python
class SGDMomentum:
    def __init__(self, lr=0.001, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [0.0] * len(params)
        self.velocity = [
            self.momentum * v + g
            for v, g in zip(self.velocity, grads)
        ]
        return [p - self.lr * v for p, v in zip(params, self.velocity)]
```

### Step 4: Adam

```python
class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        self.m = [
            self.beta1 * m + (1 - self.beta1) * g
            for m, g in zip(self.m, grads)
        ]
        self.v = [
            self.beta2 * v + (1 - self.beta2) * g ** 2
            for v, g in zip(self.v, grads)
        ]

        m_hat = [m / (1 - self.beta1 ** self.t) for m in self.m]
        v_hat = [v / (1 - self.beta2 ** self.t) for v in self.v]

        return [
            p - self.lr * mh / (vh ** 0.5 + self.epsilon)
            for p, mh, vh in zip(params, m_hat, v_hat)
        ]
```

### Step 5: Run and compare

```python
def optimize(optimizer, func, grad_func, start, steps=5000):
    params = list(start)
    history = [params[:]]
    for _ in range(steps):
        grads = grad_func(params)
        params = optimizer.step(params, grads)
        history.append(params[:])
    return history

start = [-1.0, 1.0]

gd_history = optimize(GradientDescent(lr=0.0005), rosenbrock, rosenbrock_gradient, start)
sgd_history = optimize(SGDMomentum(lr=0.0001, momentum=0.9), rosenbrock, rosenbrock_gradient, start)
adam_history = optimize(Adam(lr=0.01), rosenbrock, rosenbrock_gradient, start)

for name, history in [("GD", gd_history), ("SGD+M", sgd_history), ("Adam", adam_history)]:
    final = history[-1]
    loss = rosenbrock(final)
    print(f"{name:6s} -> x={final[0]:.6f}, y={final[1]:.6f}, loss={loss:.8f}")
```

The exact ranking depends on learning rates, starting point, and step budget. With the values above, inspect the printed losses rather than treating one optimizer as inherently fastest. This toy deterministic problem tests update geometry; it does not reproduce the sampling noise of neural-network training.

## Use It

In practice, use PyTorch or JAX optimizers. They handle parameter groups, weight decay, gradient clipping, and GPU acceleration.

```python
import torch

model = torch.nn.Linear(784, 10)

sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = torch.optim.Adam(model.parameters(), lr=0.001)
adamw = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=100)
```

Starting heuristics to validate on your own training and validation metrics:

- Adam or AdamW at `lr=0.001` is a common baseline, not a universal optimum.
- Momentum SGD can be competitive when carefully tuned; it does not guarantee better final accuracy.
- AdamW is a common transformer choice because it decouples weight decay from Adam's adaptive gradient update.
- Schedules are common for long runs, but their usefulness and shape should be validated.
- If training is unstable, inspect gradient scale, data, precision, and implementation as well as lowering the learning rate. Slow training does not automatically mean the rate should be increased.

## Ship It

This lesson produces a prompt for choosing the right optimizer. See `outputs/prompt-optimizer-guide.md`.

The optimizer classes built here reappear in Phase 3 when we train a neural network from scratch.

## Exercises

1. **Learning rate sweep.** Run vanilla gradient descent on the Rosenbrock function with learning rates [0.0001, 0.0005, 0.001, 0.005, 0.01]. Plot or print the final loss after 5000 steps for each. Find the largest learning rate that still converges.

2. **Momentum comparison.** Run SGD with momentum values [0.0, 0.5, 0.9, 0.99] on the Rosenbrock function. Track the loss at every step. Which momentum value converges fastest? Which overshoots?

3. **Saddle point behavior.** Define the function `f(x, y) = x^2 - y^2` (a saddle point at the origin). Start at `(0.01, 0.01)` and compare vanilla GD, deterministic momentum, and Adam. The negative-curvature `y` direction drives the parameters away; this is not evidence of stochastic escape. Then start exactly at `(0, 0)` and explain why all three remain there with exact gradients.

4. **Implement learning rate decay.** Add an exponential decay schedule to the GradientDescent class: `lr = lr_0 * 0.999^step`. Compare convergence with and without decay on the Rosenbrock function.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Gradient descent | "Go downhill" | Update weights by subtracting the gradient scaled by the learning rate. The most basic optimizer. |
| Learning rate | "Step size" | A scalar that controls how far each update moves the weights. Too large causes divergence. Too small wastes compute. |
| Momentum | "Keep rolling" | Accumulate past gradients into a velocity vector. Dampens oscillations and accelerates movement through consistent directions. |
| SGD | "Random sampling" | Stochastic gradient descent. Compute gradient on a random subset instead of the full dataset. Almost always means mini-batch SGD in practice. |
| Mini-batch | "A chunk of data" | A small subset of training data (32-256 samples) used to estimate the gradient. Balances speed and gradient accuracy. |
| Adam | "The default optimizer" | Adaptive Moment Estimation. Tracks per-weight running averages of gradients and squared gradients to give each weight its own learning rate. |
| Bias correction | "Fix the cold start" | Adam's first and second moments are initialized to zero. Bias correction divides by (1 - beta^t) to compensate during early steps. |
| Learning rate schedule | "Change lr over time" | A function that adjusts the learning rate during training. Large steps early, small steps late. |
| Convex function | "No deceptive valley" | A function where every local minimum is global. Gradient-descent convergence still requires conditions such as a suitable learning rate and regularity of the objective. |
| Saddle point | "Flat but not a minimum" | A point where the gradient is zero but it is a minimum in some directions and a maximum in others. Common in high dimensions. |
| Loss landscape | "The terrain" | The loss function plotted over weight space. Visualized by slicing along two random directions. |
| Convergence | "Getting there" | The optimizer has reached a point where further steps do not meaningfully reduce the loss. |

## Further Reading

- [Sebastian Ruder: An overview of gradient descent optimization algorithms](https://ruder.io/optimizing-gradient-descent/) - comprehensive survey of all major optimizers
- [Why Momentum Really Works (Distill)](https://distill.pub/2017/momentum/) - interactive visualization of momentum dynamics
- [Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) - the original Adam paper, readable and short
- [Visualizing the Loss Landscape of Neural Nets (Li et al., 2018)](https://arxiv.org/abs/1712.09913) - the paper that showed sharp vs flat minima
