# Probability and Distributions

> Probability is the language AI uses to express uncertainty.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~75 minutes

## Learning Objectives

- Implement PMFs and PDFs from scratch for Bernoulli, categorical, Poisson, uniform, and normal distributions
- Compute expected value, variance, and use the Central Limit Theorem to explain why Gaussians dominate
- Build softmax and log-softmax functions with the numerical stability trick (subtract max logit)
- Calculate cross-entropy loss from logits and connect it to negative log-likelihood

## The Problem

A classifier outputs `[0.03, 0.91, 0.06]`. A language model picks the next word from 50,000 candidates. A diffusion model generates images by sampling from learned distributions. All of these are probability in action.

Many AI systems turn scores into probability distributions: classifiers distribute probability across labels, and language models distribute it across possible next tokens. Probabilistic losses such as cross-entropy reward the model for assigning more probability to observed outcomes. Not every model output is probabilistic and not every loss compares distributions, but probability is the main language for reasoning about uncertainty, noisy data, and generated outputs.

## The Concept

### Events, Sample Spaces, and Probability

An **experiment** is a repeatable uncertain process, such as flipping a coin. The sample space \(S\) is the set of all mutually exclusive possible outcomes. An **event** is any subset of \(S\): it may contain one outcome ("roll a 2") or several ("roll an even number"). A probability function assigns numbers to events, not directly to vague statements.

```text
Coin flip:
  S = {H, T}
  P(H) = 0.5,  P(T) = 0.5

Single die roll:
  S = {1, 2, 3, 4, 5, 6}
  P(even) = P({2, 4, 6}) = 3/6 = 0.5
```

Three axioms define all of probability:

1. \(P(A) \ge 0\) for any event \(A\).
2. \(P(S) = 1\): some outcome in the sample space occurs.
3. \(P(A \cup B) = P(A) + P(B)\) when \(A\) and \(B\) are disjoint, meaning they cannot both occur. More generally, \(P(A \cup B)=P(A)+P(B)-P(A\cap B)\).

Everything else (Bayes' theorem, expectations, distributions) follows from these three rules.

### Conditional Probability and Independence

\(P(A\mid B)\) is the probability of \(A\) after restricting attention to cases where \(B\) happened. The denominator requires \(P(B)>0\).

```text
P(A|B) = P(A and B) / P(B)

Example: deck of cards
  P(King | Face card) = P(King and Face card) / P(Face card)
                      = (4/52) / (12/52)
                      = 4/12 = 1/3
```

Two events are independent when conditioning on one does not change the probability of the other:

```text
Independent:   P(A|B) = P(A)
Equivalent to: P(A and B) = P(A) * P(B)
```

These equations describe independence; they are not the same as conditional probability itself. Separate coin flips are independent when the coin-tossing process does not connect them. Drawing cards without replacement is not independent because the first draw changes the deck for the second.

Rearranging the conditional-probability definition gives Bayes' theorem:

\[
P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}.
\]

It updates a prior probability \(P(A)\) using how compatible the evidence \(B\) is with \(A\). In AI, the same pattern appears whenever a system updates uncertainty after observing data.

### Probability Mass Functions vs Probability Density Functions

A **random variable** \(X\) converts each outcome into a number that can be analyzed. For a die roll, \(X\) might be the face value; for a classifier, \(X\) might be the predicted class index. Discrete random variables have a probability mass function (PMF). Each possible value has a probability that can be read directly.

```text
PMF: P(X = k)

Fair die:
  P(X = 1) = 1/6
  P(X = 2) = 1/6
  ...
  P(X = 6) = 1/6

  Sum of all probabilities = 1
```

Continuous random variables have a probability density function (PDF). The density at a single point is not a probability: for a continuous variable, \(P(X=x)=0\), even where \(f(x)>0\). Probability is area under the density over an interval.

```text
PDF: f(x)

P(a <= X <= b) = integral of f(x) from a to b

f(x) can be greater than 1 (density, not probability)
integral from -inf to +inf of f(x) dx = 1
```

This distinction matters in ML. A softmax classifier parameterizes a categorical PMF over discrete labels. A VAE commonly parameterizes a density over a continuous latent vector. The probability of a class can be read from a PMF; the probability that a continuous latent falls in a region must be obtained by integrating its density over that region.

### Common Distributions

**Bernoulli:** one trial, two outcomes encoded as 0 and 1. A binary classifier can use it to model the conditional distribution of a label given an input.

```text
P(X = 1) = p
P(X = 0) = 1 - p
Mean = p,  Variance = p(1-p)
```

**Categorical:** one trial with one of \(k\) mutually exclusive outcomes. A softmax vector supplies its parameters in multi-class classification.

```text
P(X = i) = p_i,  where sum of p_i = 1
Example: P(cat) = 0.7,  P(dog) = 0.2,  P(bird) = 0.1
```

**Uniform:** equal mass for each discrete outcome, or constant density over a continuous interval. Uniform distributions are one option for randomized initialization and sampling, although initialization bounds are chosen to control activation variance rather than merely to make values "random."

```text
Discrete: P(X = k) = 1/n for k in {1, ..., n}
Continuous: f(x) = 1/(b-a) for x in [a, b]
```

**Normal (Gaussian):** the bell curve. It is parameterized by mean \(\mu\), which sets its center, and variance \(\sigma^2\), which sets its spread. The standard deviation is \(\sigma>0\).

```text
f(x) = (1 / sqrt(2*pi*sigma^2)) * exp(-(x - mu)^2 / (2*sigma^2))

Standard normal: mu = 0, sigma = 1
  68% of data within 1 sigma
  95% within 2 sigma
  99.7% within 3 sigma
```

**Poisson:** counts events in a fixed interval when events occur independently at an approximately constant rate \(\lambda\). It is often used for arrivals or occurrences; "rare" is a common motivating case, not a requirement of the distribution.

```text
P(X = k) = (lambda^k * e^(-lambda)) / k!
Mean = lambda,  Variance = lambda
```

### Expected Value and Variance

Expected value is the long-run average value predicted by a distribution, not necessarily a value the variable can actually take. For example, the expected value of a fair die is 3.5 even though no roll equals 3.5.

```text
Discrete:   E[X] = sum of x_i * P(X = x_i)
Continuous: E[X] = integral of x * f(x) dx
```

Variance measures the expected squared distance from the mean. Squaring prevents positive and negative deviations from cancelling and penalizes larger deviations more strongly.

```text
Var(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2
Standard deviation = sqrt(Var(X))
```

In ML, the training objective is commonly an expectation of per-example loss under the data distribution, estimated by a finite dataset or mini-batch average. Variance describes spread in a specified random quantity: high mini-batch gradient variance can make updates noisy, but "model variance" can also mean sensitivity to the training sample, which is a different concept.

### Joint and Marginal Distributions

A joint distribution \(P(X,Y)\) describes how two random variables behave together. Each cell below is an intersection such as \(P(X=0,Y=1)\), not a conditional probability.

Joint PMF example (X = weather, Y = umbrella):

| | Y=0 (no umbrella) | Y=1 (umbrella) | Marginal P(X) |
|---|---|---|---|
| X=0 (sun) | 0.40 | 0.10 | P(X=0) = 0.50 |
| X=1 (rain) | 0.05 | 0.45 | P(X=1) = 0.50 |
| **Marginal P(Y)** | P(Y=0) = 0.45 | P(Y=1) = 0.55 | 1.00 |

The marginal distribution ignores one variable by summing its joint probabilities. For continuous variables, the corresponding operation is integration rather than summation:

```text
P(X = x) = sum over all y of P(X = x, Y = y)
f_X(x) = integral of f_XY(x, y) over all y
```

The row and column totals in the table above are the marginals. A conditional distribution instead selects a row or column and renormalizes it; for example, \(P(Y=y\mid X=x)=P(X=x,Y=y)/P(X=x)\). If \(X\) and \(Y\) are independent, every joint entry factors as \(P(X=x)P(Y=y)\).

### Why the Normal Distribution Shows Up Everywhere

The Central Limit Theorem (CLT) concerns the **distribution of repeated sums or averages**, not the shape of the original observations. In its common form, if \(X_1,\ldots,X_n\) are independent, identically distributed variables with finite mean \(\mu\) and finite, nonzero variance \(\sigma^2\), then the standardized sample mean approaches a standard normal distribution as \(n\) grows:

```text
(mean(X_1, ..., X_n) - mu) / (sigma / sqrt(n))  ->  Normal(0, 1)

Roll 1 die:  uniform distribution (flat)
Average of 2 dice:  triangular (peaked)
Average of 30 dice: nearly perfect bell curve
```

The approximation improves with sample size, but it is not literally true for every starting distribution or dependence pattern. Heavy-tailed distributions with infinite variance and strongly dependent samples require different results.

This helps explain why:

- Measurement errors can be approximately normal when they combine many small, weakly dependent sources.
- Aggregated statistics in large data pipelines are often modeled as approximately normal.
- Mini-batch gradient noise is sometimes approximated as normal, although correlations, small batches, and heavy tails can make that approximation poor.
- Among continuous distributions on the real line with a fixed mean and variance, the normal distribution has maximum differential entropy.

Neural-network weights are often initialized from normal **or uniform** distributions because their scale can be selected to preserve activation and gradient variance. That choice is an initialization design argument, not a direct consequence of the CLT.

### Log Probabilities

For a sequence model, the chain rule factors a joint probability into conditional probabilities:

\[
P(w_1,\ldots,w_n)=\prod_{t=1}^{n}P(w_t\mid w_1,\ldots,w_{t-1}).
\]

Multiplying many small floating-point values can underflow to zero even when the mathematical probability is merely very small.

```text
P(sentence) = P(word1) * P(word2 | word1) * ... * P(word_n | earlier words)
            = 0.01 * 0.003 * 0.02 * ...
            -> eventually 0.0 in finite-precision arithmetic
```

Log probabilities fix this. Multiplications become additions.

```text
log P(sentence) = log P(word1) + log P(word2 | word1) + ...
                = -4.6 + -5.8 + -3.9 + ...
                -> finite number (no underflow)
```

Rules:

- log(a * b) = log(a) + log(b)
- finite log probabilities are always <= 0 for \(0<P\le1\); \(\log 0=-\infty\)
- More negative = less likely
- For a one-hot target, cross-entropy loss is the negative log probability assigned to the correct class

### Softmax as a Probability Distribution

For a mutually exclusive multi-class prediction, a neural network can output one real-valued score, or **logit**, per class. Softmax converts those scores into the parameters of a categorical distribution. The resulting numbers are the model's probabilities; they need not be well calibrated estimates of real-world frequencies.

```text
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)

Properties:
  - For finite logits, all outputs are in (0, 1)
  - All outputs sum to 1
  - Preserves relative ordering of inputs
  - Adding the same constant to every logit leaves the output unchanged
  - Differences between logits determine probability ratios
```

The softmax trick: subtract the max logit before exponentiating to prevent overflow.

```text
z = [100, 101, 102]
exp(102) = overflow in common float32 arithmetic

z_shifted = z - max(z) = [-2, -1, 0]
exp(0) = 1  (safe)

Same result, no overflow.
```

Subtracting the maximum works because the common factor \(\exp(-\max(z))\) cancels between numerator and denominator. Log-softmax computes log probabilities through the stable log-sum-exp expression, avoiding a separate `softmax` followed by `log`. PyTorch's cross-entropy operation combines the equivalent computations internally.

For an observed class \(y\), the model's likelihood is \(p_y\). Minimizing negative log-likelihood, \(-\log p_y\), is exactly cross-entropy with a one-hot target. For a general target distribution \(q\), cross-entropy is \(-\sum_i q_i\log p_i\). It measures predictive fit, but it is not a symmetric distance: swapping \(p\) and \(q\) can change the value.

### Sampling

Sampling means drawing outcomes so that, over many draws, their frequencies follow a specified distribution. It is different from choosing the maximum-probability outcome: argmax is deterministic, while sampling preserves uncertainty.

In ML:

- Dropout randomly samples which neurons to zero out
- Data augmentation samples random transformations
- Language models sample the next token from the predicted distribution
- Diffusion models sample noise and progressively denoise

For a categorical distribution, sampling can be implemented by placing probabilities end to end on the interval \([0,1)\), drawing a uniform number, and selecting the interval it lands in. Other distributions may require inverse transform sampling or rejection sampling. The reparameterization trick used in VAEs serves a different purpose: it rewrites a random sample so gradients can flow through its distribution parameters during training.

Language models commonly adjust randomness before sampling with a temperature \(T>0\): they sample from \(\operatorname{softmax}(z/T)\). Lower temperatures sharpen the distribution toward its largest logits; higher temperatures flatten it. Temperature changes the distribution, while the random draw chooses one outcome from it.

```figure
gaussian-pdf
```

## Build It

### Step 1: Probability basics

```python
import math
import random

def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def combinations(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k))

def conditional_probability(p_a_and_b, p_b):
    if p_b <= 0:
        raise ValueError("P(B) must be positive")
    return p_a_and_b / p_b

p_king_given_face = conditional_probability(4/52, 12/52)
print(f"P(King | Face card) = {p_king_given_face:.4f}")
```

### Step 2: PMF and PDF from scratch

```python
def bernoulli_pmf(k, p):
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    if k == 1:
        return p
    if k == 0:
        return 1 - p
    return 0.0

def categorical_pmf(k, probs):
    if any(p < 0 for p in probs) or not math.isclose(sum(probs), 1.0):
        raise ValueError("probabilities must be nonnegative and sum to 1")
    if not isinstance(k, int) or not 0 <= k < len(probs):
        return 0.0
    return probs[k]

def poisson_pmf(k, lam):
    if k < 0 or int(k) != k:
        return 0.0
    if lam < 0:
        raise ValueError("lambda must be nonnegative")
    k = int(k)
    return (lam ** k) * math.exp(-lam) / factorial(k)

def uniform_pdf(x, a, b):
    if b <= a:
        raise ValueError("b must be greater than a")
    if a <= x <= b:
        return 1.0 / (b - a)
    return 0.0

def normal_pdf(x, mu, sigma):
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    coeff = 1.0 / (sigma * math.sqrt(2 * math.pi))
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * math.exp(exponent)
```

### Step 3: Expected value and variance

```python
def expected_value(values, probabilities):
    if len(values) != len(probabilities):
        raise ValueError("values and probabilities must have equal length")
    if any(p < 0 for p in probabilities) or not math.isclose(sum(probabilities), 1.0):
        raise ValueError("probabilities must be nonnegative and sum to 1")
    return sum(v * p for v, p in zip(values, probabilities))

def variance(values, probabilities):
    mu = expected_value(values, probabilities)
    return sum(p * (v - mu) ** 2 for v, p in zip(values, probabilities))

die_values = [1, 2, 3, 4, 5, 6]
die_probs = [1/6] * 6
mu = expected_value(die_values, die_probs)
var = variance(die_values, die_probs)
print(f"Die: E[X] = {mu:.4f}, Var(X) = {var:.4f}, SD = {var**0.5:.4f}")
```

### Step 4: Sampling from distributions

```python
def sample_bernoulli(p, n=1):
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    return [1 if random.random() < p else 0 for _ in range(n)]

def sample_categorical(probs, n=1):
    if any(p < 0 for p in probs) or not math.isclose(sum(probs), 1.0):
        raise ValueError("probabilities must be nonnegative and sum to 1")
    cumulative = []
    total = 0
    for p in probs:
        total += p
        cumulative.append(total)
    samples = []
    for _ in range(n):
        r = random.random()
        for i, c in enumerate(cumulative):
            if r < c:
                samples.append(i)
                break
    return samples

def sample_normal_box_muller(mu, sigma, n=1):
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    samples = []
    for _ in range(n):
        # random.random() can return 0, where log is undefined.
        u1 = 1.0 - random.random()
        u2 = random.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        samples.append(mu + sigma * z)
    return samples
```

### Step 5: Softmax and log probabilities

```python
def softmax(logits):
    if not logits:
        raise ValueError("logits must not be empty")
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    exps = [math.exp(z) for z in shifted]
    total = sum(exps)
    return [e / total for e in exps]

def log_softmax(logits):
    if not logits:
        raise ValueError("logits must not be empty")
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = max_logit + math.log(sum(math.exp(z) for z in shifted))
    return [z - log_sum_exp for z in logits]

def cross_entropy_loss(logits, target_index):
    log_probs = log_softmax(logits)
    return -log_probs[target_index]
```

### Step 6: Central Limit Theorem demonstration

```python
def demonstrate_clt(dist_fn, sample_size, n_repetitions):
    """Repeat an experiment and return its sample mean each time."""
    averages = []
    for _ in range(n_repetitions):
        samples = [dist_fn() for _ in range(sample_size)]
        averages.append(sum(samples) / len(samples))
    return averages
```

### Step 7: Visualization

The registered `gaussian-pdf` figure above plots the PDF. Remember that the height of the curve is density; an interval's probability is the area beneath it. The complete lesson code generates its visualization from the same `normal_pdf` implementation.

Full implementations with all visualizations are in `code/probability.py`.

## Use It

NumPy provides vectorized sampling and array operations. The stable softmax is still only a few lines:

```python
import numpy as np

generator = np.random.default_rng(seed=42)
samples = generator.normal(loc=0.0, scale=1.0, size=10_000)
print(f"Mean: {np.mean(samples):.4f}, Std: {np.std(samples):.4f}")

logits = np.array([2.0, 1.0, 0.1])
shifted = logits - np.max(logits)
log_sum_exp = np.log(np.exp(shifted).sum())
log_probs = shifted - log_sum_exp
probs = np.exp(log_probs)
print(f"Softmax: {probs}")
print(f"Log-softmax: {log_probs}")
```

You built these from scratch. Now you know what the library calls are doing.

## Exercises

1. Implement inverse transform sampling for the exponential distribution. Verify by sampling 10,000 values and comparing the histogram to the true PDF.

2. Build a joint distribution table for two loaded dice rolled independently. Compute the marginals and verify that each joint entry factors into their product. Then construct one dependent example and show where the factorization fails.

3. Compute the cross-entropy loss for a 5-class classifier that outputs logits `[2.0, 0.5, -1.0, 3.0, 0.1]` when the correct class is index 3. Then verify your answer with PyTorch's `nn.CrossEntropyLoss`.

4. Write a function that takes several candidate sequences (each represented by a list of token log probabilities) and returns the sequence with the largest total log probability. Also convert its total back to raw probability. Test with 50-token sequences and observe when raw-probability multiplication becomes numerically fragile.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Sample space | "All the possibilities" | The set S of every possible outcome of an experiment |
| Random variable | "A random number" | A function that maps each outcome in the sample space to a numerical value |
| PMF | "The probability function" | A function that gives the exact probability of each discrete outcome, summing to 1 |
| PDF | "The probability curve" | A density function for continuous variables. Integrate it over an interval to get probability |
| Conditional probability | "Probability given something" | P(A\|B) = P(A and B) / P(B) when P(B) > 0; it restricts attention to cases where B occurred |
| Independence | "They don't affect each other" | P(A and B) = P(A) * P(B). Observing one does not change the probability of the other |
| Expected value | "The average" | The probability-weighted long-run average; training objectives are often expected per-example losses |
| Variance | "How spread out" | The expected squared deviation from the mean of a specified random variable |
| Normal distribution | "The bell curve" | A continuous distribution determined by mean and variance; it often models aggregated effects and noise |
| Central Limit Theorem | "Averages become normal" | Under conditions such as independence and finite variance, a standardized sum or mean approaches a normal distribution |
| Joint distribution | "Two variables together" | P(X, Y) describes the probability of every combination of X and Y outcomes |
| Marginal distribution | "Sum out the other variable" | P(X) = sum_y P(X, Y). Recovers one variable's distribution from the joint |
| Log probability | "Log of the probability" | log P(x). Turns products into sums, preventing numerical underflow in long sequences |
| Softmax | "Turn scores into probabilities" | softmax(z_i) = exp(z_i) / sum(exp(z_j)). Maps real-valued logits to a valid probability distribution |
| Cross-entropy | "The loss function" | -sum(p_true * log(p_predicted)); for one-hot targets it is the negative log-likelihood of the observed class |
| Logits | "Raw model outputs" | Unnormalized class scores before softmax; differences between logits determine probability ratios |
| Sampling | "Drawing random values" | Drawing outcomes according to a distribution rather than always choosing its maximum |

## Further Reading

- [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) - visual proof of why averages become normal
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf) - concise reference covering everything here and more
- [The Log-Sum-Exp Trick](https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/) - why numerical stability matters and how to achieve it
