# Information Theory

> Information theory measures surprise. Loss functions are built on it.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 1, Lesson 06 (Probability)
**Time:** ~60 minutes

## Learning Objectives

- Compute entropy, cross-entropy, and KL divergence from scratch and explain their relationship
- Derive why minimizing cross-entropy loss is equivalent to maximizing log-likelihood
- Calculate mutual information between features and a target to rank feature importance
- Explain perplexity as the effective vocabulary size a language model chooses from

## The Problem

You call `CrossEntropyLoss()` in classification models. You see "perplexity" in language-model papers. You read about KL divergence in VAEs, distillation, and RLHF. These are closely related uses of probabilistic scoring rather than disconnected formulas.

Information theory gives you the language to reason about uncertainty, compression, and prediction. Claude Shannon introduced its modern mathematical foundation in 1948 to solve communication problems. Neural-network training is not literally message transmission through learned weights, but classification losses borrow the same mathematics used to score probabilistic codes.

Before the new vocabulary, recall three probability facts. A discrete random variable such as a class label can take outcomes \(x\), and its probability mass function \(p(x)\) assigns non-negative probabilities that sum to 1. An expected value is a probability-weighted average: \(\mathbb{E}[f(X)] = \sum_x p(x)f(x)\). Information theory applies that familiar average to the surprise of each outcome. Throughout this lesson, distributions are discrete; continuous variables require densities and slightly different entropy rules.

This lesson builds every formula from scratch so you see where they come from and why they work.

## The Concept

### Information Content (Surprise)

When something unlikely happens, it carries more information. A coin landing heads? Not surprising. A lottery win? Very surprising.

The self-information (or surprise) of observing outcome \(x\) with probability \(p(x)\) is:

```text
I(x) = -log(p(x))
```

Using log base 2 gives bits. Using natural log gives nats. The outcome must have positive probability; as \(p(x)\) approaches 0, its surprise approaches infinity. The logarithm makes independent surprises add: if two independent events occur, \(-\log(p_1p_2)=-\log p_1-\log p_2\).

```text
Event              Probability    Surprise (bits)
Fair coin heads    0.5            1.0
Rolling a 6        0.167          2.58
1-in-1000 event    0.001          9.97
Certain event      1.0            0.0
```

Certain events carry zero information. You already knew they would happen.

### Entropy (Average Surprise)

Entropy is the expected surprise across all possible outcomes of a distribution.

```text
H(P) = -sum( p(x) * log(p(x)) )  for all x
```

This is exactly an expected value: \(H(P)=\mathbb{E}_{x\sim P}[I(x)]\). By convention, a zero-probability term contributes 0 because \(\lim_{p\to0^+}p\log p=0\).

A fair coin has maximum entropy for a binary variable: 1 bit. A biased coin (99% heads) has low entropy: 0.08 bits. You already know what will happen, so each flip tells you almost nothing.

```text
Fair coin:    H = -(0.5 * log2(0.5) + 0.5 * log2(0.5)) = 1.0 bit
Biased coin:  H = -(0.99 * log2(0.99) + 0.01 * log2(0.01)) = 0.08 bits
```

Entropy measures uncertainty in a distribution. In Shannon's source-coding setting, it is the lower limit on the average number of bits per symbol for lossless coding, approached over long sequences; it is not a claim that every individual message uses exactly \(H(P)\) bits.

### Cross-Entropy (The Loss Function You Use Every Day)

Cross-entropy measures the average surprise when you use distribution Q to encode events that actually come from distribution P.

```text
H(P, Q) = -sum( p(x) * log(q(x)) )  for all x
```

\(P\) is the data-generating distribution and \(Q\) is the model distribution. Cross-entropy averages using \(P\), but scores each outcome using the probability assigned by \(Q\). If \(Q=P\), cross-entropy equals entropy; otherwise it is larger (assuming both are valid distributions over the same outcomes). If \(p(x)>0\) but \(q(x)=0\), the cross-entropy is infinite.

For one observed classification example, we represent its target as a one-hot empirical distribution: the observed class has mass 1 and the others have mass 0. This simplifies that example's cross-entropy to:

```text
H(P, Q) = -log(q(true_class))
```

The training loss averages this quantity across examples. Minimizing it raises the probability assigned to each observed correct class; it does not imply that the unknown population distribution itself is one-hot.

### KL Divergence (Not a Distance)

KL divergence measures how much extra surprise you get from using Q instead of P.

```text
D_KL(P || Q) = sum( p(x) * log(p(x) / q(x)) )  for all x
             = H(P, Q) - H(P)
```

Cross-entropy is entropy plus KL divergence. When \(P\) is fixed, minimizing \(H(P,Q)\) over \(Q\) is therefore equivalent to minimizing the forward divergence \(D_{KL}(P\|Q)\). Again, if \(p(x)>0\) where \(q(x)=0\), this divergence is infinite.

KL divergence is non-negative, but it is not symmetric: \(D_{KL}(P\|Q)\neq D_{KL}(Q\|P)\) in general. It also does not obey the triangle inequality, so calling it a distance is misleading. The order matters: \(P\) supplies the outcomes being averaged, while \(Q\) supplies the model probabilities.

### Mutual Information

Mutual information measures how much knowing one variable tells you about another.

For two variables, \(p(x,y)\) is their **joint distribution**: the probability that they take values \(x\) and \(y\) together. When \(p(x)>0\), \(p(y\mid x)=p(x,y)/p(x)\) is the **conditional distribution** after observing \(X=x\). The entropies of those distributions give the equivalent views below; the next two sections unpack them.

```text
I(X; Y) = H(X) - H(X|Y)
        = H(X) + H(Y) - H(X, Y)
```

If \(X\) and \(Y\) are independent, mutual information is zero. If one variable determines the other, the shared information equals the entropy of the determined variable. It equals the entropy of both only when they determine each other, such as identical discrete variables.

In feature selection, high estimated mutual information between a feature and the target suggests predictive signal. A low estimate does not prove a feature is noise: finite samples and poor discretization can hide dependence, and a feature may become useful only in combination with others.

### Conditional Entropy

H(Y|X) measures how much uncertainty remains about Y after you observe X.

```text
H(Y|X) = H(X,Y) - H(X)
```

Here \(H(Y|X)\) averages the entropy of the conditional distributions \(p(y\mid x)\) over possible observed values of \(X\). It is one number, not the uncertainty for one particular observation.

Two extremes:
- If X completely determines Y, then H(Y|X) = 0. Knowing X eliminates all uncertainty about Y. Example: X = temperature in Celsius, Y = temperature in Fahrenheit.
- If X tells you nothing about Y, then H(Y|X) = H(Y). Knowing X does not reduce your uncertainty at all. Example: X = coin flip, Y = tomorrow's weather.

Conditional entropy is always non-negative and never exceeds H(Y):

```text
0 <= H(Y|X) <= H(Y)
```

In decision trees, information gain is \(H(Y)-H(Y\mid\text{split})\). A greedy tree chooses among candidate splits using this or a related impurity criterion; it does not generally choose an entire raw feature solely by its population conditional entropy.

### Joint Entropy

H(X,Y) is the entropy of the joint distribution of X and Y together.

```text
H(X,Y) = -sum sum p(x,y) * log(p(x,y))   for all x, y
```

Key property:

```text
H(X,Y) <= H(X) + H(Y)
```

Equality holds when \(X\) and \(Y\) are independent. If they share information, the joint entropy is less than the sum of individual entropies. The difference \(H(X)+H(Y)-H(X,Y)\) is exactly the mutual information. The diagram below is a bookkeeping mnemonic for these identities, not a literal Venn diagram of sets.

```mermaid
graph TD
    subgraph "Entropy bookkeeping"
        direction LR
        HX["H(X)"]
        HY["H(Y)"]
        MI["I(X;Y)<br/>Mutual<br/>Information"]
        HXgY["H(X|Y)<br/>= H(X) - I(X;Y)"]
        HYgX["H(Y|X)<br/>= H(Y) - I(X;Y)"]
        HXY["H(X,Y) = H(X) + H(Y) - I(X;Y)"]
    end

    HXgY --- MI
    MI --- HYgX
    HX -.- HXgY
    HX -.- MI
    HY -.- MI
    HY -.- HYgX
    HXY -.- HXgY
    HXY -.- MI
    HXY -.- HYgX
```

The relationships:
- H(X,Y) = H(X) + H(Y|X) = H(Y) + H(X|Y)
- I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)
- H(X,Y) = H(X) + H(Y) - I(X;Y)

### Mutual Information (Deep Dive)

Mutual information I(X;Y) quantifies how much knowing one variable reduces uncertainty about the other.

```text
I(X;Y) = H(X) - H(X|Y)
       = H(Y) - H(Y|X)
       = H(X) + H(Y) - H(X,Y)
       = sum sum p(x,y) * log(p(x,y) / (p(x) * p(y)))
```

Properties:
- I(X;Y) >= 0 always. On average, observing one variable cannot increase uncertainty about the other, even though a particular observation can be surprising.
- I(X;Y) = 0 if and only if X and Y are independent.
- I(X;Y) = I(Y;X). It is symmetric, unlike KL divergence.
- I(X;X) = H(X). A variable shares all its information with itself.

**Mutual information for feature selection.** In ML, you want features that are informative about the target. Mutual information gives you a principled way to rank features:

1. For each feature X_i, compute I(X_i; Y) where Y is the target variable.
2. Rank features by MI score.
3. Keep the top k features.

At the population level, mutual information detects any statistical dependence, including nonlinear and non-monotonic relationships. Pearson correlation measures linear association; zero Pearson correlation does not imply independence. In finite data, MI must be estimated and the result depends on the estimator, binning, and sample size. Ranking features one at a time also misses interactions and can select redundant features.

| Method | Detects | Computational cost | Handles categorical? |
|--------|---------|-------------------|---------------------|
| Pearson correlation | Linear relationships | O(n) | No |
| Spearman correlation | Monotonic relationships | O(n log n) | No |
| Mutual information | Any statistical dependency in principle | Estimator-dependent | Yes, with an appropriate estimator |

### Label Smoothing and Cross-Entropy

Standard classification commonly represents each observed label as a hard target such as [0, 0, 1, 0]. That target vector has entropy 0. Label smoothing replaces it with a soft target:

```text
soft_target = (1 - epsilon) * hard_target + epsilon / num_classes
```

With epsilon = 0.1 and 4 classes:
- Hard target:  [0, 0, 1, 0]
- Soft target:  [0.025, 0.025, 0.925, 0.025]

From an information theory perspective, label smoothing increases the entropy of the target representation. That injected uncertainty is a modeling choice, not a claim that the real label-generating process has exactly that distribution.

Why this can help:
- Prevents the model from driving logits to extreme values (infinite logits would be needed to perfectly match a one-hot target under cross-entropy)
- Acts as regularization: the model cannot be 100% confident
- Can improve calibration and generalization, although neither is guaranteed

The cross-entropy loss with label smoothing becomes:

```text
L = (1 - epsilon) * CE(hard_target, prediction) + epsilon * H(U, prediction)
```

Here \(U\) is the uniform target distribution and \(H(U,Q)=-\sum_k U_k\log Q_k\) is cross-entropy, not the entropy of the prediction. Since \(H(U,Q)=H(U)+D_{KL}(U\|Q)\), this term discourages extremely small probabilities across non-target classes. Frameworks use more than one smoothing convention, so check whether their \(\epsilon\) mass is spread over all classes or only incorrect classes.

### Why Cross-Entropy Is THE Classification Loss

Three perspectives, same conclusion.

**Information theory view.** Under the coding interpretation, cross-entropy is the expected code length when data follows \(P\) but the code is designed for \(Q\). The extra expected length over the optimal code for \(P\) is \(D_{KL}(P\|Q)\).

**Maximum likelihood view.** For N training samples with true classes y_i:

```text
Likelihood              = product( q_theta(y_i | x_i) )
Log-likelihood          = sum( log(q_theta(y_i | x_i)) )
Negative log-likelihood = -sum( log(q_theta(y_i | x_i)) )
```

This product uses the standard assumption that training examples are conditionally independent given the model parameters \(\theta\). For one-hot targets, the summed negative log-likelihood is the summed cross-entropy, and their means differ from their sums only by the constant factor \(1/N\). Thus minimizing either is equivalent to maximizing likelihood. With soft targets, cross-entropy is not simply the NLL of a single observed class.

**Gradient view.** For softmax logits with categorical cross-entropy, the gradient with respect to each logit is \(q_k-p_k\). That simple expression is specific to this softmax-plus-cross-entropy combination.

### Bits vs Nats

The only difference is the log base.

```text
log base 2   -> bits      (information theory tradition)
log base e   -> nats      (machine learning convention)
log base 10  -> hartleys  (rarely used)
```

1 nat = 1/ln(2) bits = 1.4427 bits. PyTorch and TensorFlow use natural log (nats) by default.

### Perplexity

For a token sequence of length \(T\), perplexity is the exponential of the model's **mean negative log-likelihood per token**. Equivalently, it is the exponential of empirical one-hot cross-entropy, using the matching log base.

```text
Perplexity = 2^H(P,Q)   (if using bits)
Perplexity = e^H(P,Q)   (if using nats)
Sequence PPL = exp( -(1/T) * sum_t log q(token_t | earlier_tokens) )
```

A perplexity of 50 has the same average log-loss as uniform prediction among 50 choices. This is an interpretation of the average score, not a claim that exactly 50 tokens are plausible at every step. Lower is better on the same evaluation data, but perplexities are not directly comparable across different tokenizers, vocabularies, context handling, or preprocessing.

```figure
entropy-kl
```

## Build It

### Step 1: Information content and entropy

```python
import math

def information_content(p, base=2):
    if base <= 1:
        raise ValueError("log base must be greater than 1")
    if p < 0 or p > 1:
        raise ValueError("probability must be between 0 and 1")
    if p == 0:
        return float('inf')
    return -math.log(p) / math.log(base)

def entropy(probs, base=2):
    if any(p < 0 or p > 1 for p in probs) or not math.isclose(sum(probs), 1.0):
        raise ValueError("probabilities must be non-negative and sum to 1")
    return sum(
        p * information_content(p, base)
        for p in probs if p > 0
    )

fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
fair_die = [1/6] * 6

print(f"Fair coin entropy:   {entropy(fair_coin):.4f} bits")
print(f"Biased coin entropy: {entropy(biased_coin):.4f} bits")
print(f"Fair die entropy:    {entropy(fair_die):.4f} bits")
```

### Step 2: Cross-entropy and KL divergence

```python
def cross_entropy(p, q, base=2):
    if base <= 1:
        raise ValueError("log base must be greater than 1")
    if len(p) != len(q):
        raise ValueError("p and q must describe the same outcomes")
    if any(x < 0 or x > 1 for x in p + q):
        raise ValueError("probabilities must be between 0 and 1")
    if not math.isclose(sum(p), 1.0) or not math.isclose(sum(q), 1.0):
        raise ValueError("each distribution must sum to 1")
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            total += pi * (-math.log(qi) / math.log(base))
    return total

def kl_divergence(p, q, base=2):
    return cross_entropy(p, q, base) - entropy(p, base)

true_dist = [0.7, 0.2, 0.1]
good_model = [0.6, 0.25, 0.15]
bad_model = [0.1, 0.1, 0.8]

print(f"Entropy of true dist:     {entropy(true_dist):.4f} bits")
print(f"CE (good model):          {cross_entropy(true_dist, good_model):.4f} bits")
print(f"CE (bad model):           {cross_entropy(true_dist, bad_model):.4f} bits")
print(f"KL divergence (good):     {kl_divergence(true_dist, good_model):.4f} bits")
print(f"KL divergence (bad):      {kl_divergence(true_dist, bad_model):.4f} bits")
```

### Step 3: Cross-entropy as classification loss

```python
def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def cross_entropy_loss(true_class, logits):
    probs = softmax(logits)
    return -math.log(probs[true_class])

logits = [2.0, 1.0, 0.1]
true_class = 0

probs = softmax(logits)
loss = cross_entropy_loss(true_class, logits)

print(f"Logits:      {logits}")
print(f"Softmax:     {[f'{p:.4f}' for p in probs]}")
print(f"True class:  {true_class}")
print(f"Loss:        {loss:.4f} nats")
print(f"Perplexity:  {math.exp(loss):.2f}")
```

### Step 4: Cross-entropy equals negative log-likelihood

```python
import random

random.seed(42)

n_samples = 1000
n_classes = 3
true_labels = [random.randint(0, n_classes - 1) for _ in range(n_samples)]
model_logits = [[random.gauss(0, 1) for _ in range(n_classes)] for _ in range(n_samples)]

ce_loss = sum(
    cross_entropy_loss(label, logits)
    for label, logits in zip(true_labels, model_logits)
) / n_samples

nll = -sum(
    math.log(softmax(logits)[label])
    for label, logits in zip(true_labels, model_logits)
) / n_samples

print(f"Cross-entropy loss:      {ce_loss:.6f}")
print(f"Negative log-likelihood: {nll:.6f}")
print(f"Difference:              {abs(ce_loss - nll):.2e}")
```

### Step 5: Mutual information

```python
def mutual_information(joint_probs, base=2):
    rows = len(joint_probs)
    cols = len(joint_probs[0])

    margin_x = [sum(joint_probs[i][j] for j in range(cols)) for i in range(rows)]
    margin_y = [sum(joint_probs[i][j] for i in range(rows)) for j in range(cols)]

    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint_probs[i][j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (margin_x[i] * margin_y[j])) / math.log(base)
    return mi

independent = [[0.25, 0.25], [0.25, 0.25]]
dependent = [[0.45, 0.05], [0.05, 0.45]]

print(f"MI (independent): {mutual_information(independent):.4f} bits")
print(f"MI (dependent):   {mutual_information(dependent):.4f} bits")
```

## Use It

The same concepts using NumPy, the way you will use them in practice:

```python
import numpy as np

def np_entropy(p):
    p = np.asarray(p, dtype=float)
    mask = p > 0
    result = np.zeros_like(p)
    result[mask] = p[mask] * np.log(p[mask])
    return -result.sum()

def np_cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return -(p[mask] * np.log(q[mask])).sum()

def np_kl_divergence(p, q):
    return np_cross_entropy(p, q) - np_entropy(p)

true = np.array([0.7, 0.2, 0.1])
pred = np.array([0.6, 0.25, 0.15])
print(f"Entropy:    {np_entropy(true):.4f} nats")
print(f"Cross-ent:  {np_cross_entropy(true, pred):.4f} nats")
print(f"KL div:     {np_kl_divergence(true, pred):.4f} nats")
```

You built the mathematical core of what `torch.nn.CrossEntropyLoss()` computes for one-hot targets: log-softmax followed by negative log-likelihood. Production implementations fuse these operations for numerical stability and support batching, weighting, ignored labels, and reductions. A falling training loss means the model assigns more probability to observed labels; whether it generalizes still requires validation data.

## Exercises

1. Compute the entropy of the English alphabet assuming uniform distribution (26 letters). Then estimate it using actual letter frequencies. Which is higher and why?

2. A model outputs logits [5.0, 2.0, 0.5] for a sample with true class 1. Compute the cross-entropy loss by hand, then verify with your `cross_entropy_loss` function. Can finite logits give exactly zero loss, or only approach it?

3. Show that KL divergence is not symmetric. Pick two distributions P and Q and compute D_KL(P || Q) and D_KL(Q || P). Explain why they differ.

4. Build a function that computes perplexity for a sequence of token predictions. Given a list of (true_token_index, predicted_logits) pairs, return the perplexity of the sequence.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Information content | "Surprise" | The number of bits (or nats) needed to encode an event: -log(p) |
| Entropy | "Randomness" | The average surprise across all outcomes of a distribution. Measures irreducible uncertainty. |
| Cross-entropy | "The loss function" | Average surprise when using model distribution Q to encode events from true distribution P. |
| KL divergence | "Distance between distributions" | Extra expected bits or nats from scoring P with Q. Equals cross-entropy minus entropy; it is asymmetric and not a distance metric. |
| Mutual information | "How related are X and Y" | Reduction in uncertainty about X from knowing Y. Zero means independent. |
| Softmax | "Turn logits into probabilities" | Exponentiate and normalize. Maps any real-valued vector to a valid probability distribution. |
| Perplexity | "How confused the model is" | Exponential of mean token NLL. An effective branching-factor analogy whose value depends on tokenization and evaluation setup. |
| Bits | "Shannon's unit" | Information measured with log base 2. One bit resolves one fair coin flip. |
| Nats | "ML's unit" | Information measured with natural log. Used by PyTorch and TensorFlow by default. |
| Negative log-likelihood | "NLL loss" | Equal to categorical cross-entropy for one-hot observed labels. Minimizing it maximizes the likelihood assigned to the observed training labels. |

## Further Reading

- [Shannon 1948: A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) - the original paper, still readable
- [Visual Information Theory (Chris Olah)](https://colah.github.io/posts/2015-09-Visual-Information/) - best visual explanation of entropy and KL divergence
- [PyTorch CrossEntropyLoss docs](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) - how the framework implements what you just built
