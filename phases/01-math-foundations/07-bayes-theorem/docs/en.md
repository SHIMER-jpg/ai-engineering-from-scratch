# Bayes' Theorem

> Probability is about what you expect. Bayes' theorem is about what you learn.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lesson 06 (Probability Fundamentals)
**Time:** ~75 minutes

## Learning Objectives

- Apply Bayes' theorem to compute posterior probabilities from priors, likelihoods, and evidence
- Build a Naive Bayes text classifier from scratch with Laplace smoothing and log-space computation
- Compare MLE and MAP estimation and explain how MAP corresponds to L2 regularization
- Implement sequential Bayesian updating using Beta-Binomial conjugate priors for A/B testing

## The Problem

A medical test catches 99% of sick people and has a 1% false-positive rate. You test positive. What are the chances you actually have the disease?

Most people say 99%. The real answer depends on how rare the disease is. If 1 in 10,000 people have it, a positive result only gives you about a 1% chance of being sick. Among people who test positive, the other roughly 99% are false alarms from healthy people. This is the **base-rate effect**: even a small false-positive rate can generate many false alarms when healthy people vastly outnumber sick people.

This is not a trick question. It is Bayes' theorem. Bayesian spam filters, probabilistic diagnostic systems, and many uncertainty-aware ML methods use this reasoning: start with a prior belief, observe evidence, and update. Not every system is Bayesian, but every probabilistic classifier must still distinguish `P(evidence|class)` from `P(class|evidence)`.

If you build ML systems without understanding this, you will misinterpret model outputs, set bad thresholds, and ship overconfident predictions.

## The Concept

### From joint probability to Bayes

The **joint probability** `P(A and B)` is the chance that both events occur. Conditional probability asks what fraction of the `B` cases also contain `A`:

```text
P(A|B) = P(A and B) / P(B)
```

Swapping the roles of `A` and `B` gives:

```text
P(B|A) = P(A and B) / P(A)
```

Multiplying each equation by its denominator produces two descriptions of the same overlap:

```text
P(A and B) = P(A|B) * P(B) = P(B|A) * P(A)

Therefore:

P(A|B) = P(B|A) * P(A) / P(B)
```

That is Bayes' theorem. Four quantities, one equation.

### The four parts

| Part | Name | What it means |
|------|------|---------------|
| P(A\|B) | Posterior | Your updated belief about A after seeing evidence B |
| P(B\|A) | Likelihood | How probable the observed evidence B is under the hypothesis A; it is not the probability that A is true |
| P(A) | Prior | Your belief about A before seeing any evidence |
| P(B) | Evidence | Total probability of seeing B under all possibilities |

The evidence term `P(B)` acts as a normalizer. If `A` and `not A` are the only possibilities, every occurrence of `B` came through exactly one of those two branches. The law of total probability therefore gives:

```text
P(B) = P(B|A) * P(A) + P(B|not A) * P(not A)
```

### Medical test example

A disease affects 1 in 10,000 people. Here, "99%" is made precise as 99% **sensitivity**, `P(positive|sick)`, together with a 1% false-positive rate, `P(positive|healthy)`. The phrase "99% accurate" alone is ambiguous and is not enough to perform this calculation.

```text
P(sick)          = 0.0001     (prior: disease is rare)
P(positive|sick) = 0.99       (likelihood: test catches it)
P(positive|healthy) = 0.01    (false positive rate)

P(positive) = P(positive|sick) * P(sick) + P(positive|healthy) * P(healthy)
            = 0.99 * 0.0001 + 0.01 * 0.9999
            = 0.000099 + 0.009999
            = 0.010098

P(sick|positive) = P(positive|sick) * P(sick) / P(positive)
                 = 0.99 * 0.0001 / 0.010098
                 = 0.0098
                 = 0.98%
```

Less than 1%. The low base rate matters enormously: there are 9,999 healthy people for every sick person, so 1% of the healthy group creates far more positives than 99% of the sick group. A confirmation test only provides the simple second update shown later if its errors are conditionally independent of the first test given the patient's true condition.

### Spam filter example

You receive an email containing the word "lottery". Is it spam?

```text
P(spam)                = 0.3      (30% of email is spam)
P("lottery"|spam)      = 0.05     (5% of spam emails contain "lottery")
P("lottery"|not spam)  = 0.001    (0.1% of legitimate emails contain "lottery")

P("lottery") = 0.05 * 0.3 + 0.001 * 0.7
             = 0.015 + 0.0007
             = 0.0157

P(spam|"lottery") = 0.05 * 0.3 / 0.0157
                  = 0.955
                  = 95.5%
```

One word shifts the probability from 30% to 95.5%. A real spam filter applies Bayes across hundreds of words simultaneously.

### Naive Bayes: independence assumption

Bayes' theorem itself does not say that several features can be multiplied separately. Naive Bayes adds that extra modeling assumption: after the class is known, learning one feature tells you nothing further about another. In notation, `feature_i` and `feature_j` are conditionally independent given `class`.

```text
P(class | feature_1, feature_2, ..., feature_n)
  = P(class) * P(feature_1|class) * P(feature_2|class) * ... * P(feature_n|class)
    / P(feature_1, feature_2, ..., feature_n)
```

The "naive" part is this conditional-independence assumption, not ordinary independence. In text, word occurrences are not conditionally independent even after the class is known ("New" and "York" remain correlated). The approximation can still classify well when its score orders the classes correctly, but its reported probabilities are often poorly calibrated.

Since the denominator is the same for all classes, you can skip it and just compare numerators:

```text
score(class) = P(class) * product of P(feature_i | class)
```

Pick the class with the highest score.

### Maximum likelihood estimation (MLE)

How do you get `P(feature|class)` from training data? That depends on the Naive Bayes variant. The implementation below is **multinomial Naive Bayes**: it models token counts, so repeated words count repeatedly.

```text
P("free"|spam) = (number of "free" tokens in spam) / (total number of spam tokens)
```

This relative frequency is the maximum-likelihood estimate (MLE) for the multinomial token model. A model that instead tracks whether a word appears at least once in each document is **Bernoulli Naive Bayes** and uses document counts rather than token counts.

Problem: if a word is in the learned vocabulary but never appears in spam during training, MLE gives it probability zero for the spam class. One such zero kills the entire product. Fix this with Laplace smoothing:

```text
P(word|class) = (count(word, class) + 1) / (total_words_in_class + vocabulary_size)
```

Adding 1 to every count ensures no probability is ever zero.

### Maximum a posteriori (MAP)

MLE asks: what parameters maximize P(data|parameters)?

MAP asks: what parameters maximize P(parameters|data)?

By Bayes' theorem:

```text
P(parameters|data) proportional to P(data|parameters) * P(parameters)
```

MAP adds a prior over the parameters themselves. Taking negative logarithms turns multiplication into addition: maximizing `P(data|parameters) * P(parameters)` is the same as minimizing a data-loss term plus a prior penalty. With a Gaussian prior on weights, that penalty is proportional to the squared weight norm, giving L2 regularization; with a Laplace prior, it gives L1. MAP is therefore not automatically L2—the prior determines the regularizer.

| Estimation | Optimizes | ML equivalent |
|------------|-----------|---------------|
| MLE | P(data\|params) | Unregularized training |
| MAP | P(data\|params) * P(params) | Regularized training when the chosen prior maps to a penalty |

### Bayesian vs frequentist: the practical difference

Frequentists treat parameters as fixed unknowns. They ask: "If I repeated this experiment many times, what would happen?"

Bayesians represent uncertainty about fixed-but-unknown parameters with probability distributions. They ask: "Given my model, prior, and observations, what should I believe about the parameters?"

For building ML systems, the practical difference:

| Aspect | Frequentist | Bayesian |
|--------|-------------|----------|
| Output | Estimator, often reported as a point estimate | Posterior distribution, often summarized by a point or interval |
| Uncertainty | Confidence intervals calibrated over repeated use of the procedure | Credible intervals interpreted under the chosen model and prior |
| Small data | Estimates may be noisy | A defensible prior can stabilize estimates, but a poor prior can mislead |
| Computation | Usually faster | Often requires sampling (MCMC) |

Most production ML uses point estimates optimized with SGD. Bayesian methods are useful when parameter uncertainty or decision-making under limited data matters, but a posterior is only as trustworthy as its likelihood, prior, and model assumptions. Bayesian does not automatically mean calibrated or safe.

### Why Bayesian thinking matters for ML

The connection is deeper than analogy:

**Many priors correspond to regularization penalties.** A Gaussian prior on weights yields L2 regularization in MAP estimation, and a Laplace prior yields L1. A regularizer can be interpreted this way when it is the negative log of a proper prior, up to constants.

**Posteriors represent uncertainty under a model.** A class probability such as `P(spam|email)` is not the same as uncertainty about the model's parameters or about how reliable that probability is. Bayesian inference can propagate parameter uncertainty into predictions, provided the model and prior are appropriate.

**Bayes updates support online learning.** Today's posterior can become tomorrow's prior. Closed-form conjugate models can update a few sufficient statistics; more complex Bayesian models may still require substantial recomputation or approximate inference.

**Bayesian model comparison integrates over parameters.** Marginal likelihood and Bayes factors compare models after averaging over their parameter priors; BIC is a large-sample approximation related to marginal likelihood. Their conclusions depend on the candidate models and priors, so they do not guarantee freedom from overfitting.

```figure
bayes-update
```

## Build It

### Step 1: Bayes theorem function

```python
def bayes(prior, likelihood, false_positive_rate):
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    posterior = likelihood * prior / evidence
    return posterior

result = bayes(prior=0.0001, likelihood=0.99, false_positive_rate=0.01)
print(f"P(sick|positive) = {result:.4f}")
```

### Step 2: Naive Bayes classifier

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_word_totals = defaultdict(int)
        self.vocab = set()

    def train(self, documents, labels):
        for doc, label in zip(documents, labels):
            self.class_counts[label] += 1
            words = doc.lower().split()
            for word in words:
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1
                self.vocab.add(word)

    def predict(self, document):
        words = document.lower().split()
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        best_class = None
        best_score = float("-inf")
        for cls in self.class_counts:
            score = math.log(self.class_counts[cls] / total_docs)
            for word in words:
                # Training defines the vocabulary; unseen tokens carry no
                # learned class information, so ignore them at prediction.
                if word not in self.vocab:
                    continue
                count = self.word_counts[cls].get(word, 0)
                total = self.class_word_totals[cls]
                score += math.log((count + self.smoothing) / (total + self.smoothing * vocab_size))
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class
```

Log probabilities prevent underflow. Multiplying many small probabilities produces numbers too tiny for floating point. Because `log(a * b) = log(a) + log(b)` and logarithm is increasing, summing log-probabilities preserves which class has the largest score.

### Step 3: Train on spam data

```python
train_docs = [
    "win free money now",
    "free lottery ticket winner",
    "claim your prize today free",
    "urgent offer free cash",
    "congratulations you won free",
    "meeting tomorrow at noon",
    "project update attached",
    "can we schedule a call",
    "quarterly report review",
    "lunch on thursday sounds good",
    "team standup notes attached",
    "please review the pull request",
]

train_labels = [
    "spam", "spam", "spam", "spam", "spam",
    "ham", "ham", "ham", "ham", "ham", "ham", "ham",
]

classifier = NaiveBayes()
classifier.train(train_docs, train_labels)

test_messages = [
    "free money waiting for you",
    "meeting rescheduled to friday",
    "you won a free prize",
    "please review the attached report",
]

for msg in test_messages:
    print(f"  '{msg}' -> {classifier.predict(msg)}")
```

### Step 4: Inspect the learned probabilities

```python
def show_top_words(classifier, cls, n=5):
    vocab_size = len(classifier.vocab)
    total = classifier.class_word_totals[cls]
    probs = {}
    for word in classifier.vocab:
        count = classifier.word_counts[cls].get(word, 0)
        probs[word] = (count + classifier.smoothing) / (total + classifier.smoothing * vocab_size)
    sorted_words = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    for word, prob in sorted_words[:n]:
        print(f"    {word}: {prob:.4f}")

print("\nTop spam words:")
show_top_words(classifier, "spam")
print("\nTop ham words:")
show_top_words(classifier, "ham")
```

## Use It

NumPy does not ship a ready-made Naive Bayes classifier, but it can vectorize the same count-and-score operations. The statistical model is unchanged; only the loops move into array operations:

```python
import numpy as np

vocabulary = sorted({word for doc in train_docs for word in doc.lower().split()})
word_to_index = {word: index for index, word in enumerate(vocabulary)}

def count_matrix(documents):
    matrix = np.zeros((len(documents), len(vocabulary)), dtype=float)
    for row, document in enumerate(documents):
        for word in document.lower().split():
            if word in word_to_index:  # Ignore tokens unseen during training.
                matrix[row, word_to_index[word]] += 1
    return matrix

X_train = count_matrix(train_docs)
y_train = np.array(train_labels)
classes = np.array(sorted(set(train_labels)))
alpha = 1.0

class_log_priors = []
feature_log_probs = []
for cls in classes:
    class_rows = y_train == cls
    token_counts = X_train[class_rows].sum(axis=0)
    class_log_priors.append(np.log(class_rows.mean()))
    feature_log_probs.append(
        np.log((token_counts + alpha) /
               (token_counts.sum() + alpha * len(vocabulary)))
    )

class_log_priors = np.array(class_log_priors)
feature_log_probs = np.stack(feature_log_probs)

X_test = count_matrix(test_messages)
scores = X_test @ feature_log_probs.T + class_log_priors
predictions = classes[np.argmax(scores, axis=1)]

for msg, pred in zip(test_messages, predictions):
    print(f"  '{msg}' -> {pred}")
```

This is the same multinomial event model as the from-scratch class. The matrix multiplication computes every document-class log score at once. Real production pipelines add stronger tokenization, validation, calibration checks, and explicit handling of distribution shift; NumPy vectorization alone does not provide those safeguards.

## Ship It

The NaiveBayes class built here demonstrates the full pipeline: tokenization, probability estimation with Laplace smoothing, log-space prediction. The code in `code/bayes.py` runs end-to-end with no dependencies beyond Python's standard library.

### Conjugate Priors

A prior is **conjugate to a likelihood** when combining that likelihood with the prior produces a posterior in the same distribution family. Conjugacy is a relationship between a prior and a likelihood, not a property of the prior alone. It makes updating algebraically clean: the posterior parameters can be computed without numerical integration.

| Likelihood | Conjugate Prior | Posterior | Example |
|-----------|----------------|-----------|---------|
| Bernoulli | Beta(a, b) | Beta(a + successes, b + failures) | Coin flip bias estimation |
| Normal mean (known observation variance) | Normal(mu_0, sigma_0) | Normal(precision-weighted mean, increased precision) | Sensor calibration |
| Poisson rate | Gamma(a, b), with `b` as rate | Gamma(a + sum of counts, b + n) | Modeling arrival rates |
| Multinomial | Dirichlet(alpha) | Dirichlet(alpha + counts) | Topic modeling, language models |

Why this matters: without conjugacy, the posterior may require numerical integration, sampling, variational inference, or another approximation. With a conjugate model, updating reduces to changing a small set of distribution parameters.

For binary outcomes, the Beta distribution is a convenient conjugate prior. `Beta(a, b)` represents uncertainty about a probability parameter between 0 and 1. Its mean is `a/(a+b)`. For a fixed mean, larger `a+b` makes the distribution more concentrated and gives the prior more influence; `a-1` and `b-1` can be viewed as prior pseudo-counts when both are positive.

Special cases of the Beta prior:
- Beta(1, 1) = uniform. You have no opinion about the parameter.
- Beta(10, 10) = concentrated around 0.5. It expresses more prior information than Beta(1, 1).
- Beta(1, 10) = skewed toward 0. You believe the parameter is small.

The update rule is dead simple:

```text
Prior:     Beta(a, b)
Data:      s successes, f failures
Posterior: Beta(a + s, b + f)
```

No integrals. No sampling. Just addition.

### Sequential Bayesian Updating

Bayesian inference is naturally sequential. Today's posterior becomes tomorrow's prior. This is how real systems learn incrementally without reprocessing all historical data.

Concrete example: estimating whether a coin is fair.

**Day 1: No data yet.**
Start with Beta(1, 1) -- a uniform prior. You have no opinion.
- Prior mean: 0.5
- Prior is flat across [0, 1]

**Day 2: Observe 7 heads, 3 tails.**
Posterior = Beta(1 + 7, 1 + 3) = Beta(8, 4)
- Posterior mean: 8/12 = 0.667
- Evidence suggests the coin is biased toward heads

**Day 3: Observe 5 more heads, 5 more tails.**
Use yesterday's posterior as today's prior.
Posterior = Beta(8 + 5, 4 + 5) = Beta(13, 9)
- Posterior mean: 13/22 = 0.591
- The balanced new data pulled the estimate back toward 0.5

```mermaid
graph LR
    A["Prior<br/>Beta(1,1)<br/>mean = 0.50"] -->|"7H, 3T"| B["Posterior 1<br/>Beta(8,4)<br/>mean = 0.67"]
    B -->|"becomes prior"| C["Prior 2<br/>Beta(8,4)"]
    C -->|"5H, 5T"| D["Posterior 2<br/>Beta(13,9)<br/>mean = 0.59"]
```

Under the same independent Bernoulli model, the order of observations does not matter. `Beta(1,1)` updated with all 12 heads and 8 tails at once gives `Beta(13, 9)`—the same result. The counts of successes and failures are **sufficient statistics** here, so sequential updating does not require storing the raw sequence. That equivalence does not automatically hold if the data-generating rate changes over time or observations are dependent.

This update pattern underlies methods such as Thompson sampling for Bernoulli bandits. Recommendation and anomaly-detection systems may use Bayesian updates too, but only when their observation and drift assumptions support them.

### Connection to A/B Testing

A/B testing can be formulated with either frequentist or Bayesian inference. Here is a Bayesian formulation for binary conversions.

Setup: you are testing two button colors. Variant A (blue) and variant B (green). You want to know which one gets more clicks.

The Bayesian A/B test:

1. **Prior.** Start with Beta(1, 1) for both variants. No prior preference.
2. **Data.** Variant A: 50 clicks out of 1000 views. Variant B: 65 clicks out of 1000 views.
3. **Posteriors.**
   - A: Beta(1 + 50, 1 + 950) = Beta(51, 951). Mean = 0.051
   - B: Beta(1 + 65, 1 + 935) = Beta(66, 936). Mean = 0.066
4. **Decision quantity.** Compute `P(B > A)` under the chosen independent Beta-Binomial models—the posterior probability that B's conversion rate is higher than A's.

Computing P(B > A) analytically is hard. But Monte Carlo makes it trivial:

```text
1. Draw 100,000 samples from Beta(51, 951)  -> samples_A
2. Draw 100,000 samples from Beta(66, 936)  -> samples_B
3. P(B > A) = fraction of samples where B > A
```

You could use a threshold such as 0.95, but the threshold alone is not a complete decision rule. A tiny improvement can be very probable yet economically irrelevant. A practical test also specifies a minimum worthwhile effect, the costs of each wrong decision, a stopping policy, and guardrail metrics.

Advantages over frequentist A/B testing:
- You get a direct probability statement: "there is a 97% chance B is better"
- No p-value confusion. No "fail to reject the null hypothesis" hedging.
- The posterior can be recomputed after each observation when the likelihood and prior are fixed; however, repeatedly stopping at a posterior threshold does not automatically control frequentist false-positive rates and can introduce selection bias
- You can incorporate prior knowledge (e.g., previous tests suggest conversion rates are usually 3-8%)

| Aspect | Frequentist A/B | Bayesian A/B |
|--------|----------------|--------------|
| Output | Effect estimate, confidence interval, and often a p-value | Posterior effects and quantities such as P(B > A) |
| Interpretation | A p-value is the probability, assuming the null and model, of data at least as extreme as observed | P(B > A) is the probability under the posterior model that B's rate exceeds A's |
| Early stopping | Requires a sequential design or correction to control errors | Requires a predeclared decision/stopping rule; posterior updating remains valid under the model, but long-run error guarantees are separate |
| Prior knowledge | Not represented as a prior probability distribution | Can be encoded as a Beta prior |
| Decision rule | Predeclared significance, effect-size, and guardrail criteria | Predeclared posterior, loss, practical-effect, and guardrail criteria |

## Exercises

1. **Multiple tests.** A patient tests positive twice. Assume each test has 99% sensitivity and a 1% false-positive rate, and that their results are conditionally independent given whether the patient is sick. With prevalence 1 in 10,000, what is `P(sick)` after both tests? Use the posterior from the first test as the prior for the second, and explain why shared laboratory errors would break this calculation.

2. **Smoothing impact.** Run the spam classifier with smoothing values of 0.01, 0.1, 1.0, and 10.0. How do the top word probabilities change? What happens with smoothing=0 and a word that appears only in ham?

3. **Add features.** Extend the NaiveBayes class to also use message length (short/long) as a feature alongside word counts. Estimate P(short|spam) and P(short|ham) from the training data and fold it into the prediction score.

4. **MAP by hand.** Given observed data (7 heads in 10 coin flips), compute the MAP estimate of the bias using a Beta(2,2) prior. Compare it to the MLE estimate (7/10).

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Prior | "My initial guess" | P(hypothesis) before observing current evidence. In MAP estimation, its negative log can act as a regularization term. |
| Likelihood | "How well the data fits" | P(evidence\|hypothesis). How probable the observed data is under a specific hypothesis. |
| Posterior | "My updated belief" | P(hypothesis\|evidence). The prior multiplied by the likelihood, then normalized. |
| Evidence | "The normalizing constant" | P(data) across all hypotheses. Ensures the posterior sums to 1. |
| Naive Bayes | "That simple text classifier" | A classifier that assumes features are independent given the class. Works well despite the false assumption. |
| Laplace smoothing | "Add-one smoothing" | Adding one pseudo-count to every category; the more general additive smoothing uses a positive value alpha. |
| MLE | "Just use the frequencies" | Choose parameters that maximize P(data\|parameters). No prior. Can overfit with small data. |
| MAP | "MLE with a prior" | Choose the single parameter value that maximizes P(data\|parameters) * P(parameters). It corresponds to regularized optimization when the negative log-prior is used as the penalty. |
| Log-probability | "Work in log space" | Using log(P) instead of P to avoid floating-point underflow when multiplying many small numbers. |
| False positive | "A wrong alarm" | The test says positive, but the true state is negative. Drives the base rate fallacy. |

## Further Reading

- [3Blue1Brown: Bayes' theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) - visual explanation with the medical test example
- [Stanford CS229: Generative Learning Algorithms](https://cs229.stanford.edu/notes2022fall/cs229-notes2.pdf) - naive Bayes and its connection to discriminative models
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) - free book, Bayesian statistics with Python code
- [NumPy matrix multiplication](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) - the vectorized scoring operation used in the `Use It` section
