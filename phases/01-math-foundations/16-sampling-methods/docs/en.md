# Sampling Methods

> Sampling is how AI explores the space of possibilities.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 06-07 (Probability, Bayes' Theorem)
**Time:** ~120 minutes

## Learning Objectives

- Implement inverse CDF, rejection, and importance sampling from scratch using only uniform random numbers
- Build temperature, top-k, and top-p (nucleus) sampling for language model token generation
- Explain the reparameterization trick and why it enables backpropagation through sampling in VAEs
- Run Metropolis-Hastings MCMC to sample from an unnormalized target distribution

## The Problem

A language model finishes processing your prompt and produces a vector of 50,000 logits. One for every token in its vocabulary. Now it has to pick one. How?

If it always picks the highest-probability token, every response is identical. Deterministic. Boring. If it picks uniformly at random, the output is gibberish. The answer lives somewhere between these extremes, and that somewhere is controlled by sampling.

Sampling is not limited to text generation. Reinforcement learning estimates policy gradients by sampling trajectories. VAEs learn latent representations by sampling from learned distributions and backpropagating through the randomness. Diffusion models generate images by sampling noise and iteratively denoising. Monte Carlo methods estimate integrals that have no closed-form solution. MCMC algorithms explore high-dimensional posterior distributions that are impossible to enumerate.

Many generative AI systems use sampling, although some can also decode deterministically. The sampling strategy influences quality, diversity, and controllability. This lesson builds several foundational sampling methods from scratch, starting from pseudorandom uniform numbers and ending with techniques used in modern language and generative models.

## The Concept

### Why Sampling Matters

Sampling appears in four fundamental roles across AI and machine learning:

**Generation.** Language models, diffusion models, and GANs all produce output by sampling. The sampling algorithm directly controls creativity, coherence, and diversity. Temperature, top-k, and nucleus sampling are the knobs that engineers turn daily.

**Training.** Stochastic gradient descent samples mini-batches. Dropout samples units to deactivate. Data augmentation samples random transformations. Likelihood ratios related to importance sampling let reinforcement-learning objectives reuse trajectories from an earlier policy, although poorly behaved weights can increase variance.

**Estimation.** Many quantities in ML have no closed-form solution. The expected loss over a data distribution, the partition function of an energy-based model, the evidence in Bayesian inference. Monte Carlo estimation approximates all of these by averaging over samples.

**Exploration.** MCMC algorithms explore posterior distributions in Bayesian inference. Evolutionary strategies sample parameter perturbations. Thompson sampling balances exploration and exploitation in bandits.

The core challenge is that software first produces pseudorandom bits, usually exposed as uniform values. Library routines for normal and other familiar distributions already transform those bits internally. For a new target distribution, you need an appropriate transformation, accept/reject rule, weighting scheme, or Markov chain.

### Uniform Random Sampling

Every sampling method starts here. In code, `random.random()` is a **pseudorandom number generator (PRNG)**: a deterministic algorithm expands a seed into a sequence that behaves statistically like independent uniform draws. The seed makes a run reproducible; it does not make the sequence truly random or suitable for cryptography. A distribution sampler then transforms those uniform bits into values with the desired distribution.

A uniform random variable on [0, 1) gives every interval of the same width the same probability:

```text
U ~ Uniform(0, 1)

P(a <= U <= b) = b - a    for 0 <= a <= b <= 1

Properties:
  E[U] = 0.5
  Var(U) = 1/12
```

To sample uniformly from a discrete set of n items, generate U and return floor(n * U). To sample from a continuous range [a, b], compute a + (b - a) * U.

In mathematical idealization, one continuous uniform draw can be transformed into one draw from any one-dimensional distribution through its quantile function. Real PRNGs have finite precision, and multivariate or algorithmic samplers commonly consume several uniform draws.

### Inverse CDF Method (Inverse Transform Sampling)

The cumulative distribution function (CDF) maps values to probabilities:

```text
F(x) = P(X <= x)

Properties:
  F is non-decreasing
  F(-inf) = 0
  F(+inf) = 1
  F maps the real line to [0, 1]
```

The inverse here is the **quantile function**, defined even when the CDF has flat regions or jumps:

```text
F_inverse(u) = inf {x : F(x) >= u}
```

If `U ~ Uniform(0, 1)`, then `X = F_inverse(U)` follows the target distribution. An ordinary algebraic inverse is enough only when `F` is strictly increasing. For discrete distributions, the generalized inverse selects the first value whose cumulative probability reaches `u`.

```text
Algorithm:
  1. Generate u ~ Uniform(0, 1)
  2. Return F_inverse(u)

Why it works (using the generalized inverse):
  P(X <= x) = P(U <= F(x)) = F(x)
```

**Exponential distribution example:**

```text
PDF: f(x) = lambda * exp(-lambda * x),   x >= 0
CDF: F(x) = 1 - exp(-lambda * x)

Solve F(x) = u for x:
  u = 1 - exp(-lambda * x)
  exp(-lambda * x) = 1 - u
  x = -ln(1 - u) / lambda

Since (1 - U) and U have the same distribution (and endpoints have probability zero):
  x = -ln(u) / lambda
```

This is exact in ideal arithmetic when the quantile can be computed. In code, avoid taking `log(0)`; `-log1p(-u) / lambda` is stable for `u` in `[0, 1)`. The normal distribution has no elementary closed-form quantile, so implementations use numerical approximation or a different transform such as Box-Muller.

**Discrete version:** For discrete distributions, build the CDF as a cumulative sum, generate U, and find the first index where the cumulative sum exceeds U. This is how `sample_categorical` works in Lesson 06.

### Rejection Sampling

When you cannot invert the CDF but can evaluate the target density, rejection sampling may work. A **proposal** `q` must be easy to sample, must be positive everywhere the target is positive, and its scaled curve `M q(x)` must cover the entire target curve. That scaled curve is the **envelope**.

```text
Target distribution: p(x)  (normalized here)
Proposal distribution: q(x)  (can sample from)
Bound: M such that p(x) <= M * q(x) for all x

Algorithm:
  1. Sample x ~ q(x)
  2. Sample u ~ Uniform(0, 1)
  3. If u < p(x) / (M * q(x)), accept x
  4. Otherwise, reject and go to step 1

Acceptance rate = 1/M
```

The `1/M` acceptance rate assumes both `p` and `q` are normalized. If only an unnormalized target `p_tilde(x) = Z p(x)` is known and `p_tilde(x) <= M q(x)`, the same algorithm is valid but the average acceptance rate is `Z/M`. In either form the normalizing constant can be absorbed into a valid envelope bound.

The tighter the envelope, the higher the acceptance rate. Rejection sampling can work in any dimension, but poorly matched generic proposals often become inefficient rapidly as dimension grows.

**Example: sampling from a truncated normal.** On a finite interval `[a,b]`, use a uniform proposal `q(x)=1/(b-a)`. For a normalized target, a valid constant is `M = max_x p(x)/q(x) = (b-a) max_x p(x)`, not merely the maximum target density.

**Example: sampling from a semicircle.** Propose uniformly in the bounding rectangle. Accept if the point falls inside the semicircle. This is how Monte Carlo computes pi: the acceptance rate equals the area ratio pi/4.

### Importance Sampling

Sometimes you do not need direct samples from the target distribution `p(x)`. You need an expectation under `p`, but can sample only from a proposal `q`. Importance sampling corrects that mismatch with a likelihood ratio. It requires **support coverage**: whenever `p(x)f(x)` can contribute, `q(x)` must be positive. Otherwise some target regions can never be observed and the estimator is biased or undefined.

```text
Goal: estimate E_p[f(x)] = integral of f(x) * p(x) dx

Rewrite:
  E_p[f(x)] = integral of f(x) * (p(x)/q(x)) * q(x) dx
            = E_q[f(x) * w(x)]

where w(x) = p(x) / q(x)  are the importance weights.

Estimator:
  E_p[f(x)] ~ (1/N) * sum(f(x_i) * w(x_i))    where x_i ~ q(x)
```

Related likelihood ratios appear in reinforcement learning. In PPO, trajectories come from an old policy while the surrogate objective evaluates a new policy; the per-action ratio is `pi_new(a|s) / pi_old(a|s)`. PPO clips the surrogate ratio to limit overly large policy updates. This is related to importance weighting, but clipping intentionally changes the objective and introduces bias; it is not ordinary unbiased importance sampling.

The variance depends on whether `q` covers the important regions of `|f(x)|p(x)`. A proposal can look broadly similar to `p` yet still have tails that are too light, producing rare enormous weights and even infinite variance. Effective sample size is often diagnosed by `(sum w_i)^2 / sum(w_i^2)`.

If `p` is known only up to a constant, self-normalized importance sampling divides by the sum of weights:

```text
E_p[f(x)] ~ sum(w_i * f(x_i)) / sum(w_i)
```

This self-normalized estimator is generally biased at finite `N`, though consistent under suitable conditions. It stabilizes an unknown scale; it does not guarantee low variance.

### Monte Carlo Estimation

Monte Carlo estimation approximates integrals by averaging random samples. The law of large numbers gives convergence when the required expectation exists; the familiar uncertainty formula additionally needs finite variance and independent samples.

```text
Goal: estimate I = integral of g(x) dx over domain D

Method:
  1. Sample x_1, ..., x_N uniformly from D
  2. I ~ (Volume of D / N) * sum(g(x_i))

Standard error: approximately s / sqrt(N) for independent samples
```

The `1/sqrt(N)` rate does not explicitly contain dimension, but the variance `s^2` can grow badly with dimension or a poor sampling distribution. This rate is why Monte Carlo often remains practical where grid-based integration grows exponentially.

**Estimating pi:**

```text
Sample (x, y) uniformly from [-1, 1] x [-1, 1]
Count how many fall inside the unit circle: x^2 + y^2 <= 1
pi ~ 4 * (count inside) / (total count)
```

**Estimating expectations:**

```text
E[f(X)] ~ (1/N) * sum(f(x_i))    where x_i ~ p(x)

The sample mean converges to the true expectation.
Variance of the estimator = Var(f(X)) / N
```

An estimate should include uncertainty, not just a point value. With independent samples, estimate the standard error as `sample_std(f(x_i)) / sqrt(N)`; an approximate 95% interval is the estimate plus or minus `1.96` standard errors when a normal approximation is reasonable. MCMC samples are correlated, so replace `N` with an **effective sample size** smaller than the number of stored states.

### Markov Chain Monte Carlo (MCMC): Metropolis-Hastings

MCMC constructs a **Markov chain**, a sequence in which the next-state distribution depends on the current state rather than the entire history. A distribution is **stationary** when one transition leaves it unchanged. MCMC designs the transition so the target `p(x)` is stationary; convergence also needs conditions such as irreducibility and aperiodicity. After the chain has approached stationarity, its correlated states can approximate expectations under `p`.

```text
Target: p(x)  (known up to a normalizing constant)
Proposal: q(x'|x)  (how to propose the next state given the current state)

Metropolis-Hastings algorithm:
  1. Start at some x_0
  2. For t = 0, 1, ..., T-1:
     a. Propose x' ~ q(x'|x_t)
     b. Compute acceptance ratio:
        r = [p(x') * q(x_t|x')] / [p(x_t) * q(x'|x_t)]
        alpha = min(1, r)
     c. Accept with probability alpha:
        - If u < alpha (u ~ Uniform(0,1)): x_{t+1} = x'
        - Otherwise: x_{t+1} = x_t
  3. Discard first B samples (burn-in)
  4. Return remaining samples
```

For symmetric proposals (q(x'|x) = q(x|x')), the ratio simplifies to p(x')/p(x). This is the original Metropolis algorithm.

**Why it works.** The acceptance rule ensures detailed balance with respect to `p`: stationary probability flow from `x` to `x'` matches the reverse flow. Detailed balance is sufficient for `p` to be stationary. The unknown normalizing constant cancels from the ratio, which is why an unnormalized target is enough.

**Mixing** describes how quickly the chain forgets its starting point and explores all important regions. A chain can have the correct stationary distribution yet mix so slowly that a finite run misses a mode. **Burn-in** removes early states influenced by initialization; it does not repair poor mixing, and there is no universal burn-in length.

**Practical considerations:**
- Burn-in: use diagnostics and multiple chains to assess whether initialization still matters
- Thinning: usually does not improve information per computation; retain correlated draws and report effective sample size unless storage is the constraint
- Proposal scale: too small and the chain moves slowly (high acceptance, slow exploration); too large and most proposals are rejected (low acceptance, stuck in place)
- The often-quoted `0.234` optimum applies asymptotically to particular high-dimensional random-walk Metropolis targets and proposals; it is not a universal target rate

### Gibbs Sampling

Gibbs sampling is a special case of MCMC for multivariate distributions. Instead of proposing a move in all dimensions at once, it updates one variable at a time from its conditional distribution.

```text
Target: p(x_1, x_2, ..., x_d)

Algorithm:
  For each iteration t:
    Sample x_1^{t+1} ~ p(x_1 | x_2^t, x_3^t, ..., x_d^t)
    Sample x_2^{t+1} ~ p(x_2 | x_1^{t+1}, x_3^t, ..., x_d^t)
    ...
    Sample x_d^{t+1} ~ p(x_d | x_1^{t+1}, x_2^{t+1}, ..., x_{d-1}^{t+1})
```

Here `x_{-i}` means every variable except `x_i`. Gibbs sampling requires the **full conditional** `p(x_i | x_{-i})` to be available and directly sampleable. This is tractable for some conjugate Bayesian models and for particular latent-variable models, but not automatically for every Bayesian network or Gaussian mixture:
- Conjugate Bayesian models: chosen priors and likelihoods yield familiar full conditionals
- Gaussian mixtures: common formulations alternate conditional assignments and component parameters
- Ising models: each spin's conditional depends only on its neighbors

There is no accept/reject step: an exact full-conditional draw is always used and preserves the joint target distribution. Systematic-scan Gibbs need not itself be reversible even though it preserves the target; random-scan Gibbs can satisfy detailed balance under standard conditions.

**Limitation.** When variables are highly correlated, Gibbs sampling mixes slowly because updating one variable at a time cannot make large diagonal moves through the distribution.

### Temperature Sampling (Used in LLMs)

Language models output logits `z_1, ..., z_V`, unnormalized scores for the next token. Softmax converts the scores to probabilities. Temperature rescales the logits before softmax:

```text
p_i = exp(z_i / T) / sum(exp(z_j / T))

T = 1.0: standard softmax distribution
T -> 0+: probability concentrates on the highest logit
T -> inf: uniform (all tokens equally likely)
T < 1.0: sharpens the distribution (more confident, less diverse)
T > 1.0: flattens the distribution (less confident, more diverse)
```

**Why it works.** Dividing logits by T < 1 amplifies differences between logits. If z_1 = 2 and z_2 = 1, dividing by T = 0.5 gives z_1/T = 4 and z_2/T = 2, making the gap larger. After softmax, the highest-logit token gets a much larger share.

`T=0` cannot be used in the division; implementations treat it as a separate greedy argmax case. Useful values depend on the model, prompt, and product, so fixed ranges are heuristics rather than guarantees of factuality or creativity.

Temperature does not change which tokens are possible. It changes the probability mass allocated to each token.

### Top-k Sampling

Top-k sampling restricts the candidate set to the k tokens with the highest probabilities, then renormalizes and samples from that restricted set.

```text
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Keep only the top k tokens
  4. Renormalize: p_i' = p_i / sum(p_j for j in top-k)
  5. Sample from the renormalized distribution

k = 1:  greedy decoding
k = V:  no filtering (standard sampling)
k = 40: typical setting, removes long tail of unlikely tokens
```

Top-k prevents selection outside the retained set, but low-probability tokens are not inherently typos or nonsense. Its limitation is that `k` is fixed regardless of context. When the model is confident, a large `k` retains many negligible alternatives; when probability is diffuse, a small `k` can remove plausible ones.

### Top-p (Nucleus) Sampling

Top-p sampling dynamically adjusts the candidate set size. Instead of keeping a fixed number of tokens, it keeps the smallest set of tokens whose cumulative probability exceeds p.

```text
Algorithm:
  1. Compute softmax probabilities for all V tokens
  2. Sort tokens by probability (descending)
  3. Find smallest k such that sum of top-k probabilities >= p
  4. Keep only those k tokens
  5. Renormalize and sample

p = 0.9:  keeps tokens covering 90% of probability mass
p = 1.0:  no filtering
p = 0.1:  very restrictive, nearly greedy
```

When the model is confident, nucleus sampling keeps few tokens; when probability is diffuse, it keeps more. This adaptive cutoff can be preferable to a fixed `k`, but neither method universally produces better text.

**Illustrative combinations:** temperature plus top-p can balance reshaping and truncation; greedy decoding gives repeatable next-token choices; top-k alone gives a fixed candidate count. Treat numeric settings as model-specific hyperparameters.

**Order matters.** A typical decoding pipeline first applies repetition or token constraints to logits, divides the remaining logits by temperature, then applies top-k and/or top-p filtering, renormalizes, and samples. If top-k and top-p are both enabled, applying top-k before top-p makes top-p operate on the already truncated distribution. APIs can use different conventions, so inspect the implementation rather than assuming that order.

### Reparameterization Trick (Used in VAEs)

Variational autoencoders (VAEs) encode an input as parameters of a latent distribution, draw a latent value, and decode it. The issue is not that all sampling forbids gradients: a naive random draw does not expose a deterministic path from the sampled value back to the distribution parameters, so ordinary pathwise backpropagation cannot use it.

```text
Standard sampling (not differentiable):
  z ~ N(mu, sigma^2)

  The randomness blocks gradient flow.
  d/d_mu [sample from N(mu, sigma^2)] = ???
```

The reparameterization trick separates the randomness from the parameters:

```text
Reparameterized sampling:
  epsilon ~ N(0, 1)          (parameter-free random noise)
  z = mu + sigma * epsilon   (deterministic function of parameters)

  Now z is a deterministic, differentiable function of mu and sigma.
  d(z)/d(mu) = 1
  d(z)/d(sigma) = epsilon

  Gradients flow through mu and sigma.
```

This works because N(mu, sigma^2) has the same distribution as mu + sigma * N(0, 1). The key insight: move the randomness to a parameter-free source (epsilon), then express the sample as a differentiable transformation of the parameters.

**In the VAE training loop:**
1. Encoder outputs mu and log(sigma^2) for each input
2. Sample epsilon ~ N(0, 1)
3. Compute z = mu + sigma * epsilon
4. Decode z to reconstruct the input
5. Backpropagate through steps 4, 3, 2, 1 (possible because step 3 is differentiable)

This is the **pathwise gradient estimator**: for each sampled `epsilon`, autodiff differentiates the deterministic computation of `z`. Other gradient estimators, such as score-function estimators, can train stochastic models without this trick, but often have higher variance. VAEs with reparameterizable continuous latents use this approach efficiently.

### Gumbel-Softmax (Differentiable Categorical Sampling)

The simple location-scale reparameterization above works for a Gaussian. A hard categorical sample uses an `argmax`, whose output is piecewise constant and therefore unsuitable for ordinary pathwise gradients. Gumbel-Softmax replaces that hard choice with a differentiable relaxation.

**The Gumbel-Max trick (non-differentiable):**

```text
To sample from a categorical distribution with log-probabilities log(p_1), ..., log(p_k):
  1. Sample g_i ~ Gumbel(0, 1) for each category
     (g = -log(-log(u)), where u ~ Uniform(0, 1))
  2. Return argmax(log(p_i) + g_i)

This produces exact categorical samples.
```

**Gumbel-Softmax (differentiable approximation):**

```text
Replace the hard argmax with a soft softmax:
  y_i = exp((log(p_i) + g_i) / tau) / sum(exp((log(p_j) + g_j) / tau))

tau (temperature) controls the approximation:
  tau -> 0:  approaches a one-hot vector (hard categorical)
  tau -> inf: approaches uniform (1/k, 1/k, ..., 1/k)
  tau = 1.0: soft approximation
```

Gumbel-Softmax produces a continuous relaxation of a discrete sample. The output is a soft vector on the probability simplex instead of a categorical one-hot value, so gradients flow through the softmax. At finite temperature it samples from the relaxed distribution, not the original categorical distribution. Lower temperature makes samples harder but can make gradients poorly conditioned.

The optional **straight-through estimator** uses a hard one-hot value in the forward pass and substitutes the soft relaxation's gradient in the backward pass. That gradient is biased: it is useful engineering machinery, not the exact derivative of the hard computation.

**Applications:**
- Discrete latent variables in VAEs
- Neural architecture search (choosing discrete operations)
- Hard attention mechanisms
- Reinforcement learning with discrete actions

### Stratified Sampling

Standard Monte Carlo sampling can leave gaps in the sample space by chance. Stratified sampling forces even coverage by dividing the space into strata and sampling from each.

```text
Standard Monte Carlo:
  Sample N points uniformly from [0, 1]
  Some regions may have clusters, others gaps

Stratified sampling:
  Divide [0, 1] into N equal strata: [0, 1/N), [1/N, 2/N), ..., [(N-1)/N, 1)
  Sample one point uniformly within each stratum
  x_i = (i + u_i) / N   where u_i ~ Uniform(0, 1),  i = 0, ..., N-1
```

For an integral estimated by proportional allocation across a fixed partition, with independent sampling inside every stratum, stratification has variance no greater than simple random sampling with the same total sample count:

```text
Var(stratified) <= Var(standard Monte Carlo)

The improvement is largest when values are similar within each stratum.
If f is constant within every stratum and the stratum weights are known, one draw per stratum is exact.
```

**Applications:**
- Numerical integration (stratified Monte Carlo; quasi-Monte Carlo is a related but distinct deterministic low-discrepancy method)
- Training data splits (ensuring class balance in each fold)
- Importance sampling with stratification (combining both techniques)
- NeRF (Neural Radiance Fields) uses stratified sampling along camera rays

### Connection to Diffusion Models

Diffusion models can generate images through an iterative reverse process. During training, a known forward process corrupts data with Gaussian noise. At generation time, a learned model predicts information needed to move from noise toward data; it does not literally recover the particular original image that created the noise.

```text
Forward process (known):
  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * epsilon
  where epsilon ~ N(0, I)

  For a suitable long schedule: x_T is approximately N(0, I)

Reverse process (learned):
  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (1 - alpha_t)/sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) + sigma_t * z
  where z ~ N(0, I)

  Each denoising step is a sampling step.
```

The connection to the methods in this lesson:
- A stochastic reverse step can be written as parameter-free Gaussian noise plus a differentiable transform, the same algebraic pattern used in reparameterization
- The noise schedule `{alpha_t}` sets signal-to-noise levels across timesteps; it is not the same knob as LLM softmax temperature
- Training estimates expectations over sampled data, timesteps, and noise with Monte Carlo mini-batches; the precise objective may be expressed as a variational bound or a related denoising objective
- DDPM ancestral sampling is a time-inhomogeneous Markov chain: each reverse transition depends on the current state and timestep

Not every diffusion sampler is stochastic. DDIM-style or ODE-based samplers can make the reverse trajectory deterministic after the initial noise is chosen.

The generation process is iterative: start from noise and repeatedly produce a state with a higher predicted signal-to-noise ratio, using stochastic or deterministic reverse updates depending on the sampler.

```figure
monte-carlo-pi
```

## Build It

### Step 1: Uniform and inverse CDF sampling

```python
import math
import random

def sample_uniform(a, b):
    return a + (b - a) * random.random()

def sample_exponential_inverse_cdf(lam):
    u = random.random()
    return -math.log1p(-u) / lam
```

Generate 10,000 exponential samples and verify the mean is 1/lambda.

### Step 2: Rejection sampling

```python
def rejection_sample(target_pdf, proposal_sample, proposal_pdf, M):
    while True:
        x = proposal_sample()
        u = random.random()
        if u < target_pdf(x) / (M * proposal_pdf(x)):
            return x
```

Use rejection sampling to draw from a truncated normal distribution. Verify the shape by histogramming the samples.

### Step 3: Importance sampling

```python
def importance_sampling_estimate(f, target_pdf, proposal_pdf, proposal_sample, n):
    total = 0
    for _ in range(n):
        x = proposal_sample()
        w = target_pdf(x) / proposal_pdf(x)
        total += f(x) * w
    return total / n
```

Estimate `E[X^2]` under a standard normal target using a heavier-tailed normal proposal, so the proposal has support wherever the target does. Compare to the known answer `1`. A uniform proposal on a finite interval would miss the normal distribution's tails and would not satisfy the support requirement.

### Step 4: Monte Carlo estimation of pi

```python
def monte_carlo_pi(n):
    inside = 0
    for _ in range(n):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x*x + y*y <= 1:
            inside += 1
    return 4 * inside / n
```

### Step 5: Metropolis-Hastings MCMC

```python
def metropolis_hastings(target_log_pdf, proposal_sample, proposal_log_pdf, x0, n_samples, burn_in):
    samples = []
    x = x0
    for i in range(n_samples + burn_in):
        x_new = proposal_sample(x)
        log_alpha = (target_log_pdf(x_new) + proposal_log_pdf(x, x_new)
                     - target_log_pdf(x) - proposal_log_pdf(x_new, x))
        if math.log(random.random()) < log_alpha:
            x = x_new
        if i >= burn_in:
            samples.append(x)
    return samples
```

Sample from a bimodal distribution (mixture of two Gaussians). Visualize the chain's trajectory.

### Step 6: Gibbs sampling

```python
def gibbs_sampling_2d(conditional_x_given_y, conditional_y_given_x, x0, y0, n_samples, burn_in):
    x, y = x0, y0
    samples = []
    for i in range(n_samples + burn_in):
        x = conditional_x_given_y(y)
        y = conditional_y_given_x(x)
        if i >= burn_in:
            samples.append((x, y))
    return samples
```

### Step 7: Temperature sampling

```python
def softmax(logits):
    max_l = max(logits)
    exps = [math.exp(z - max_l) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def temperature_sample(logits, temperature):
    if temperature == 0:
        return max(range(len(logits)), key=lambda i: logits[i])
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    scaled = [z / temperature for z in logits]
    probs = softmax(scaled)
    return sample_from_probs(probs)
```

Show how temperature changes the output distribution for a set of token logits.

### Step 8: Top-k and top-p sampling

```python
def top_k_sample(logits, k):
    indexed = sorted(enumerate(logits), key=lambda x: -x[1])
    top = indexed[:k]
    top_logits = [l for _, l in top]
    probs = softmax(top_logits)
    idx = sample_from_probs(probs)
    return top[idx][0]

def top_p_sample(logits, p):
    probs = softmax(logits)
    indexed = sorted(enumerate(probs), key=lambda x: -x[1])
    cumsum = 0
    selected = []
    for token_idx, prob in indexed:
        cumsum += prob
        selected.append((token_idx, prob))
        if cumsum >= p:
            break
    sel_probs = [pr for _, pr in selected]
    total = sum(sel_probs)
    sel_probs = [pr / total for pr in sel_probs]
    idx = sample_from_probs(sel_probs)
    return selected[idx][0]
```

### Step 9: Reparameterization trick

```python
def reparam_sample(mu, sigma):
    epsilon = random.gauss(0, 1)
    return mu + sigma * epsilon

def reparam_gradient(mu, sigma, epsilon):
    dz_dmu = 1.0
    dz_dsigma = epsilon
    return dz_dmu, dz_dsigma
```

Demonstrate that gradients flow through the reparameterized sample but not through direct sampling.

### Step 10: Gumbel-Softmax

```python
def gumbel_sample():
    # random.random() can return 0. Clamp away from both log singularities.
    u = min(max(random.random(), 1e-15), 1.0 - 1e-15)
    return -math.log(-math.log(u))

def gumbel_softmax(logits, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    perturbed = [logit + gumbel_sample() for logit in logits]
    return softmax([value / temperature for value in perturbed])
```

Show how decreasing temperature makes the output approach a one-hot vector.

Full implementations with all visualizations are in `code/sampling.py`.

## Use It

With NumPy, vectorized production-style equivalents look like this:

```python
import numpy as np

rng = np.random.default_rng(42)

exponential_samples = rng.exponential(scale=2.0, size=10000)
print(f"Exponential mean: {exponential_samples.mean():.4f} (expected 2.0)")

rate = 0.5
u = rng.random(10000)
inverse_cdf_samples = -np.log1p(-u) / rate
print(f"Inverse-CDF exponential mean: {inverse_cdf_samples.mean():.4f}")

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
temperature = 0.7
scaled = logits / temperature
probs = np.exp(scaled - scaled.max()) / np.exp(scaled - scaled.max()).sum()
token = rng.choice(len(logits), p=probs)
print(f"Sampled token index: {token}")
```

At larger scales, practitioners often use dedicated MCMC libraries. They provide diagnostics and advanced samplers, but adding them here would exceed this course's dependency allowlist; the lesson stays NumPy and standard-library only.

You built these from scratch. Now you know what the library calls are doing.

## Exercises

1. Implement inverse CDF sampling for the Cauchy distribution. The CDF is F(x) = 0.5 + arctan(x)/pi. Generate 10,000 samples and plot the histogram against the true PDF. Notice the heavy tails (extreme values far from center).

2. Use rejection sampling to generate samples from a Beta(2, 5) distribution using a Uniform(0, 1) proposal. Plot the accepted samples against the true Beta PDF. What is the theoretical acceptance rate?

3. Estimate the integral of sin(x) from 0 to pi using Monte Carlo with 1,000, 10,000, and 100,000 samples. Compare the error at each level. Verify that the error scales as O(1/sqrt(N)).

4. Implement Metropolis-Hastings to sample from a 2D distribution p(x, y) proportional to exp(-(x^2 * y^2 + x^2 + y^2 - 8*x - 8*y) / 2). Plot the samples and the chain trajectory. Experiment with different proposal standard deviations.

5. Build a complete text generation demo: given a vocabulary of 10 words with logits, generate sequences of 20 tokens using (a) greedy, (b) temperature=0.7, (c) top-k=3, (d) top-p=0.9. Compare the diversity of outputs across 5 runs.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Sampling | "Drawing random values" | Generating values according to a probability distribution; many generative systems use it to turn model probabilities or noise into outputs |
| Uniform distribution | "All equally likely" | Equal-width subintervals of `[a,b]` have equal probability; individual continuous values each have probability zero |
| Inverse CDF | "Probability transform" | The generalized inverse `F_inverse(U)` converts a uniform draw into a target draw; practical efficiency depends on evaluating the quantile |
| Rejection sampling | "Propose and accept/reject" | Sample from a proposal whose scaled density envelopes the target, then accept by the target-to-envelope ratio |
| Importance sampling | "Reweight samples" | Estimate expectations under `p` from samples under `q`; `q` must cover the relevant support and poor weights can cause huge variance |
| Monte Carlo | "Average random samples" | Approximate expectations by sample averages; for independent finite-variance draws, standard error scales as `1/sqrt(N)` |
| MCMC | "Random walk that converges" | Construct a Markov chain with the target as a stationary distribution, then diagnose convergence, mixing, and effective sample size |
| Metropolis-Hastings | "Accept uphill, sometimes downhill" | Accept proposals using a target-and-proposal density ratio; detailed balance gives stationarity, while additional chain conditions are needed for convergence |
| Gibbs sampling | "One variable at a time" | Draw each variable from its exact full conditional while holding the others fixed; there is no separate accept/reject step |
| Temperature | "Confidence knob" | Divides logits by T before softmax. T<1 sharpens (more confident), T>1 flattens (more diverse) |
| Top-k sampling | "Keep the k best" | Zero out all but the k highest-probability tokens, renormalize, sample. Fixed candidate set size |
| Nucleus sampling (top-p) | "Keep the probable ones" | Keep the smallest set of tokens whose cumulative probability exceeds p. Adaptive candidate set size |
| Reparameterization trick | "Move randomness outside" | Write `z = mu + sigma * epsilon` with parameter-free noise so pathwise gradients can flow through `mu` and `sigma` |
| Gumbel-Softmax | "Soft categorical sampling" | A differentiable relaxation of categorical sampling; finite-temperature and straight-through gradients are biased approximations to the hard choice |
| Stratified sampling | "Forced coverage" | Divide a population or domain into strata and combine within-stratum estimates using the correct stratum weights |
| Burn-in | "Warm-up period" | Initial MCMC states discarded to reduce initialization effects; it cannot fix poor mixing |
| Detailed balance | "Reversibility condition" | p(x) * T(x->y) = p(y) * T(y->x). Sufficient condition for p to be the stationary distribution of a Markov chain |
| Diffusion sampling | "Iterative denoising" | Generate data by starting from noise and applying learned denoising steps. Each step is a conditional sampling operation |

## Further Reading

- [Holbrook (2023): The Metropolis-Hastings Algorithm](https://arxiv.org/abs/2304.07010) - detailed tutorial on MCMC foundations
- [Jang, Gu, Poole (2017): Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) - original Gumbel-Softmax paper
- [Holtzman et al. (2020): The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) - nucleus (top-p) sampling paper
- [Kingma & Welling (2014): Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) - VAE paper introducing the reparameterization trick
- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - DDPM connects sampling to image generation
