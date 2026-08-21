# Stochastic Processes

> Randomness with structure. The math behind random walks, Markov chains, and diffusion models.

**Type:** Learn
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 06-07 (probability, Bayes)
**Time:** ~75 minutes

## Learning Objectives

- Simulate 1D and 2D random walks and verify the sqrt(n) scaling of displacement
- Build a Markov chain simulator and compute its stationary distribution via eigendecomposition
- Implement Metropolis-Hastings MCMC and Langevin dynamics for sampling from target distributions
- Connect the forward diffusion process to Brownian motion and explain how the reverse process generates data

## The Problem

Many AI systems involve randomness that evolves over time. Not static randomness -- structured, sequential randomness where each step depends on what came before.

A **stochastic process** is a collection of random variables indexed by time, written \(\{X_t\}_{t \ge 0}\). A random variable is a numerical outcome whose value is uncertain; the index \(t\) says when that outcome is observed. One realization, such as one simulated walk or one generated token sequence, is called a **sample path**. A process can have memory or be memoryless: “stochastic process” is the broad category, while a Markov chain is one special case.

Language models generate tokens one at a time. Each token depends on the previous context. The model outputs a probability distribution, samples from it, and moves on. That is a stochastic process.

Diffusion models add noise to an image step by step until its distribution is close to a simple Gaussian. Generation starts from Gaussian noise and follows learned reverse transitions toward the data distribution. Both the forward and reverse sequences are modeled as Markov chains.

Reinforcement learning agents take actions in an environment. Each action leads to a new state with some probability. The agent follows a random policy in a random world. The whole thing is a Markov decision process.

MCMC sampling -- the backbone of Bayesian inference -- constructs a Markov chain whose stationary distribution is the posterior you want to sample from.

All of these build on four foundational ideas:
1. Random walks -- the simplest stochastic process
2. Markov chains -- structured randomness with a transition matrix
3. Langevin dynamics -- gradient descent with noise
4. Metropolis-Hastings -- sampling from any distribution

## The Concept

### Random Walks

Start at position 0. At each step, flip a fair coin. Heads: move right (+1). Tails: move left (-1).

After \(n\) steps, your position is the sum of \(n\) random \(+1/-1\) values. The expected **signed position** is 0 because the walk is unbiased. Its standard deviation is \(\sqrt{n}\), so a typical displacement has size on the order of \(\sqrt{n}\). More precisely, the expected absolute distance is approximately \(\sqrt{2n/\pi}\), not exactly \(\sqrt{n}\).

This is counterintuitive. The walk is fair -- no drift in either direction. But over time, it wanders further and further from where it started. The standard deviation after n steps is sqrt(n).

```text
Step 0:  Position = 0
Step 1:  Position = +1 or -1
Step 2:  Position = +2, 0, or -2
...
Step 100: Standard deviation = 10
Step 10000: Standard deviation = 100
```

**In 2D**, the walk moves up, down, left, or right with equal probability. Its root-mean-square distance from the origin is \(\sqrt{n}\); individual paths are jagged and self-intersecting.

**Why sqrt(n)?** Each step is +1 or -1 with equal probability. After n steps, the position S_n = X_1 + X_2 + ... + X_n where each X_i is +/-1. The variance of each step is 1, and the steps are independent, so Var(S_n) = n. Standard deviation = sqrt(n). By the central limit theorem, S_n / sqrt(n) converges to a standard normal distribution.

This square-root law appears when independent, finite-variance fluctuations are added. For example, the standard error of an average over a batch often decreases like \(1/\sqrt{B}\). Transformer attention uses a separate but related variance-control idea: dividing dot products by \(\sqrt{d_k}\) keeps their scale from growing with dimension. Neither rule is universal when samples are strongly correlated or have heavy tails.

**Connection to Brownian motion.** Introduce a time step \(\Delta t=1/n\) and scale each spatial step by \(\sqrt{\Delta t}=1/\sqrt{n}\). Then one unit of time contains \(n\) increments whose total variance is \(n(1/n)=1\). As the grid becomes finer, the whole interpolated path converges in distribution to Brownian motion \(B_t\), not merely point by point. At each fixed time, \(B_t \sim \mathcal N(0,t)\).

Brownian motion is the mathematical foundation of diffusion. It models the random jiggling of particles in a fluid, the fluctuations of stock prices, and -- crucially -- the noise process in diffusion models.

**Gambler's ruin.** A random walker starting at position k, with absorbing barriers at 0 and N. What is the probability of reaching N before 0? For a fair walk: P(reach N) = k/N. This is surprisingly simple and elegant. It connects to the theory of martingales -- the fair random walk is a martingale (expected future value = current value).

### Markov Chains

A Markov chain is a stochastic process whose next-state distribution depends only on its current state, not on the earlier path. This lesson studies **time-homogeneous** chains, where the same transition probabilities apply at every step; more general Markov chains can change their transition rule with time.

```text
P(X_{t+1} = j | X_t = i, X_{t-1} = ...) = P(X_{t+1} = j | X_t = i)
```

This is the Markov property. It means you can describe the entire dynamics with a transition matrix P:

```text
P[i][j] = probability of going from state i to state j
```

Each row of P sums to 1 (you must go somewhere).

**Example -- Weather:**

```text
States: Sunny (0), Rainy (1), Cloudy (2)

P = [[0.7, 0.1, 0.2],    (if sunny: 70% sunny, 10% rainy, 20% cloudy)
     [0.3, 0.4, 0.3],    (if rainy: 30% sunny, 40% rainy, 30% cloudy)
     [0.4, 0.2, 0.4]]    (if cloudy: 40% sunny, 20% rainy, 40% cloudy)
```

A **state distribution** records the probability of being in each state before a particular transition. A stationary distribution \(\pi\) is unchanged by the transition, so \(\pi P=\pi\). It is a left eigenvector of \(P\) with eigenvalue 1.

Here the lesson uses the **row-vector convention**. A distribution \(\mu_t\) is a row vector, so

\[
\mu_{t+1}=\mu_tP, \qquad \pi=\pi P.
\]

If you instead store distributions as column vectors, the update is \(\mu_{t+1}=P^T\mu_t\). Mixing these conventions is a common source of transposition bugs. A stationary distribution means “unchanged by one transition”; it does not by itself guarantee that every starting distribution converges to it.

For the weather chain, the stationary distribution is approximately \([0.5455, 0.1818, 0.2727]\). Because this particular finite chain is irreducible and aperiodic, the distribution at time \(t\) converges to \(\pi\) from any initial distribution. Separately, the fraction of time a long sample path spends in each state also approaches these values.

```mermaid
graph LR
    S["Sunny"] -->|0.7| S
    S -->|0.1| R["Rainy"]
    S -->|0.2| C["Cloudy"]
    R -->|0.3| S
    R -->|0.4| R
    R -->|0.3| C
    C -->|0.4| S
    C -->|0.2| R
    C -->|0.4| C
```

**Computing the stationary distribution.** There are two approaches:

1. **Repeated multiplication**: compute \(\mu_0P^t\). It converges when the chain has the conditions described below.
2. **Eigenvalue method**: find the left eigenvector of P with eigenvalue 1. This is the eigenvector of P^T with eigenvalue 1.

Every finite Markov chain has at least one stationary distribution, but uniqueness and convergence need extra conditions.

**Convergence conditions.** For a finite chain:
- **Irreducible** means every state can eventually reach every other state with positive probability. It guarantees a unique stationary distribution.
- **Aperiodic** means returns to a state are not restricted to multiples of some integer greater than 1. Together with irreducibility, it guarantees \(\mu_0P^t\to\pi\) from any start.

A self-loop is a simple way to make an irreducible chain aperiodic, but ML chains should be checked rather than assumed to satisfy these properties.

**Absorbing states.** A state is absorbing if once you enter it, you never leave (P[i][i] = 1). Absorbing Markov chains model processes with terminal states -- a game that ends, a customer who churns, a token sequence that hits the end-of-text token.

**Mixing time.** How many steps until the chain is “close” to the stationary distribution? Total variation distance measures the largest discrepancy in probability assigned to any event. The mixing time at tolerance \(\varepsilon\) is the first time after which the worst-case starting distribution stays within \(\varepsilon\) of \(\pi\). For finite reversible chains, a larger absolute spectral gap \(1-\max_{i>1}|\lambda_i|\) generally means faster convergence, but \(1/\text{gap}\) is a relaxation timescale, not the exact mixing time.

### Connection to Language Models

An autoregressive language model samples one token from a distribution conditioned on the entire available prefix:

\[
P(x_{t+1}\mid x_1,\ldots,x_t).
\]

It is therefore **not generally a first-order Markov chain over token identities**: the next-token distribution can differ for the same last token when the earlier context differs. It can be represented formally as Markov if the state is the whole current context (or the model's sufficient internal state), but that state grows or changes as generation proceeds. Temperature controls the sharpness of each conditional distribution:

```text
P(token_i) = exp(logit_i / temperature) / sum(exp(logit_j / temperature))
```

- Temperature = 1.0: standard distribution
- Temperature < 1.0: sharper (more deterministic)
- Temperature > 1.0: flatter (more random)
- Temperature -> 0: argmax (greedy)

Top-k sampling truncates to the \(k\) highest-probability tokens. Top-p (nucleus) sampling truncates to the smallest set of tokens whose cumulative probability reaches at least \(p\), then renormalizes. Both modify the model's next-token conditional distribution; calling these fixed token-to-token transition probabilities would discard the role of context.

### Brownian Motion

The continuous-time limit of the random walk. Position B(t) has three properties:
1. B(0) = 0
2. B(t) - B(s) is normally distributed with mean 0 and variance t - s (for t > s)
3. Increments on non-overlapping intervals are independent

Brownian motion has continuous sample paths, but with probability 1 those paths are nowhere differentiable: zooming in reveals fresh variation at every scale. This is why an SDE is defined through random increments rather than an ordinary velocity \(dB_t/dt\).

In discrete simulation, you approximate Brownian motion by:

```text
B(t + dt) = B(t) + sqrt(dt) * z,    where z ~ N(0, 1)
```

The sqrt(dt) scaling is important. It comes from the central limit theorem applied to random walks.

Brownian motion supplies the noise term in a **stochastic differential equation (SDE)**. The notation \(dW_t\) means a Brownian increment: over a short interval \(\Delta t\), it behaves like \(\sqrt{\Delta t}\,z\) with \(z\sim\mathcal N(0,1)\). It is not an ordinary derivative, because Brownian paths are not differentiable.

### Langevin Dynamics

Gradient descent tries to find a minimum of a function. Overdamped Langevin dynamics instead defines an SDE whose stationary density, under suitable regularity and confinement conditions, is proportional to \(\exp(-U(x)/T)\):

\[
dX_t=-\nabla U(X_t)\,dt+\sqrt{2T}\,dW_t.
\]

Replacing \(dt\) by a finite step and \(dW_t\) by \(\sqrt{dt}\,z_t\) gives the Euler--Maruyama discretization:

```text
x_{t+1} = x_t - dt * gradient(U(x_t)) + sqrt(2 * T * dt) * z_t
```

Two forces act on the particle:
1. **Gradient force** (-dt * gradient(U)): pushes toward low energy (like gradient descent)
2. **Random force** (sqrt(2*T*dt) * z): pushes in random directions (exploration)

At temperature \(T=0\), the update reduces to gradient descent with step size \(dt\). At positive temperature, it trades drift toward low energy against random exploration. Smaller \(T\) concentrates the target more strongly near low-energy regions.

The continuous-time SDE has the stated stationary density. The finite-step algorithm is the **unadjusted Langevin algorithm (ULA)** and generally has discretization bias; a step that is too large can be inaccurate or unstable. One can reduce the step, or add a Metropolis accept/reject correction (MALA), when exact asymptotic targeting matters.

**Connection to diffusion models.** The forward process of a diffusion model is:

```text
x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * noise
```

This is a Markov chain that gradually mixes the data with noise. With a suitable schedule and enough steps, the terminal distribution is designed to be **approximately** standard Gaussian; it is not literally pure noise after every finite schedule.

The reverse process -- going from noise back to data -- is also modeled as a Markov chain whose transition parameters are predicted by a neural network. In common DDPM parameterizations the network predicts noise, a denoised sample, or a related quantity; the sampler uses that prediction to form the reverse mean and then may add calibrated noise. “Just subtract the predicted noise” is useful intuition, not the full update rule.

```mermaid
graph LR
    subgraph "Forward Process (add noise)"
        X0["x_0 (data)"] -->|"+ noise"| X1["x_1"]
        X1 -->|"+ noise"| X2["x_2"]
        X2 -->|"..."| XT["x_T (approximately Gaussian)"]
    end
    subgraph "Reverse Process (denoise)"
        XT2["x_T (approximately Gaussian)"] -->|"neural net"| XR2["x_{T-1}"]
        XR2 -->|"neural net"| XR1["x_{T-2}"]
        XR1 -->|"..."| XR0["x_0 (generated data)"]
    end
```

### MCMC: Markov Chain Monte Carlo

Sometimes you need to sample from a distribution p(x) that you can evaluate (up to a constant) but cannot sample from directly. Bayesian posteriors are the classic example -- you know the likelihood times the prior, but the normalizing constant is intractable.

**Metropolis-Hastings** constructs a Markov chain whose stationary distribution is p(x):

1. Start at some position x
2. Propose a new position x' from a proposal distribution Q(x'|x)
3. Compute acceptance ratio: \(a=p(x')Q(x\mid x')/[p(x)Q(x'\mid x)]\)
4. Accept x' with probability min(1, a). Otherwise stay at x.
5. Repeat.

If Q is symmetric (e.g., Q(x'|x) = Q(x|x') = N(x, sigma^2)), the ratio simplifies to a = p(x') / p(x). You only need the ratio of probabilities -- the normalizing constant cancels.

The acceptance rule makes \(p\) stationary. Convergence from the chosen start additionally requires the resulting chain to be able to reach the target's support and to avoid deterministic cycling; in general-state terminology, conditions such as irreducibility, aperiodicity, and positive recurrence matter. Convergence can still be slow if the proposal is too small (highly correlated moves) or too large (many rejections).

**Why it works.** The proposal ratio is essential when \(Q\) is asymmetric: it corrects for proposals that favor one direction. The resulting transition kernel satisfies detailed balance with respect to \(p\), which implies that \(p\) is stationary. Only after the chain has mixed are its marginal draws approximately distributed as \(p\), and consecutive draws remain correlated.

**Practical considerations:**
- **Warm-up / burn-in**: discard an initial adaptation and settling period. This reduces initialization bias but does not prove the retained chain has mixed.
- **Thinning**: keeping every \(k\)-th draw lowers stored autocorrelation but usually throws away useful information; prefer retaining draws and measuring effective sample size unless storage is the constraint.
- **Multiple chains**: run dispersed chains and compare trace behavior, between-chain agreement, and effective sample size. Agreement is evidence, not proof, of convergence.
- **Acceptance rate**: there is no universal optimum. About 23.4% is an asymptotic result for a particular high-dimensional random-walk Metropolis setting; in one dimension the analogous value is about 44%, and other samplers have other behavior.

### Stochastic Processes in AI

A reinforcement-learning environment is usually modeled as a **Markov decision process (MDP)** rather than a plain Markov chain. The next-state distribution depends on both the current state and the agent's action, \(P(s'\mid s,a)\); once a policy chooses actions, it induces a Markov chain over states. This distinction separates environment dynamics from agent behavior.

| Process | AI Application |
|---------|---------------|
| Random walk | Exploration in RL, Node2Vec embeddings |
| Markov chain | Text generation, MCMC sampling |
| Brownian motion | Diffusion models (forward process) |
| Langevin dynamics | Score-based generative models, SGLD |
| Markov decision process | Reinforcement learning |
| Metropolis-Hastings | Bayesian inference, posterior sampling |

```figure
random-walk-diffusion
```

## Build It

### Step 1: Random walk simulator

```python
import numpy as np

def random_walk_1d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    steps = rng.choice([-1, 1], size=n_steps)
    positions = np.concatenate([[0], np.cumsum(steps)])
    return positions


def random_walk_2d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    directions = rng.choice(4, size=n_steps)
    dx = np.zeros(n_steps)
    dy = np.zeros(n_steps)
    dx[directions == 0] = 1   # right
    dx[directions == 1] = -1  # left
    dy[directions == 2] = 1   # up
    dy[directions == 3] = -1  # down
    x = np.concatenate([[0], np.cumsum(dx)])
    y = np.concatenate([[0], np.cumsum(dy)])
    return x, y
```

The 1D walk stores cumulative sums. Each step is +1 or -1. After n steps, the position is the sum. The variance grows linearly with n, so the standard deviation grows as sqrt(n).

### Step 2: Markov chain

```python
class MarkovChain:
    def __init__(self, transition_matrix, state_names=None):
        self.P = np.array(transition_matrix, dtype=float)
        if self.P.ndim != 2 or self.P.shape[0] != self.P.shape[1]:
            raise ValueError("transition matrix must be square")
        if np.any(self.P < 0) or not np.allclose(self.P.sum(axis=1), 1.0):
            raise ValueError("rows must contain nonnegative probabilities summing to 1")
        self.n_states = len(self.P)
        self.state_names = state_names or [str(i) for i in range(self.n_states)]

    def step(self, current_state, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        probs = self.P[current_state]
        return rng.choice(self.n_states, p=probs)

    def simulate(self, start_state, n_steps, seed=None):
        rng = np.random.RandomState(seed)
        states = [start_state]
        current = start_state
        for _ in range(n_steps):
            current = self.step(current, rng)
            states.append(current)
        return states

    def stationary_distribution(self):
        eigenvalues, eigenvectors = np.linalg.eig(self.P.T)
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        if stationary.sum() < 0:
            stationary = -stationary
        stationary[np.abs(stationary) < 1e-12] = 0.0
        stationary = stationary / stationary.sum()
        return stationary
```

The stationary distribution is the left eigenvector of \(P\) with eigenvalue 1. We find it by computing eigenvectors of \(P^T\), because transposing turns left eigenvectors into right eigenvectors. An irreducible finite chain gives a unique answer; a reducible chain can have several eigenvectors at eigenvalue 1, so selecting one numerical eigenvector does not characterize every stationary distribution.

### Step 3: Langevin dynamics

```python
def langevin_dynamics(grad_U, x0, dt, temperature, n_steps, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    trajectory = [x.copy()]
    for _ in range(n_steps):
        noise = rng.randn(*x.shape)
        x = x - dt * grad_U(x) + np.sqrt(2 * temperature * dt) * noise
        trajectory.append(x.copy())
    return np.array(trajectory)
```

The gradient pushes \(x\) toward low energy, while the noise enables exploration. For a sufficiently small step, the long-run distribution approximates \(\exp(-U(x)/T)\); finite \(dt\) introduces the ULA bias described above.

### Step 4: Metropolis-Hastings

```python
def metropolis_hastings(target_log_prob, proposal_std, x0, n_samples, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    samples = [x.copy()]
    accepted = 0
    for _ in range(n_samples - 1):
        x_proposed = x + rng.randn(*x.shape) * proposal_std
        log_ratio = target_log_prob(x_proposed) - target_log_prob(x)
        if np.log(rng.rand()) < log_ratio:
            x = x_proposed
            accepted += 1
        samples.append(x.copy())
    acceptance_rate = accepted / (n_samples - 1)
    return np.array(samples), acceptance_rate
```

This implementation specifically uses a symmetric Gaussian random-walk proposal, so the two proposal-density terms cancel. For an asymmetric proposal, `log_ratio` must also include `log_Q(x | x_proposed) - log_Q(x_proposed | x)`. A lower-density point can still be accepted, which prevents the chain from becoming an optimizer. Diagnose mixing from traces and effective sample size rather than forcing a universal acceptance-rate target.

## Use It

In practice, you use established libraries for these algorithms. But understanding the mechanics matters for debugging and tuning.

```python
import numpy as np

rng = np.random.RandomState(42)
walk = np.cumsum(rng.choice([-1, 1], size=10000))
print(f"Final position: {walk[-1]}")
print(f"Position standard deviation: {np.sqrt(10000):.1f}")
print(f"Actual distance: {abs(walk[-1])}")
```

### numpy for transition matrices

```python
import numpy as np

P = np.array([[0.7, 0.1, 0.2],
              [0.3, 0.4, 0.3],
              [0.4, 0.2, 0.4]])

distribution = np.array([1.0, 0.0, 0.0])
for _ in range(100):
    distribution = distribution @ P

print(f"Stationary distribution: {np.round(distribution, 4)}")
```

Multiplying the initial row distribution by \(P\) repeatedly applies the transition rule. For this irreducible, aperiodic example it converges to the stationary distribution regardless of the start. That conclusion would fail for a periodic chain that oscillates or a reducible chain with separate closed classes.

### Connections to real frameworks

- **Hugging Face Diffusers:** `DDPMScheduler`, used with PyTorch pipelines, supplies DDPM noise schedules and sampling updates
- **NumPyro / PyMC:** use gradient-based MCMC methods such as NUTS for Bayesian inference
- **Gymnasium (RL):** an environment's step function samples the transition and reward of an MDP

### Verifying Markov chain convergence

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.3, 0.7]])

eigenvalues = np.linalg.eigvals(P)
spectral_gap = 1 - sorted(np.abs(eigenvalues))[-2]
print(f"Eigenvalues: {eigenvalues}")
print(f"Spectral gap: {spectral_gap:.4f}")

# Directly check convergence from each possible starting state.
stationary = np.array([0.75, 0.25])
for start in np.eye(len(P)):
    distribution = start.copy()
    for step in range(1, 101):
        distribution = distribution @ P
        tv = 0.5 * np.abs(distribution - stationary).sum()
        if tv < 0.01:
            print(f"start={start}: TV < 0.01 after {step} steps")
            break
```

The reciprocal gap gives a useful relaxation timescale for this finite reversible chain, but it is not an exact mixing-time calculation. The direct total-variation check above answers a concrete question: from each possible start, how many steps are required to get within 0.01 of stationarity? For large chains, exact enumeration is unavailable, so use multiple-chain diagnostics, trace plots, autocorrelation, and effective sample size as complementary evidence. No finite diagnostic proves convergence by itself.

## Ship It

This lesson produces:
- `outputs/prompt-stochastic-process-advisor.md` -- a prompt that helps identify which stochastic process framework applies to a given problem

## Connections

| Concept | Where it shows up |
|---------|------------------|
| Random walk | Node2Vec graph embeddings, exploration in RL |
| Markov chain | Token generation in LLMs, MCMC sampling |
| Brownian motion | Forward diffusion process in DDPM, SDE-based models |
| Langevin dynamics | Score-based generative models, stochastic gradient Langevin dynamics (SGLD) |
| Stationary distribution | MCMC convergence target, PageRank |
| Metropolis-Hastings | Bayesian posterior sampling, simulated annealing |
| Temperature | LLM sampling, Boltzmann exploration in RL, simulated annealing |
| Mixing time | Convergence speed of MCMC, spectral gap analysis |
| Absorbing state | End-of-sequence token, terminal states in RL |
| Detailed balance | Correctness guarantee for MCMC samplers |

Diffusion models deserve special attention. DDPM (Ho et al., 2020) defines a forward Markov chain:

```text
q(x_t | x_{t-1}) = N(x_t; sqrt(1-beta_t) * x_{t-1}, beta_t * I)
```

where beta_t is a noise schedule. After T steps, x_T is approximately N(0, I). The reverse process is parameterized by a neural network that predicts the noise:

```text
p_theta(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t^2 * I)
```

Every step of generation is a step in a learned Markov chain. Understanding Markov chains means understanding how and why diffusion models generate data.

SGLD (Stochastic Gradient Langevin Dynamics) replaces the full-data gradient in a Langevin update with a mini-batch estimate and adds noise calibrated to the step size. With an appropriate decreasing-step schedule and regularity assumptions, it targets an approximate Bayesian posterior. In finite training runs, discretization error, mini-batch noise, poor mixing, and an incorrect noise schedule can all spoil that interpretation, so posterior samples are not “free.”

The key insight across these connections is that stochastic processes describe how uncertainty evolves. Adjusting LLM temperature changes each next-token conditional distribution; training a diffusion model learns the transitions of a reverse noising process; and MCMC constructs a chain intended to converge to a Bayesian posterior. In every case, the exact state definition and convergence assumptions matter.

## Exercises

1. **Simulate 1000 random walks of 10000 steps.** Plot the distribution of final positions. Verify it is approximately Gaussian with mean 0 and standard deviation sqrt(10000) = 100.

2. **Build a text generator using a Markov chain.** Train on a small corpus: for each word, count transitions to the next word. Build the transition matrix. Generate new sentences by sampling from the chain.

3. **Implement simulated annealing** using Metropolis-Hastings. Start at high temperature (accept almost everything) and gradually cool down (accept only improvements). Use it to find the minimum of a function with many local minima.

4. **Compare Langevin dynamics at different temperatures.** Sample from a double-well potential U(x) = (x^2 - 1)^2. At low temperature, samples cluster in one well. At high temperature, they spread across both. Find the critical temperature where the chain mixes between wells.

5. **Implement the forward diffusion process.** Start with a 1D signal (e.g., a sine wave). Add noise progressively over 100 steps with a linear noise schedule and compare the terminal histogram with the intended Gaussian. Then test an oracle denoising step using the known injected noise, and explain why a real reverse process must estimate the needed conditional quantity from noisy input rather than simply undoing an observed noise sample.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Random walk | "Coin-flip movement" | A process where position changes by random increments at each step |
| Markov property | "Memoryless" | The future depends only on the present state, not on the history |
| Transition matrix | "The probability table" | P[i][j] = probability of moving from state i to state j |
| Stationary distribution | "The long-run average" | The distribution pi where pi*P = pi -- the chain's equilibrium |
| Brownian motion | "Random jiggling" | The continuous-time limit of a random walk, B(t) ~ N(0, t) |
| Langevin dynamics | "Gradient descent with noise" | Update rule that combines deterministic gradient and random perturbation |
| MCMC | "Walking toward the target" | Constructing a Markov chain whose stationary distribution is the one you want |
| Metropolis-Hastings | "Propose and accept/reject" | MCMC algorithm that uses acceptance ratios to ensure convergence |
| Temperature | "The randomness knob" | Parameter controlling the tradeoff between exploration and exploitation |
| Diffusion process | "Noise in, noise out" | Forward: gradually add noise. Reverse: gradually remove it. Generates data. |

## Further Reading

- **Ho, Jain, Abbeel (2020)** -- "Denoising Diffusion Probabilistic Models." The DDPM paper that launched the diffusion model revolution. Clear derivation of the forward and reverse Markov chains.
- **Song & Ermon (2019)** -- "Generative Modeling by Estimating Gradients of the Data Distribution." Score-based approach using Langevin dynamics for sampling.
- **Roberts & Rosenthal (2004)** -- "General state space Markov chains and MCMC algorithms." The theory behind when and why MCMC works.
- **Norris (1997)** -- "Markov Chains." The standard textbook. Covers convergence, stationary distributions, and hitting times.
- **Welling & Teh (2011)** -- "Bayesian Learning via Stochastic Gradient Langevin Dynamics." Combines SGD with Langevin dynamics for scalable Bayesian inference.
