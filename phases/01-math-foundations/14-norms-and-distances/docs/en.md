# Norms and Distances

> Your distance function defines what "similar" means. Choose wrong and everything downstream breaks.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 minutes

## Learning Objectives

- Implement L1, L2, cosine, Mahalanobis, Jaccard, and edit distance functions from scratch
- Select the appropriate distance metric for a given ML task and explain why alternatives fail
- Connect L1 and L2 norms to LASSO and Ridge regularization and their geometric constraint regions
- Demonstrate how the same dataset produces different nearest neighbors under different metrics

## The Problem

You have two vectors. Maybe they are word embeddings. Maybe they are user profiles. Maybe they are pixel arrays. You need to know: how close are they?

The answer depends entirely on which distance function you pick. Two data points can be nearest neighbors under one metric and far apart under another. Your KNN classifier, your recommendation engine, your vector database, your clustering algorithm, your loss function -- they all depend on this choice. Get it wrong and your model optimizes for the wrong thing.

There is no universal best distance. L2 is a natural starting point for comparable continuous coordinates. Cosine is common for normalized text embeddings. Jaccard handles sets. Edit distance handles strings. Mahalanobis accounts for correlations. Wasserstein moves probability mass. Each one encodes a different assumption about what "similar" means.

This lesson builds every major distance function from scratch, shows you when each one is the right tool, and demonstrates how the same data produces completely different nearest neighbors depending on which metric you use.

## The Concept

### Norms: measuring vector magnitude

A norm measures the "size" of a vector. A **norm-induced distance** compares two vectors by measuring their difference:

```text
d(a, b) = ||a - b||
```

Not every useful distance comes from a vector norm: edit distance compares strings, Jaccard compares sets, and Wasserstein compares distributions. A norm must satisfy four rules for vectors `x`, `y` and scalar `c`:

```text
||x|| >= 0                         non-negativity
||x|| = 0 exactly when x = 0       definiteness
||c x|| = |c| ||x||                absolute homogeneity
||x + y|| <= ||x|| + ||y||         triangle inequality
```

A **metric** is the corresponding idea for distances between objects: it is non-negative, is zero only for identical objects, is symmetric, and satisfies the triangle inequality. A **similarity** gives larger scores to more alike objects and need not obey metric rules. Keeping these three terms separate prevents several common mistakes later in this lesson.

### L1 Norm (Manhattan distance)

The L1 norm sums the absolute values of all components.

```text
||x||_1 = |x_1| + |x_2| + ... + |x_n|
```

`||x||_1` measures a vector from the origin; the L1 distance between two points is `||a - b||_1`. The same norm-versus-distance distinction applies to L2 and L-infinity below.

It is called Manhattan distance because it measures how far you walk on a city grid where you can only move along axes. No diagonals.

```text
Point A = (1, 1)
Point B = (4, 5)

L1 distance = |4-1| + |5-1| = 3 + 4 = 7

On a grid, you walk 3 blocks east and 4 blocks north.
```

When to use L1:
- High-dimensional sparse data (text features, one-hot encodings)
- When you want robustness to outliers (a single huge difference does not dominate)
- Feature selection problems (L1 regularization promotes sparsity)

Connection to L1 regularization (Lasso): adding `lambda * ||w||_1` to a regression loss penalizes the sum of absolute weight values. At an optimum this often makes some weights exactly zero, which can perform feature selection. It is not a guarantee that every small weight vanishes, and correlated features can make the selected feature unstable. Geometrically, the equivalent constrained problem uses a diamond-shaped feasible region; its corners lie on axes where some weights are zero.

Connection to loss functions: Mean Absolute Error (MAE) is the average L1 distance between predictions and targets. It penalizes all errors linearly, making it robust to outliers compared to MSE.

### L2 Norm (Euclidean distance)

The L2 norm is the straight-line distance. Square root of the sum of squared components.

```text
||x||_2 = sqrt(x_1^2 + x_2^2 + ... + x_n^2)
```

This is the distance you learned in geometry class. Pythagoras in n dimensions.

```text
Point A = (1, 1)
Point B = (4, 5)

L2 distance = sqrt((4-1)^2 + (5-1)^2) = sqrt(9 + 16) = sqrt(25) = 5.0

The straight line, cutting diagonally through the grid.
```

When to use L2:
- Low-to-medium dimensional continuous data
- When the feature scales are comparable
- Physical distances (spatial data, sensor readings)
- Pixel-space baselines when alignment, lighting, and scale are controlled (learned image features are usually more meaningful)

Connection to L2 regularization (Ridge): adding `lambda * ||w||_2^2` to a regression loss penalizes large weights. Unlike L1, it generally does not produce exact zeros. It shrinks weights toward zero, although not necessarily by the same proportion when features differ or are correlated. The equivalent constrained problem has a circular region in two dimensions, with no corners that favor an axis.

Connection to loss functions: Mean Squared Error (MSE) is the average of L2 distances squared. Squaring penalizes large errors more heavily than small ones.

```text
MAE (L1 loss):  |y - y_hat|         Linear penalty. Robust to outliers.
MSE (L2 loss):  (y - y_hat)^2       Quadratic penalty. Sensitive to outliers.
```

### Lp Norms: the general family

L1 and L2 are special cases of the Lp norm. This formula defines a norm for `p >= 1`:

```text
||x||_p = (|x_1|^p + |x_2|^p + ... + |x_n|^p)^(1/p)
```

For `0 < p < 1`, the same expression is sometimes called an Lp **quasi-norm**, but it fails the triangle inequality and therefore is not a norm.

Different values of p produce differently shaped **unit balls**, the points with `||x||_p <= 1`. The points with norm exactly 1 form the boundary, called the unit sphere:

```text
p=1:    Diamond shape      (corners on axes)
p=2:    Circle/sphere      (the usual round ball)
p=3:    Superellipse       (rounded square)
p=inf:  Square/hypercube   (flat sides along axes)
```

### L-infinity Norm (Chebyshev distance)

As p approaches infinity, the Lp norm converges to the maximum absolute component.

```text
||x||_inf = max(|x_1|, |x_2|, ..., |x_n|)
```

The distance between two points is determined by the dimension where they differ the most. The other dimensions do not add to the value unless one becomes the new maximum.

```text
Point A = (1, 1)
Point B = (4, 5)

L-inf distance = max(|4-1|, |5-1|) = max(3, 4) = 4
```

When to use L-infinity:
- When the worst-case deviation in any single dimension matters
- Game boards (a king in chess moves in L-infinity: one step in any direction costs 1)
- Manufacturing tolerances (every dimension must be within spec)

### Cosine Similarity and Cosine Distance

Cosine similarity measures the angle between two vectors, ignoring their magnitudes.

```text
cos_sim(a, b) = (a . b) / (||a||_2 * ||b||_2)
```

For nonzero real vectors it ranges from -1 (opposite directions) to +1 (same direction). Perpendicular vectors have cosine similarity 0. It is **undefined if either vector is zero**, because the denominator is zero. Implementations must reject zero vectors or state an explicit convention.

The common dissimilarity `1 - cosine_similarity` ranges from 0 (same direction) to 2 (opposite direction). Despite its common name, it is not a metric on arbitrary nonzero vectors because it can violate the triangle inequality. Angular distance, based on the angle itself, is the metric alternative on normalized directions.

```text
a = (1, 0)    b = (1, 1)

cos_sim = (1*1 + 0*1) / (1 * sqrt(2)) = 1/sqrt(2) = 0.707
cos_dist = 1 - 0.707 = 0.293
```

Why cosine is common in NLP and embedding retrieval: for count- or TF-IDF-based text vectors, document length often should not determine similarity. Two documents with proportional feature vectors point in the same direction and get cosine similarity 1.0. For learned embeddings, however, vector magnitude may contain signal; whether cosine is appropriate depends on how the model was trained and evaluated.

When to use cosine similarity:
- Text similarity (TF-IDF vectors, word embeddings, sentence embeddings)
- Any domain where magnitude is noise and direction is signal
- Recommendation systems (user preference vectors)
- Embedding search when the embedding model recommends cosine or uses normalized vectors

### Dot Product Similarity vs Cosine Similarity

The dot product of two vectors is:

```text
a . b = a_1*b_1 + a_2*b_2 + ... + a_n*b_n
      = ||a|| * ||b|| * cos(angle)
```

Cosine similarity is the dot product normalized by both magnitudes. When both vectors are already unit-normalized (magnitude = 1), dot product and cosine similarity are identical.

```text
If ||a|| = 1 and ||b|| = 1:
    a . b = cos(angle between a and b)
```

When they differ, dot product includes magnitude information. Scaling one vector by a positive factor scales its score even though its direction is unchanged. Some trained retrieval models intentionally encode confidence, frequency, or popularity in magnitude, but this interpretation is model-dependent rather than automatic.

```text
a = (3, 0)    b = (1, 0)    c = (0, 1)

dot(a, b) = 3     dot(a, c) = 0
cos(a, b) = 1.0   cos(a, c) = 0.0

Both agree on direction, but dot product also reflects magnitude.
```

In practice:
- Use cosine similarity when you want pure directional similarity
- Use dot product when magnitudes carry meaningful information
- Many vector databases support both, but the index metric must match the embedding model and evaluation setup
- If all stored and query embeddings are L2-normalized, dot-product and cosine rankings are identical

### Mahalanobis Distance

Euclidean distance treats all dimensions equally. But if your features are correlated or have different scales, L2 gives misleading results.

Mahalanobis distance accounts for the covariance structure of the data.

```text
d_M(x, y) = sqrt((x - y)^T * S^(-1) * (x - y))
```

where `S` is the covariance matrix estimated from representative data. The transpose turns the difference into a row vector, and `S^(-1)` is the matrix inverse; the whole quadratic expression is a scalar.

Intuitively: Mahalanobis distance first decorrelates and normalizes the data (whitening), then computes L2 distance in that transformed space. If S is the identity matrix (uncorrelated, unit variance features), Mahalanobis distance reduces to Euclidean distance.

This clean formula assumes `S` is positive definite and invertible. If features are redundant or the number of features is large relative to the observations, the sample covariance can be singular or poorly conditioned. Common remedies are removing redundant dimensions, using a shrinkage/regularized covariance such as `S + epsilon I`, or using a pseudoinverse. A noisy inverse can make the resulting distances unstable.

```text
Example: height and weight are correlated.
Someone 6'2" and 180 lbs is not unusual.
Someone 5'0" and 180 lbs is unusual.

Euclidean distance might say they are equally far from the mean.
Mahalanobis distance correctly identifies the second as an outlier
because it accounts for the height-weight correlation.
```

When to use Mahalanobis distance:
- Outlier detection (points with large Mahalanobis distance from the mean are outliers)
- Classification when features have different scales and correlations
- When you have enough representative data to estimate a reliable covariance matrix
- Quality control in manufacturing (multivariate process monitoring)

### Jaccard Similarity (for sets)

Jaccard similarity measures overlap between two sets.

```text
J(A, B) = |A intersect B| / |A union B|
```

It ranges from 0 (no overlap) to 1 (identical sets). Jaccard distance is `1 - Jaccard similarity` and is a metric on finite sets. For two empty sets the formula is `0/0`, so implementations need a convention; a common choice is similarity 1 because the sets are identical.

```text
A = {cat, dog, fish}
B = {cat, bird, fish, snake}

Intersection = {cat, fish}         size = 2
Union = {cat, dog, fish, bird, snake}  size = 5

Jaccard similarity = 2/5 = 0.4
Jaccard distance = 0.6
```

When to use Jaccard:
- Comparing sets of tags, categories, or features
- Document similarity based on word presence (not frequency)
- Near-duplicate detection (MinHash approximation of Jaccard)
- Comparing binary feature vectors interpreted as sets of active features (not arbitrary real-valued vectors)
- Evaluating segmentation models (Intersection over Union = Jaccard)

### Edit Distance (Levenshtein Distance)

Edit distance counts the minimum number of single-character operations needed to transform one string into another. The operations are: insert, delete, or substitute.

```text
"kitten" -> "sitting"

kitten -> sitten  (substitute k -> s)
sitten -> sittin  (substitute e -> i)
sittin -> sitting (insert g)

Edit distance = 3
```

Computed using dynamic programming. Fill a matrix where entry `(i, j)` is the edit distance between the first `i` characters of string A and the first `j` characters of string B.

```text
        ""  s  i  t  t  i  n  g
    ""   0  1  2  3  4  5  6  7
    k    1  1  2  3  4  5  6  7
    i    2  2  1  2  3  4  5  6
    t    3  3  2  1  2  3  4  5
    t    4  4  3  2  1  2  3  4
    e    5  5  4  3  2  2  3  4
    n    6  6  5  4  3  3  2  3
```

When to use edit distance:
- Spell checking and correction
- DNA sequence alignment (with weighted operations)
- Fuzzy string matching
- Deduplication of messy text data

Standard Levenshtein distance uses unit costs and is a metric. Weighted edit costs must be chosen carefully to preserve metric properties. Raw edit distance also grows with string length, so applications comparing very different lengths often normalize it, while explicitly defining what happens for two empty strings.

### KL Divergence (not a distance, but used like one)

KL divergence measures how one probability distribution differs from another. Covered in Lesson 09, but it belongs in this discussion because people use it as a "distance" despite it not being one.

```text
D_KL(P || Q) = sum(p(x) * log(p(x) / q(x)))
```

Critical property: KL divergence is NOT symmetric.

```text
D_KL(P || Q) != D_KL(Q || P)
```

This means it fails the basic requirement of a distance metric. It also does not satisfy the triangle inequality. It is a divergence, not a distance.

For discrete distributions, terms with `p(x) = 0` contribute zero, while any `p(x) > 0` paired with `q(x) = 0` makes `D_KL(P || Q)` infinite. The familiar shorthand that forward KL is "mass-covering" and reverse KL is "mode-seeking" describes common variational-approximation behavior; it is not a universal theorem about every optimization problem.

When you see KL divergence:
- VAEs (the KL term in the ELBO pushes the latent distribution toward a prior)
- Knowledge distillation (student tries to match teacher's distribution)
- RLHF (the KL penalty keeps the fine-tuned model close to the base model)
- Policy gradient methods (constraining policy updates)

### Wasserstein Distance (Earth Mover's Distance)

Wasserstein distance measures the minimum "work" needed to transform one probability distribution into another. Think of it as: if one distribution is a pile of dirt and the other is a hole, how much dirt do you have to move and how far?

```text
W(P, Q) = inf over all transport plans gamma of E[d(x, y)]
```

The transport plans must preserve the mass of both distributions, and `d(x, y)` is a chosen ground cost between locations. For one-dimensional probability distributions with finite first moments, the 1-Wasserstein distance simplifies to the integral of the absolute difference of their cumulative distribution functions:

```text
W_1(P, Q) = integral |CDF_P(x) - CDF_Q(x)| dx
```

Why Wasserstein matters:
- With a valid ground metric and appropriate finite moments, Wasserstein distance is a true metric
- It can vary smoothly as separated distributions move, whereas KL may be infinite when their supports do not overlap
- This geometry motivates WGANs; in practice a constrained critic estimates the distance and can provide a more informative training signal, but it does not eliminate all GAN instability

```text
Distributions with no overlap:

P: [1, 0, 0, 0, 0]    Q: [0, 0, 0, 0, 1]

KL divergence: infinity (log of zero)
Wasserstein: 4 (move all mass 4 bins)
```

Here Wasserstein changes with the separation between the bins, while KL is infinite. In a WGAN, gradients come from the learned critic approximation rather than from evaluating this discrete example directly.

When to use Wasserstein:
- GAN training (WGAN, WGAN-GP)
- Comparing distributions that may not overlap
- Optimal transport problems
- Image retrieval (comparing color histograms)

### Why Different Tasks Need Different Distances

The table below gives **common starting points**, not universal winners. Validate the metric on the real task, because preprocessing, feature representation, and model training determine what closeness means.

| Task | Common starting point | Why / caveat |
|------|--------------|-----|
| Text similarity | Cosine | Often useful when magnitude is nuisance; follow the embedding model's training setup |
| Image pixel comparison | L2 | Simple baseline for aligned, equally scaled pixels; perceptual features are often better |
| Sparse high-dim features | L1 | Robust, does not amplify rare large differences |
| Set overlap (tags, categories) | Jaccard | Data is naturally set-valued, not vectorial |
| String matching | Edit distance | Operations map to human editing intuition |
| Outlier detection | Mahalanobis | Accounts for feature correlations and scales |
| Comparing distributions | KL divergence | Directional mismatch measure when support conditions are handled; not a metric |
| GAN training | Wasserstein objective | Can provide a smoother geometry for separated distributions when critic constraints are enforced |
| Embeddings (vector DB) | Cosine, dot product, or L2 | Must match how the embedding model was trained and normalized |
| Recommendation | Dot product | Useful when the model was trained so magnitude carries signal |
| DNA sequences | Weighted edit distance | Substitution costs vary by nucleotide pair |
| Manufacturing QC | L-infinity | Worst-case deviation in any dimension matters |

### Connection to Loss Functions

Some loss functions are built from distances, but a loss need not be a metric: it may be asymmetric, squared, margin-based, or defined on probability distributions.

```text
Loss function       Distance it uses       Behavior
MSE                 L2 squared             Penalizes large errors heavily
MAE                 L1                     Penalizes all errors equally
Huber loss          L1 for large errors,   Best of both: robust to outliers,
                    L2 for small errors    smooth gradient near zero
Cross-entropy       H(P) + KL(P || Q)      Minimizing over Q matches P; not itself a metric
Hinge loss          max(0, 1 - y*f(x))     Penalizes insufficient classification margin
Triplet loss        L2 (typically)         Pulls positives close, pushes
                                           negatives away
Contrastive loss    L2                     Similar pairs close, dissimilar
                                           pairs beyond margin
```

### Connection to Regularization

Regularization adds a norm penalty on the weights to the loss function.

```text
L1 regularization (Lasso):   loss + lambda * ||w||_1
  -> Sparse weights. Some weights become exactly zero.
  -> Automatic feature selection.
  -> Solution has corners (non-differentiable at zero).

L2 regularization (Ridge):   loss + lambda * ||w||_2^2
  -> Small weights. All weights shrink toward zero.
  -> No feature selection (nothing goes to exactly zero).
  -> Smooth solution everywhere.

Elastic Net:                  loss + lambda_1 * ||w||_1 + lambda_2 * ||w||_2^2
  -> Combines sparsity of L1 with stability of L2.
  -> Can select correlated features more stably than pure L1, but does not enforce group-wise selection like group Lasso.
```

Why L1 produces sparsity but L2 does not: picture the constraint region in 2D weight space. L1 is a diamond, L2 is a circle. The loss function's contours (ellipses) are most likely to touch the diamond at a corner, where one weight is zero. They touch the circle at a smooth point, where both weights are nonzero.

### Nearest Neighbor Search

Every distance function implies a nearest neighbor search problem: given a query point, find the closest points in a dataset.

A brute-force exact search is `O(n * d)` per query for `n` dense `d`-dimensional vectors. Specialized exact indexes can help in low dimensions, but their advantage often fades as dimensionality rises.

Before nearest-neighbor search, scale features deliberately. Otherwise a feature measured in thousands can dominate one measured between 0 and 1 under L1 or L2. Standardization, whitening, or model-specific normalization changes the geometry and must be fit on training data to avoid leakage.

High-dimensional spaces add another problem: distances often concentrate, so the nearest and farthest points become less distinguishable. Indexes such as KD-trees also lose effectiveness. Dimensionality reduction, a learned embedding, or a task-specific metric can be more important than changing the search algorithm.

Approximate Nearest Neighbor (ANN) algorithms trade a small amount of accuracy for massive speed gains:

```text
Algorithm         Approach                      Used by
KD-trees          Axis-aligned space partition   scikit-learn (low-dim)
Ball trees        Nested hyperspheres            scikit-learn (medium-dim)
LSH               Random hash projections        Near-duplicate detection
HNSW              Hierarchical navigable         FAISS, Qdrant, Weaviate
                  small-world graph
IVF               Inverted file index with       FAISS (billion-scale)
                  cluster-based search
Product quant.    Compress vectors, search       FAISS (memory-constrained)
                  in compressed space
```

HNSW (Hierarchical Navigable Small World) is a widely used algorithm in modern vector databases. It builds a multi-layer graph where each node connects to approximate neighbors. Search starts at a sparse top layer for long jumps and descends toward denser layers for local refinement. ANN is not automatically compatible with every distance: the index must be configured for the intended metric or similarity, and recall should be measured against exact results on representative queries.

```figure
norm-unit-balls
```

## Build It

### Step 1: All norm and distance functions

See `code/distances.py` for the complete implementation. Every function is built from scratch using only basic Python math.

### Step 2: Same data, different distances, different neighbors

The demo in `distances.py` creates a dataset, picks a query point, and shows how the nearest neighbor changes depending on the distance metric. The point that is "closest" under L1 may not be closest under L2 or cosine.

### Step 3: Embedding similarity search

The code includes a mock embedding similarity search that finds the most similar "documents" to a query using cosine similarity vs L2 distance, showing that the rankings can differ.

## Use It

The most common practical use: finding similar items in a vector database.

```python
import numpy as np

def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # Convention for this demo: a zero vector has similarity 0 to everything.
    # Mathematically its cosine similarity is undefined, so production code may reject it.
    norms = np.where(norms == 0, 1, norms)
    X_normalized = X / norms
    return X_normalized @ X_normalized.T

embeddings = np.random.randn(1000, 768)

sim_matrix = cosine_similarity_matrix(embeddings)

query_idx = 0
similarities = sim_matrix[query_idx]
top_k = np.argsort(similarities)[::-1][1:6]
print(f"Top 5 most similar to item 0: {top_k}")
print(f"Similarities: {similarities[top_k]}")
```

When you call `model.encode(text)` and then search a vector database, the embedding model maps text to vectors. A brute-force search scores the query against every stored vector; an ANN index instead examines a strategically chosen subset to approximate the same top results. The configured score and any query/document normalization must match the embedding model's intended retrieval setup.

## Exercises

1. Compute L1, L2, and L-infinity distances between (1, 2, 3) and (4, 0, 6). Verify that L-inf <= L2 <= L1 always holds for any pair of points. Prove why this ordering is guaranteed.

2. Create two vectors where cosine similarity is high (> 0.9) but L2 distance is large (> 10). Explain geometrically what is happening. Then create two vectors where cosine similarity is low (< 0.3) but L2 distance is small (< 0.5).

3. Implement a function that takes a dataset and a query point and returns the nearest neighbor under L1, L2, cosine, and Mahalanobis distance. Find a dataset where all four disagree on which point is nearest.

4. Compute the Wasserstein distance between [0.5, 0.5, 0, 0] and [0, 0, 0.5, 0.5] by hand using the CDF method. Then compute it between [0.25, 0.25, 0.25, 0.25] and [0, 0, 0.5, 0.5]. Which is larger and why?

5. Implement MinHash for approximate Jaccard similarity. Generate 100 random sets, compute exact Jaccard for all pairs, and compare with MinHash approximation using 50, 100, and 200 hash functions. Plot the approximation error.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Norm | "Size of a vector" | A function that maps a vector to a non-negative scalar, satisfying triangle inequality, absolute homogeneity, and zero only for the zero vector |
| L1 norm | "Manhattan distance" | Sum of absolute component values. Produces sparsity in optimization. Robust to outliers |
| L2 norm | "Euclidean distance" | Square root of sum of squared components. The straight-line distance in Euclidean space |
| Lp norm | "Generalized norm" | For `p >= 1`, the p-th root of the sum of p-th powers of absolute components; for `0 < p < 1` it is only a quasi-norm |
| L-infinity norm | "Max norm" or "Chebyshev distance" | The maximum absolute component value. The limit of Lp as p approaches infinity |
| Cosine similarity | "Angle between vectors" | Dot product normalized by both magnitudes; ranges from -1 to +1 for nonzero real vectors and is undefined for a zero vector |
| Cosine distance | "1 minus cosine similarity" | A common dissimilarity from 0 to 2; it is not generally a metric because triangle inequality can fail |
| Dot product | "Unnormalized cosine" | Sum of component-wise products. Equals cosine similarity times both magnitudes |
| Mahalanobis distance | "Correlation-aware distance" | L2 distance after covariance-based scaling; requires a reliable invertible or regularized covariance estimate |
| Jaccard similarity | "Set overlap" | Size of intersection divided by size of union; also applies to binary vectors interpreted as sets |
| Edit distance | "Levenshtein distance" | Minimum insertions, deletions, and substitutions to transform one string into another under specified costs |
| KL divergence | "Distance between distributions" | Not a true distance (not symmetric). Measures extra bits from using Q to encode P |
| Wasserstein distance | "Earth mover's distance" | Minimum transport cost between equal-mass distributions; a metric when built from a valid ground metric |
| Approximate nearest neighbor | "ANN search" | Algorithms (HNSW, LSH, IVF) that find approximately closest points much faster than exact search |
| HNSW | "The vector DB algorithm" | Hierarchical Navigable Small World graph. Multi-layer graph for fast approximate nearest neighbor search |
| L1 regularization | "Lasso" | Adding the L1 norm of weights to the loss. Drives weights to zero (sparsity) |
| L2 regularization | "Ridge" or often "weight decay" | Ridge adds the squared L2 norm to the loss; optimizer weight decay is equivalent only under particular optimizers/settings |
| Elastic Net | "L1 + L2" | Combines sparsity and shrinkage and can be more stable than L1 with correlated features |

## Further Reading

- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) - Meta's library for billion-scale ANN search
- [Wasserstein GAN (Arjovsky et al., 2017)](https://arxiv.org/abs/1701.07875) - the paper that introduced Earth Mover's distance to GANs
- [Locality-Sensitive Hashing (Indyk & Motwani, 1998)](https://dl.acm.org/doi/10.1145/276698.276876) - foundational ANN algorithm
- [Efficient Estimation of Word Representations (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781) - Word2Vec, where cosine similarity became the default for embeddings
- [sklearn.neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) - practical guide to distance metrics and neighbor algorithms in scikit-learn
