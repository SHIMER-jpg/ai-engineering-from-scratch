# Dimensionality Reduction

> High-dimensional data has structure. You find it by looking from the right angle.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations), 03 (Eigenvalues & Eigenvectors), 06 (Probability & Distributions)
**Time:** ~90 minutes

## Learning Objectives

- Implement PCA from scratch: center data, compute the covariance matrix, eigendecompose, and project
- Use explained variance ratio and the elbow method to choose the number of principal components
- Compare PCA, t-SNE, and UMAP for visualizing MNIST digits in 2D and explain their tradeoffs
- Apply kernel PCA with an RBF kernel to separate nonlinear data structures that standard PCA cannot handle

## The Problem

You have a dataset with 784 features per sample. Maybe it is pixel values of handwritten digits. Maybe it is gene expression levels. Maybe it is user behavior signals. You cannot visualize 784 dimensions. You cannot plot them. You cannot even think about them.

Often, many of those 784 features are correlated or irrelevant to the task. The data may lie near a lower-dimensional surface: a handwritten "7," for example, varies through factors such as stroke angle, crossbar length, and slant. This is a useful hypothesis, not a guarantee. Some low-variance directions can still contain important signal.

Dimensionality reduction tries to represent that structure with 2, 10, or 50 coordinates. Different methods preserve different things: PCA preserves variance in linear directions, while t-SNE and UMAP emphasize neighborhoods for visualization. No method automatically knows which structure matters for your downstream task.

## The Concept

### The curse of dimensionality

High-dimensional spaces are unintuitive. Three things break as dimensions grow.

**Relative distance contrast can shrink.** For many common random-data distributions and distance metrics, nearest and farthest distances become similar relative to their overall size as dimension grows. Distance is not universally meaningless, but nearest-neighbor methods become less informative unless the data has useful structure or the metric is chosen carefully.

```text
Dimension    Avg distance ratio (max/min between random points)
2            ~5.0
10           ~1.8
100          ~1.2
1000         ~1.02
```

These numbers are illustrative rather than universal; the ratios depend on the distribution, sample count, and distance metric.

**Most points are near a boundary.** A unit hypercube in \(d\) dimensions has \(2^d\) corners, but it is not correct to say that its uniform volume literally sits at those corners. The useful fact is that a thin boundary region occupies an increasing fraction of the cube as \(d\) grows, so familiar low-dimensional ideas about a well-populated "interior" stop working.

**Coverage can require exponentially more data.** If each axis is divided into 10 bins, a \(d\)-dimensional grid has \(10^d\) cells. Moving from 2D to 20D therefore creates \(10^{18}\) times as many cells. Real data often avoids this worst case by lying near a lower-dimensional structure; dimensionality reduction attempts to exploit that structure.

### PCA: find the directions that matter

Principal Component Analysis (PCA) finds the axes along which your data varies the most. It rotates your coordinate system so the first axis captures the most variance, the second captures the next most, and so on.

Each row of \(X\in\mathbb{R}^{n\times d}\) is one sample and each column is one feature. PCA first centers every feature:

\[
X_c = X - \mathbf{1}\mu^T,
\qquad
\mu_j = \frac{1}{n}\sum_{i=1}^{n}X_{ij}.
\]

Centering moves the data cloud to the origin without changing its shape. It is essential: without it, PCA would find directions large relative to the coordinate origin rather than directions of variation around the data mean. Features measured in very different units may also need standardization before PCA; that choice changes the question from "which raw features vary most?" to "which standardized features vary together?"

The algorithm:

```text
1. Center the data        (subtract the mean from each feature)
2. Compute covariance     (how features move together)
3. Eigendecomposition     (find the principal directions)
4. Sort by eigenvalue     (biggest variance first)
5. Project               (keep top k eigenvectors, drop the rest)
```

Why eigendecomposition? The covariance matrix is symmetric and positive semi-definite. Its eigenvectors are orthogonal directions in feature space. The eigenvalues tell you how much variance each direction captures. The eigenvector with the largest eigenvalue points along the direction of maximum variance.

The sample covariance matrix is

\[
C = \frac{1}{n-1}X_c^T X_c.
\]

Entry \(C_{jk}\) measures whether features \(j\) and \(k\) tend to move together. Because \(C=C^T\), it has an orthonormal eigenbasis. This is the bridge from eigenvectors to PCA: if \(Cv=\lambda v\), then \(v\) is a direction the covariance transformation does not rotate, and

\[
\operatorname{Var}(X_cv)=v^TCv=\lambda
\]

for a unit eigenvector \(v\). Therefore, sorting eigenvectors by eigenvalue sorts directions by their measured variance. PCA components are data-dependent rotated axes, not necessarily the standard coordinate axes.

```mermaid
graph LR
    A["Original data (2D)\nData spread in both\nx and y directions"] -->|"PCA rotation"| B["After PCA\nPC1 captures the elongated spread\nPC2 captures the narrow spread\nDrop PC2 and you lose little info"]
```

- **Before PCA:** Data cloud is spread diagonally across both x and y axes
- **After PCA:** Coordinate system is rotated so PC1 aligns with the direction of maximum variance (elongated spread) and PC2 aligns with the direction of minimum variance (narrow spread)
- **Dimensionality reduction:** Dropping PC2 projects the data onto PC1, losing little variance in this particular narrow direction

### Explained variance ratio

Each principal component captures a fraction of the total variance. The explained variance ratio tells you how much.

```text
Component    Eigenvalue    Explained ratio    Cumulative
PC1          4.73          0.473              0.473
PC2          2.51          0.251              0.724
PC3          1.12          0.112              0.836
PC4          0.89          0.089              0.925
...
```

When cumulative explained variance reaches 0.95, those components preserve 95% of the dataset's total sample variance. That does **not** mean they preserve 95% of all useful information: a low-variance direction can be predictive, and a high-variance direction can be nuisance variation.

### Choosing the number of components

Three strategies:

1. **Threshold.** Keep enough components to explain a chosen amount of variance, often 90-95%. This is a convenience rule, not a universal optimum.
2. **Elbow method.** Plot explained variance per component and look for a sharp drop-off. Many datasets have no clear elbow.
3. **Downstream performance.** Fit PCA inside each training split, sweep \(k\), and select it with validation data. Reserve the test set for one final estimate; choosing \(k\) from test accuracy leaks test information.

### t-SNE: preserve neighborhoods

t-Distributed Stochastic Neighbor Embedding (t-SNE) is designed for visualization. It maps high-dimensional data to 2D (or 3D) while preserving which points are near each other.

The intuition: in the original space, convert pairwise distances into neighborhood probabilities. Then optimize a 2D arrangement whose neighborhood probabilities resemble them. t-SNE uses a heavy-tailed Student-t distribution in the low-dimensional map so moderately distant points have room to separate. The match is imperfect, so nearby points are encouraged to remain nearby rather than guaranteed to do so.

Key properties of t-SNE:
- Non-linear. It can unfold complex manifolds that PCA cannot.
- Stochastic. Different runs produce different layouts.
- Perplexity roughly controls the effective neighborhood scale; useful values depend on sample count and data structure, so a range should be checked.
- Cluster sizes, gaps, shapes, and even apparent cluster count can be artifacts. Inspect multiple seeds and perplexities, and do not infer separation from the plot alone.
- The original formulation requires quadratic pairwise work and storage; common optimized variants improve this, but t-SNE remains primarily a visualization tool.
- A fitted t-SNE map is generally not a stable feature transform for unseen production samples.

### UMAP: faster, better global structure

Uniform Manifold Approximation and Projection (UMAP) also constructs a neighborhood representation and optimizes a low-dimensional layout. It is often faster than standard t-SNE because implementations use approximate nearest-neighbor graphs. It may retain more large-scale organization on some datasets, but global distances and cluster positions are still not guaranteed to be faithful.

UMAP builds a weighted graph in high-dimensional space (the "fuzzy topological representation") and then finds a low-dimensional layout that preserves this graph as well as possible.

Key parameters:
- `n_neighbors`: how many neighbors define local structure (similar to perplexity). Higher values preserve more global structure.
- `min_dist`: how tightly points pack together in the output. Lower values create denser clusters.

UMAP is also stochastic and sensitive to preprocessing, metric, seed, and hyperparameters. A visually separated island is evidence to investigate, not proof of a real class or biological population.

### When to use which

| Method | Use case | Preserves | Speed |
|--------|----------|-----------|-------|
| PCA | Preprocessing before training | Global variance | Fast relative to nonlinear methods; scale depends on samples and features |
| PCA | Quick exploratory visualization | Linear structure | Fast |
| t-SNE | Exploratory 2D plots | Local neighborhood probabilities | Often slow; practical scale depends on implementation |
| UMAP | 2D visualization at larger scale | Neighborhood graph; sometimes broader structure | Often faster; scale depends on memory and implementation |
| PCA | Feature reduction for models | Variance-ranked features | Fast |
| t-SNE / UMAP | Generating hypotheses about neighborhoods | Approximate local structure | Medium to slow |

Rule of thumb: use PCA for an explicit linear transform, preprocessing, and compression. Use t-SNE or UMAP to explore possible structure in 2D, then verify apparent patterns in the original feature space or with quantitative validation.

### Kernel PCA

Standard PCA finds linear subspaces. It rotates your coordinate system and drops axes. But what if the data lies on a nonlinear manifold? For example, projecting concentric circles onto one linear axis usually overlaps the rings, so a one-dimensional linear PCA representation is poor for separating them.

Kernel PCA applies PCA in a high-dimensional feature space induced by a kernel function, without explicitly computing the coordinates in that space. This is the kernel trick -- the same idea behind SVMs.

The algorithm:
1. Compute the Gram matrix \(K\), where \(K_{ij}=k(x_i,x_j)\).
2. Center it in feature space: \(K_c=HKH\), where \(H=I-\frac{1}{n}\mathbf{1}\mathbf{1}^T\).
3. Eigendecompose \(K_c\).
4. Normalize the retained eigenvectors. For a unit eigenvector \(v_j\) of \(K_c\), the training coordinates are proportional to \(\sqrt{\lambda_j}v_j\); projecting a new point requires its centered kernel similarities to the training points.

The kernel trick avoids writing the possibly huge feature coordinates explicitly, but the \(n\times n\) kernel matrix is still materialized. Kernel PCA also has hyperparameters such as RBF \(\gamma\); a poor choice can erase useful structure or overfit local detail.

Common kernel functions:

| Kernel | Formula | Good for |
|--------|---------|----------|
| RBF (Gaussian) | \(\exp(-\gamma\lVert x-y\rVert^2)\) | Smooth, local similarity at a chosen bandwidth |
| Polynomial | \((x^Ty+c)^p\) | Interactions up to a chosen polynomial degree |
| Sigmoid | \(\tanh(\alpha x^Ty+c)\) | Some neural-network-like similarities; not positive semi-definite for every parameter choice |

When to use kernel PCA vs standard PCA:

| Criterion | Standard PCA | Kernel PCA |
|-----------|-------------|------------|
| Data structure | Linear subspace | Nonlinear manifold |
| Speed | \(O(\min(n^2d,d^2n))\) for a common exact SVD route | \(O(n^2d+n^3)\) for a dense exact route |
| Interpretability | Components are linear combinations of features | Components lack direct feature interpretation |
| Scalability | Can scale well with truncated or randomized solvers | Kernel matrix is \(n\times n\), so dense methods are memory-limited |
| Reconstruction | Direct inverse transform | Requires pre-image approximation |

The classic example is concentric circles in 2D. Standard PCA projects both rings onto overlapping intervals. With a suitable RBF bandwidth, kernel PCA can produce coordinates in which the rings are easier to separate. This outcome depends on the kernel and its parameters; kernel PCA does not guarantee linear separability.

### Reconstruction Error

How good is your dimensionality reduction? You compressed 784 dimensions to 50. What did you lose?

Measure reconstruction error:
1. Center with the **training** mean: \(X_c=X-\mu\).
2. Project: \(Z=X_cW_k\).
3. Reconstruct in original coordinates: \(\hat X=ZW_k^T+\mu\).
4. Compute a stated error, such as per-entry MSE: \(\operatorname{mean}((X-\hat X)^2)\).

For PCA, reconstruction error has a clean relationship to explained variance:

```text
Average squared Euclidean error per sample = sum of eigenvalues NOT included
Total variance = sum of ALL eigenvalues
Fraction lost = (sum of dropped eigenvalues) / (sum of all eigenvalues)
```

The equality uses the same normalization convention as the covariance estimate. Per-entry MSE additionally divides the squared Euclidean error by the number of features.

The explained variance ratio for each component is:

```text
explained_ratio_k = eigenvalue_k / sum(all eigenvalues)
```

Plotting cumulative explained variance against number of components gives you the "elbow" curve. A candidate number of components is where:
- The curve flattens out (diminishing returns)
- Cumulative variance crosses your threshold (usually 0.90 or 0.95)
- Downstream task performance plateaus

Reconstruction error is useful beyond choosing \(k\). You can use it for anomaly detection: samples with high reconstruction error do not fit the learned linear subspace. This only catches deviations from that subspace; an unusual point that lies inside it can still have low error.

```figure
pca-axes
```

## Build It

### Step 1: PCA from scratch

```python
import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        self.components = eigenvectors[:, :self.n_components].T
        self.eigenvalues = eigenvalues[:self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.eigenvalues / total_var

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
```

### Step 2: Test on synthetic data

```python
np.random.seed(42)
n_samples = 500

t = np.random.uniform(0, 2 * np.pi, n_samples)
x1 = 3 * np.cos(t) + np.random.normal(0, 0.2, n_samples)
x2 = 3 * np.sin(t) + np.random.normal(0, 0.2, n_samples)
x3 = 0.5 * x1 + 0.3 * x2 + np.random.normal(0, 0.1, n_samples)

X_synthetic = np.column_stack([x1, x2, x3])

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_synthetic)

print(f"Original shape: {X_synthetic.shape}")
print(f"Reduced shape:  {X_reduced.shape}")
print(f"Explained variance ratios: {pca.explained_variance_ratio_}")
print(f"Total variance captured: {sum(pca.explained_variance_ratio_):.4f}")
```

### Step 3: MNIST digits in 2D

The repository's runnable examples stay NumPy-only. Download MNIST once through your data pipeline and save arrays named `X` and `y` in a local `mnist.npz`; keeping acquisition separate also makes the experiment reproducible.

```python
with np.load("mnist.npz") as mnist:
    X_mnist = mnist["X"][:5000].astype(float)
    y_mnist = mnist["y"][:5000].astype(int)

pca_mnist = PCA(n_components=50)
X_pca50 = pca_mnist.fit_transform(X_mnist)
print(f"50 components capture {sum(pca_mnist.explained_variance_ratio_):.2%} of variance")

pca_2d = PCA(n_components=2)
X_pca2d = pca_2d.fit_transform(X_mnist)
print(f"2 components capture {sum(pca_2d.explained_variance_ratio_):.2%} of variance")
```

### Step 4: Cross-check PCA with SVD

PCA can also be computed by taking the singular value decomposition (SVD) of the centered data directly. The rows of `Vt` are the same principal directions as the covariance eigenvectors, up to sign. If eigenvalues are repeated, any rotated orthonormal basis within the tied subspace is valid, so compare projection matrices rather than component entries.

```python
X_centered = X_mnist - X_mnist.mean(axis=0)
_, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)

W_eigen = pca_2d.components.T
W_svd = Vt[:2].T
projector_difference = np.linalg.norm(
    W_eigen @ W_eigen.T - W_svd @ W_svd.T
)

svd_eigenvalues = singular_values[:2] ** 2 / (len(X_mnist) - 1)
print(f"Covariance eigenvalues: {pca_2d.eigenvalues}")
print(f"SVD-derived values:     {svd_eigenvalues}")
print(f"Projection-space difference: {projector_difference:.3e}")
```

### Step 5: Compare visualization embeddings

t-SNE and UMAP are specialized algorithms rather than small extensions to PCA. Use a trusted implementation in an environment that provides it, save each resulting `n x 2` embedding, and evaluate several seeds and hyperparameters. The NumPy helper below measures local-neighbor retention; it prevents a visually attractive plot from being the only evidence.

```python
def knn_indices(X, k):
    norms = np.sum(X * X, axis=1)
    squared = norms[:, None] + norms[None, :] - 2 * (X @ X.T)
    squared = np.maximum(squared, 0.0)  # remove tiny negative roundoff
    np.fill_diagonal(squared, np.inf)
    return np.argpartition(squared, kth=k - 1, axis=1)[:, :k]

def neighbor_retention(X_high, X_low, k=15):
    high_neighbors = knn_indices(X_high, k)
    low_neighbors = knn_indices(X_low, k)
    retained = [
        len(set(high_neighbors[i]) & set(low_neighbors[i])) / k
        for i in range(len(X_high))
    ]
    return float(np.mean(retained))

# For moderate subsets only: this simple implementation stores all n^2 distances.
# Repeat for saved PCA, t-SNE, and UMAP embeddings from multiple configurations.
print("PCA neighbor retention:", neighbor_retention(X_mnist, X_pca2d))
```

## Use It

PCA as preprocessing before a classifier:

```python
def nearest_centroid_predict(X_train, y_train, X_query):
    labels = np.unique(y_train)
    centroids = np.vstack([X_train[y_train == label].mean(axis=0) for label in labels])
    squared = np.sum((X_query[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return labels[np.argmin(squared, axis=1)]

rng = np.random.default_rng(42)
order = rng.permutation(len(X_mnist))
train_end = int(0.6 * len(order))
valid_end = int(0.8 * len(order))
train_idx, valid_idx, test_idx = np.split(order, [train_end, valid_end])
X_train, y_train = X_mnist[train_idx], y_mnist[train_idx]
X_valid, y_valid = X_mnist[valid_idx], y_mnist[valid_idx]
X_test, y_test = X_mnist[test_idx], y_mnist[test_idx]

results = {}
for k in [10, 30, 50, 100, 200]:
    pca_k = PCA(n_components=k)
    X_tr = pca_k.fit_transform(X_train)
    X_val = pca_k.transform(X_valid)
    pred = nearest_centroid_predict(X_tr, y_train, X_val)
    acc = np.mean(pred == y_valid)
    var_captured = sum(pca_k.explained_variance_ratio_)
    results[k] = (acc, var_captured)
    print(f"k={k:>3d}  validation_accuracy={acc:.4f}  variance={var_captured:.4f}")

best_k = max(results, key=lambda k: results[k][0])
final_pca = PCA(n_components=best_k).fit(X_train)
X_tr = final_pca.transform(X_train)
X_te = final_pca.transform(X_test)
test_pred = nearest_centroid_predict(X_tr, y_train, X_te)
print(f"Selected k={best_k}; final test accuracy={np.mean(test_pred == y_test):.4f}")
```

Performance may plateau well before 784 dimensions. Choose the operating point on validation data, not on the test set. The PCA mean and components must be fitted on training data only; fitting PCA before splitting lets validation and test samples influence the representation and creates data leakage. In cross-validation, fit a fresh PCA model inside every fold.

## Ship It

This lesson produces:
- `outputs/skill-dimensionality-reduction.md` - a skill for choosing the right dimensionality reduction technique for a given task

## Exercises

1. Modify the PCA class to support `inverse_transform`. Reconstruct MNIST digits from 10, 50, and 200 components. Print the reconstruction error (mean squared difference from the original) for each.

2. Obtain t-SNE embeddings of the same MNIST subset with perplexity values of 5, 30, and 100 from an approved visualization environment. Repeat each setting with several seeds. Compare neighbor retention and describe which visible patterns are stable rather than treating cluster tightness as ground truth.

3. Create a NumPy dataset from 5 latent variables mixed into 50 observed features, then add noise. Apply PCA and study whether the explained-variance curve reveals five dominant directions. Repeat with one low-variance latent variable that determines a binary label; explain why variance alone can miss predictive information.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Curse of dimensionality | "Too many features" | Many geometric and statistical methods degrade with ambient dimension; the exact effect depends on data structure, distribution, and metric. |
| PCA | "Reduce dimensions" | Rotate your coordinate system so the axes align with the directions of maximum variance, then drop the low-variance axes. |
| Principal component | "An important direction" | An eigenvector of the covariance matrix. The direction in feature space along which the data varies most. |
| Explained variance ratio | "How much info this component has" | The fraction of total sample variance captured by one principal component. Variance is not the same as predictive information. |
| Covariance matrix | "How features correlate" | A symmetric matrix where entry \((i,j)\) measures the scale-dependent joint variation of features \(i\) and \(j\). Diagonal entries are individual variances; correlation is normalized covariance. |
| t-SNE | "That cluster plot" | A nonlinear method that maps high-dimensional data to 2D by preserving pairwise neighborhood probabilities. Good for visualization, not for preprocessing. |
| UMAP | "Faster t-SNE" | A nonlinear graph-based method that emphasizes neighborhoods. It is often faster than t-SNE, but global geometry is not guaranteed. |
| Perplexity | "A t-SNE knob" | Controls the effective number of neighbors each point considers. Low perplexity focuses on very local structure. High perplexity captures broader patterns. |
| Manifold | "The surface the data lives on" | A space that locally resembles ordinary Euclidean coordinates and may be embedded in a higher-dimensional space. A sheet of paper crumpled in 3D is the usual geometric analogy. |
| Data leakage | "The model peeked" | Information outside a training split influenced a learned preprocessing step. PCA must learn its mean and components from training data only. |

## Further Reading

- [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) (Shlens) - clear derivation of PCA from the ground up
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg et al.) - interactive guide to t-SNE pitfalls and parameter choices
- [UMAP documentation](https://umap-learn.readthedocs.io/) - theory and practical guidance from the UMAP authors
