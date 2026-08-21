# Graph Theory for Machine Learning

> Graphs are the data structure of relationships. If your data has connections, you need graph theory.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 01-03 (linear algebra, matrices)
**Time:** ~90 minutes

## Learning Objectives

- Build a graph class with adjacency matrix/list representations and implement BFS and DFS traversals
- Compute the graph Laplacian and use its eigenvalues to detect connected components and cluster nodes
- Implement one round of GNN-style message passing as a normalized adjacency matrix multiplication
- Apply spectral clustering to partition a graph using the Fiedler vector

## The Problem

Social networks, molecules, knowledge bases, citation networks, road maps -- all are graphs. Traditional ML treats data as flat tables. Each row is independent. Each feature is a column. But when the structure of connections matters, tables fail.

Consider a social network. You want to predict what product a user will buy. Their purchase history matters, and their friends' purchase histories may add useful signal. The connections tell the model whose information can be combined.

Or consider a molecule. You want to predict if it binds to a protein. The atoms matter, but what really matters is how atoms are bonded to each other. The structure is the data.

Graph Neural Networks (GNNs) are used in areas such as drug discovery, recommendation, fraud detection, and knowledge graph reasoning. Many GNNs build on the same foundation: representing relationships and repeatedly combining information across edges.

You need four things:
1. A way to represent graphs as matrices (so you can multiply them)
2. Traversal algorithms to explore graph structure
3. The Laplacian -- the single most important matrix in spectral graph theory
4. Message passing -- the operation that makes GNNs work

## The Concept

### Graphs: Nodes and Edges

A graph G = (V, E) consists of vertices (nodes) V and edges E. Each edge connects two nodes.

**Directed vs undirected.** In an undirected graph, edge (u, v) means u connects to v AND v connects to u. In a directed graph (digraph), edge (u, v) means u points to v, but not necessarily the reverse.

**Weighted vs unweighted.** In an unweighted graph, edges either exist or they don't. In a weighted graph, each edge has a numerical weight -- a distance, a cost, or a strength. The meaning matters: a large similarity means a strong connection, while a large distance means two nodes are farther apart. The spectral and message-passing formulas below assume nonnegative **connection-strength** weights, not distances.

| Graph type | Example |
|-----------|---------|
| Undirected, unweighted | Facebook friendship network |
| Directed, unweighted | Twitter follow network |
| Undirected, weighted | Road map (distances) |
| Directed, weighted | A transaction network with transfer amounts |

Unless a section explicitly says otherwise, the Laplacian and spectral results in this lesson assume an **undirected graph with nonnegative weights and no self-loops**. Directed graphs need separate choices of in/out degree and usually a directed Laplacian.

### The Adjacency Matrix

The adjacency matrix A is the core representation. For a graph with n nodes:

```text
A[i][j] = 1    if there is an edge from node i to node j
A[i][j] = 0    otherwise
```

We use the convention that `A[i][j]` records the edge from `i` to `j`. For undirected graphs, `A` is symmetric: `A[i][j] == A[j][i]`. For weighted graphs, `A[i][j]` is the edge weight. Some libraries use the transposed directed convention, so always check which index is the source.

**Example -- a triangle:**

```text
Nodes: 0, 1, 2
Edges: (0,1), (1,2), (0,2)

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

An adjacency matrix is one way to feed structure to a GNN; large sparse graphs are usually stored as adjacency lists or edge-index arrays instead of dense `n x n` matrices. Matrix notation remains useful because it describes what the batched operation computes.

### Degree

The degree of a node in an unweighted undirected graph is the number of incident edges. In a weighted graph, the analogous quantity is the **weighted degree** (or strength): sum row `i` of `A`. For directed graphs, row sums are out-degrees and column sums are in-degrees under our adjacency convention.

The degree matrix D is diagonal:

```text
D[i][i] = sum_j A[i][j]
D[i][j] = 0    for i != j
```

For the triangle example: D = diag(2, 2, 2) because every node connects to two others.

Degree is a simple local feature, not a universal measure of importance. A high-degree node is a hub by this definition, but it need not be globally influential. Some empirical networks have heavy-tailed degree distributions; an Erdős-Rényi graph has an approximately Poisson degree distribution in an appropriate sparse regime. Neither statement holds for every social or random graph.

### BFS and DFS

The two fundamental graph traversal algorithms. You need both.

**Breadth-First Search (BFS):** Explore all neighbors first, then neighbors' neighbors. Uses a queue (FIFO).

```text
BFS from node 0:
  Visit 0
  Queue: [1, 2]        (neighbors of 0)
  Visit 1
  Queue: [2, 3]        (add neighbors of 1)
  Visit 2
  Queue: [3]           (neighbors of 2 already visited)
  Visit 3
  Queue: []            (done)
```

BFS finds shortest paths in unweighted graphs. The distance from the start to any node equals the BFS level at which that node is first discovered. This is why BFS is used for hop-count distances in social networks.

**Depth-First Search (DFS):** Go as deep as possible before backtracking. Uses a stack (LIFO) or recursion.

```text
DFS from node 0:
  Visit 0
  Stack: [1, 2]        (neighbors of 0)
  Visit 2               (pop from stack)
  Stack: [1, 3]         (add neighbors of 2)
  Visit 3               (pop from stack)
  Stack: [1]
  Visit 1               (pop from stack)
  Stack: []             (done)
```

DFS is useful for:
- Finding connected components (run DFS from unvisited nodes)
- Cycle detection (the precise test differs for directed and undirected graphs)
- Topological sorting of a directed acyclic graph (reverse DFS finish order)

| Algorithm | Data structure | Finds | Use case |
|-----------|---------------|-------|----------|
| BFS | Queue | Shortest paths | Social network distance, knowledge graph traversal |
| DFS | Stack | Components, cycles | Connectivity, topological sort |

These traversals cover only nodes reachable from the start. With an adjacency list, each reached vertex and edge is processed a constant number of times, so a full traversal is `O(|V| + |E|)`. Scanning a dense adjacency matrix instead costs `O(|V|^2)`. BFS guarantees fewest-edge paths; it does not solve weighted shortest paths unless all edge weights are equal.

### The Graph Laplacian

`L = D - A` is the **combinatorial Laplacian**. It converts local edge connections into a matrix that measures how much a value at each node differs from its neighbors.

For the triangle:

```text
D = [[2, 0, 0],    A = [[0, 1, 1],    L = [[2, -1, -1],
     [0, 2, 0],         [1, 0, 1],         [-1, 2, -1],
     [0, 0, 2]]         [1, 1, 0]]         [-1, -1,  2]]
```

For an undirected graph with nonnegative weights, `L` is symmetric and has these properties:

1. **`L` is positive semidefinite.** For any node-value vector `x`,

   \[
   x^T Lx=\frac12\sum_{i,j}A_{ij}(x_i-x_j)^2\ge 0.
   \]

   Therefore all eigenvalues are nonnegative. Geometrically, the quadratic form is small when connected nodes receive similar values.

2. **The multiplicity of eigenvalue zero equals the number of connected components.** Each component contributes one independent vector that is constant on that component and zero elsewhere. Thus a connected graph has one zero eigenvalue with eigenvector \(\mathbf{1}\).

3. **For a connected graph, the second-smallest eigenvalue \(\lambda_2\) is the Fiedler value (algebraic connectivity).** It is positive exactly when the graph is connected. Within graphs of comparable size and weighting, a small value often signals a bottleneck; raw values should not be compared blindly across differently scaled graphs.

4. **A Fiedler eigenvector suggests a relaxed two-way split.** Thresholding its entries, sometimes at zero and sometimes at a searched threshold, gives a candidate partition. It does not automatically produce the exact best discrete cut for every graph, and a repeated \(\lambda_2\) means the Fiedler direction is not unique.

```mermaid
graph TD
    subgraph "Graph to Matrices"
        G["Graph G"] --> A["Adjacency Matrix A"]
        G --> D["Degree Matrix D"]
        A --> L["Laplacian L = D - A"]
        D --> L
    end
    subgraph "Spectral Analysis"
        L --> E["Eigenvalues of L"]
        L --> V["Eigenvectors of L"]
        E --> C["Connected components (zeros)"]
        E --> F["Connectivity (Fiedler value)"]
        V --> S["Spectral clustering"]
    end
```

### Spectral Properties

The eigenvalues of the adjacency matrix and Laplacian reveal structural properties without any traversal.

Two common alternatives to `L` are the symmetric normalized Laplacian

\[
L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}
\]

and the random-walk Laplacian

\[
L_{\mathrm{rw}}=I-D^{-1}A.
\]

They reduce the dominance of high-degree nodes. These inverses require a convention for isolated nodes; a common implementation sets the corresponding inverse degree to zero and handles isolates separately.

**Spectral clustering** commonly works like this:
1. Compute the Laplacian L
2. Choose a Laplacian variant and compute its `k` smallest-eigenvalue eigenvectors
3. Put those eigenvectors into an `n x k` matrix `U`, so row `i` is node `i`'s new coordinate
4. For the symmetric normalized Laplacian, commonly normalize the rows of `U`, then run k-means on the rows

The constant eigenvector is normally included in this `k`-dimensional embedding. For the special case of a connected graph split into two groups, one can instead use only the Fiedler vector and threshold it. If the graph is already disconnected, the zero-eigenspace identifies its components before any k-means step.

Why can this work? The low-eigenvalue eigenvectors minimize disagreement across heavily weighted edges, so well-connected nodes tend to receive similar coordinates. A bottleneck permits the coordinates to change between groups at relatively low cost. Clear clusters are an assumption of the method, not a guarantee for every graph.

**Random walk connection.** For an undirected weighted graph with positive total degree, `P = D^-1 A` is a row-stochastic transition matrix and `L_rw = I - P`. Within a connected component, its stationary distribution is proportional to weighted degree. Convergence from arbitrary starts additionally needs aperiodicity (for example, a lazy random walk); the relevant normalized spectral gap helps control mixing speed.

### Message Passing

The core operation in many Graph Neural Networks is message passing: each node collects messages from its neighbors, aggregates them, and updates its own state.

```text
h_v^(k+1) = UPDATE(h_v^(k), AGGREGATE({h_u^(k) : u in neighbors(v)}))
```

In the simplest form, AGGREGATE = mean, and UPDATE = linear transform + activation:

```text
h_v^(k+1) = sigma(W * mean({h_u^(k) : u in neighbors(v)}))
```

This is matrix multiplication in disguise. If H is the matrix of all node features and A is the adjacency matrix:

```text
H^(k+1) = sigma(A_norm * H^(k) * W)
```

where `A_norm` is a normalized adjacency matrix. With this lesson's row-source convention, row-normalizing `A` aggregates the features of nodes that the current node points to. For incoming-message semantics on a directed graph, use `A.T` or store edges with the opposite convention. In an undirected graph the distinction disappears.

One round of message passing lets each node use immediate-neighbor information. Two rounds can carry information along paths of at most two edges, and `K` rounds can use a `K`-hop receptive field. That does not mean every distant fact is preserved: repeated averaging can make node representations increasingly alike (**oversmoothing**), and narrow aggregations can lose information (**oversquashing**).

The same local rule must be shared across nodes, and sum/mean/max aggregation must not depend on neighbor order. Consequently, relabeling the nodes relabels the node outputs in the same way (**permutation equivariance**). A graph-level output becomes permutation invariant only after an order-independent readout such as a sum or mean over nodes.

```mermaid
graph LR
    subgraph "Round 0"
        A0["Node A: [1,0]"]
        B0["Node B: [0,1]"]
        C0["Node C: [1,1]"]
    end
    subgraph "Round 1 (aggregate neighbors)"
        A1["Node A: avg(B,C) = [0.5, 1.0]"]
        B1["Node B: avg(A,C) = [1.0, 0.5]"]
        C1["Node C: avg(A,B) = [0.5, 0.5]"]
    end
    A0 --> A1
    B0 --> A1
    C0 --> A1
    A0 --> B1
    C0 --> B1
    A0 --> C1
    B0 --> C1
```

### Concepts and ML Applications

| Concept | ML Application |
|---------|---------------|
| Adjacency matrix / edge list | GNN structure representation |
| Graph Laplacian | Spectral clustering, community detection |
| BFS/DFS | Knowledge graph traversal, path finding |
| Degree distribution | Node importance, feature engineering |
| Message passing | GNN layers (GCN, GAT, GraphSAGE) |
| Eigenvalues of L | Community detection, graph partitioning |
| Spectral clustering | Unsupervised node grouping |
| PageRank | Node importance, web search |

```figure
graph-degree-distribution
```

## Build It

### Step 1: Graph class from scratch

```python
class Graph:
    def __init__(self, n_nodes, directed=False):
        self.n = n_nodes
        self.directed = directed
        self.adj = {i: {} for i in range(n_nodes)}

    def add_edge(self, u, v, weight=1.0):
        self.adj[u][v] = weight
        if not self.directed:
            self.adj[v][u] = weight

    def neighbors(self, node):
        return list(self.adj[node].keys())

    def degree(self, node):
        return len(self.adj[node])

    def weighted_degree(self, node):
        return sum(self.adj[node].values())

    def adjacency_matrix(self):
        import numpy as np
        A = np.zeros((self.n, self.n))
        for u in range(self.n):
            for v, w in self.adj[u].items():
                A[u][v] = w
        return A

    def degree_matrix(self):
        import numpy as np
        D = np.zeros((self.n, self.n))
        for i in range(self.n):
            D[i][i] = self.weighted_degree(i)
        return D

    def laplacian(self):
        if self.directed:
            raise ValueError("This lesson's D - A Laplacian requires an undirected graph")
        return self.degree_matrix() - self.adjacency_matrix()
```

The adjacency list (`self.adj`) stores neighbors efficiently. `degree` counts neighbors, while `weighted_degree` sums connection strengths; `D - A` needs the latter for a weighted graph. This implementation intentionally refuses directed Laplacians because their definition is not just the symmetric formula used here. The adjacency matrix conversion uses numpy because the later eigendecompositions need it.

### Step 2: BFS and DFS

```python
from collections import deque

def bfs(graph, start):
    visited = set()
    order = []
    distances = {}
    queue = deque([(start, 0)])
    visited.add(start)
    while queue:
        node, dist = queue.popleft()
        order.append(node)
        distances[node] = dist
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return order, distances


def dfs(graph, start):
    visited = set()
    order = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for neighbor in reversed(graph.neighbors(node)):
            if neighbor not in visited:
                stack.append(neighbor)
    return order
```

BFS uses a deque (double-ended queue) for `O(1)` `popleft`. DFS uses a list as a stack. With this adjacency-list representation, both inspect each reachable node and edge at most a constant number of times -- `O(|V| + |E|)` for a full traversal.

### Step 3: Connected components and Laplacian eigenvalues

```python
def connected_components(graph):
    if graph.directed:
        raise ValueError("Use a weak- or strong-components algorithm for directed graphs")
    visited = set()
    components = []
    for node in range(graph.n):
        if node not in visited:
            order, _ = bfs(graph, node)
            visited.update(order)
            components.append(order)
    return components


def laplacian_eigenvalues(graph):
    import numpy as np
    L = graph.laplacian()
    eigenvalues = np.linalg.eigvalsh(L)
    return eigenvalues
```

`eigvalsh` is for symmetric matrices -- this Laplacian is symmetric because the graph is undirected. It returns eigenvalues in ascending order. In floating-point code, count values satisfying `abs(value) < tolerance`, not values exactly equal to zero. That zero-eigenvalue count gives the number of undirected connected components.

### Step 4: Spectral clustering

```python
def spectral_clustering(graph, k=2):
    import numpy as np
    if k != 2:
        raise ValueError("This minimal implementation supports only a two-way split")
    L = graph.laplacian()
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    if graph.n < 2 or eigenvalues[1] < 1e-10:
        raise ValueError("Fiedler splitting expects a connected graph with at least two nodes")
    fiedler = eigenvectors[:, 1]

    return (fiedler < 0).astype(int)
```

This intentionally implements only the simple connected, two-way Fiedler split. The eigenvector's sign is arbitrary--multiplying it by `-1` merely swaps label names. A production `k`-way algorithm would construct the `k`-eigenvector embedding described above and run k-means; it would not extend this sign test by merely slicing more columns.

### Step 5: Message passing

```python
def message_passing(graph, features, weight_matrix):
    import numpy as np
    A = graph.adjacency_matrix()
    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    A_norm = A / row_sums
    aggregated = A_norm @ features
    output = aggregated @ weight_matrix
    return output
```

This is one round of neighbor-only message passing. Each node's new features are the weighted average of its outgoing neighbors' features under our convention, transformed by the weight matrix. An isolated node receives the zero vector here. Many practical layers add self-loops or combine the aggregate with the old node state so the node retains its own features. Stacking rounds enlarges the receptive field, subject to the information-loss limits described above.

## Use It

Using the scratch `Graph` class together with NumPy, the same operations compose into a small analysis pipeline:

```python
import numpy as np

graph = Graph(6)
for u, v in [
    (0, 1), (1, 2), (2, 0),  # first dense group
    (3, 4), (4, 5), (5, 3),  # second dense group
    (2, 3),                    # weak bridge between them
]:
    graph.add_edge(u, v)

A = graph.adjacency_matrix()
L = graph.laplacian()

eigenvalues = np.linalg.eigvalsh(L)
print(f"Smallest eigenvalues: {eigenvalues[:5]}")
print(f"Connected components: {len(connected_components(graph))}")
print(f"Two-way spectral labels: {spectral_clustering(graph)}")
```

This keeps the representation and graph conventions visible: traversal uses the adjacency list, while spectral analysis converts the same graph to dense NumPy arrays. Dense matrices require `O(n^2)` memory, so a real large-graph system would use sparse storage and iterative eigensolvers; the lesson stays with the allowlisted tools needed to expose the underlying math.

### numpy spectral analysis

```python
import numpy as np

A = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0]
])

D = np.diag(A.sum(axis=1))
L = D - A

eigenvalues, eigenvectors = np.linalg.eigh(L)
print(f"Eigenvalues: {np.round(eigenvalues, 4)}")
print(f"Fiedler value: {eigenvalues[1]:.4f}")
print(f"Fiedler vector: {np.round(eigenvectors[:, 1], 4)}")

fiedler = eigenvectors[:, 1]
group_a = np.where(fiedler >= 0)[0]
group_b = np.where(fiedler < 0)[0]
print(f"Cluster A: {group_a}")
print(f"Cluster B: {group_b}")
```

Here the Fiedler vector supplies a relaxed coordinate, and zero thresholding turns it into a candidate two-way partition. The eigendecomposition itself is a numerical optimization procedure and can be expensive on large graphs; sparse solvers usually compute only the few eigenvectors needed. Different thresholds or objectives can produce a better discrete cut.

## Ship It

This lesson produces:
- `outputs/skill-graph-analysis.md` -- a skill reference for analyzing graph-structured data

## Connections

| Concept | Where it shows up |
|---------|------------------|
| Adjacency matrix / edge index | GCN, GAT, GraphSAGE structure input |
| Laplacian | Spectral clustering, ChebNet filters |
| BFS | Knowledge graph traversal, shortest path queries |
| Message passing | Many GNN layers, including GCN, GAT, and GraphSAGE |
| Spectral gap | Graph connectivity, mixing time of random walks |
| Degree distribution | Power-law networks, node feature engineering |
| Connected components | Preprocessing, handling disconnected graphs |
| PageRank | Node importance ranking and graph-derived features |

GNNs deserve special mention. The graph convolution operation in GCN (Kipf & Welling, 2017) uses the adjacency matrix with added self-loops, A_hat = A + I:

```text
H^(l+1) = sigma(D_hat^(-1/2) * A_hat * D_hat^(-1/2) * H^(l) * W^(l))
```

where `A_hat = A + I` (adjacency plus self-loops) and `D_hat` is the weighted-degree matrix of `A_hat`. The self-loops let each node include its own features during aggregation. The matrix `D_hat^(-1/2) A_hat D_hat^(-1/2)` performs symmetrically normalized message passing. It is closely related to the normalized Laplacian, `L_sym = I - D^(-1/2) A D^(-1/2)`, which provides the spectral motivation for this GCN propagation rule. This explains the propagation operator; training behavior also depends on learned weights, nonlinearities, data, depth, and optimization.

## Exercises

1. **Implement PageRank from scratch.** Start with uniform scores. At each step: `score(v) = (1-d)/n + d * sum(score(u)/out_degree(u))` for all non-dangling nodes `u` pointing to `v`. Redistribute the score of nodes with zero out-degree uniformly across all nodes. Use `d=0.85`. Run until convergence (change `< 1e-6`). Test on a small web graph.

2. **Find communities using spectral clustering.** Create a graph with two clearly separated clusters (e.g., two cliques connected by a single edge). Run spectral clustering and verify it finds the right split. What happens as you add more cross-cluster edges?

3. **Implement Dijkstra's algorithm** for shortest paths in weighted graphs. Compare results to BFS on the same graph with uniform weights.

4. **Build a 2-layer message passing network.** Apply message passing twice with different weight matrices. Show that after 2 rounds, each node has information from its 2-hop neighborhood.

5. **Analyze a real-world graph.** Use the Karate Club graph (34 nodes, 78 edges). Compute degree distribution, Laplacian eigenvalues, and spectral clustering. Compare the spectral clustering result to the known ground truth split.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Graph | "Nodes and edges" | A mathematical structure G=(V,E) encoding pairwise relationships |
| Adjacency matrix | "The connection table" | An `n x n` matrix whose entry `A[i][j]` records the presence or weight of edge from `i` to `j` under this lesson's convention |
| Degree | "How connected a node is" | Incident-edge count for an unweighted undirected graph; weighted degree is the sum of incident connection weights |
| Laplacian | "D minus A" | For the undirected nonnegative-weight case here, `L = D - A`, a PSD matrix that measures variation across edges |
| Fiedler value | "The algebraic connectivity" | For a connected undirected graph, the second-smallest eigenvalue \(\lambda_2\) of `L` |
| BFS | "Level-by-level search" | Traversal that finds fewest-edge paths in an unweighted graph |
| DFS | "Go deep first" | Traversal that follows one path to its end before backtracking |
| Message passing | "Nodes talk to neighbors" | A shared, order-independent neighbor aggregation used by many GNNs |
| Spectral clustering | "Cluster by eigenvectors" | Partition a graph using eigenvectors of its Laplacian |
| Connected component | "A separate piece" | In an undirected graph, a maximal set in which every pair of nodes is connected by a path; directed graphs distinguish weak and strong components |

## Further Reading

- **Kipf & Welling (2017)** -- "Semi-Supervised Classification with Graph Convolutional Networks." The paper that launched modern GNNs. Shows that spectral graph convolutions simplify to message passing.
- **Spielman (2012)** -- "Spectral Graph Theory" lecture notes. The definitive introduction to Laplacians, spectral gaps, and graph partitioning.
- **Hamilton (2020)** -- "Graph Representation Learning." Book covering GNNs from fundamentals to applications.
- **Bronstein et al. (2021)** -- "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." The unifying framework paper.
- **Veličković et al. (2018)** -- "Graph Attention Networks." Extends message passing with attention mechanisms.
