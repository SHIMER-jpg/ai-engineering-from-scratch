# Vectors, Matrices & Operations

> Every neural network is just matrix multiplication with extra steps.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Phase 1, Lesson 01 (Linear Algebra Intuition)
**Time:** ~60 minutes

## Learning Objectives

- Build a Matrix class with element-wise operations, matrix multiplication, transpose, determinant, and inverse
- Distinguish element-wise multiplication from matrix multiplication and explain when each applies
- Implement a single dense neural network layer (`relu(W @ x + b)`) using only the from-scratch Matrix class
- Explain broadcasting rules and how bias addition works in neural network frameworks

## The Problem

You want to build a neural network. You read the code and see this:

```python
output = activation(weights @ input + bias)
```

That `@` is matrix multiplication. The `weights` are a matrix. The `input` is a vector. If you do not know what those operations do, this line is magic. If you do know, it is the entire forward pass of a layer in three operations.

An individual grayscale image can be represented as a matrix of pixel values (color images add a channel dimension). Every word embedding is a vector. Dense layers, attention, and many other neural-network computations rely heavily on matrix operations, even though not every layer is itself a single matrix transformation. You cannot build AI systems without being fluent in matrix operations the same way you cannot write code without understanding variables.

This lesson builds that fluency from scratch.

## The Concept

### Vectors: ordered lists of numbers

A vector is an ordered list of numbers. When its entries are coordinates in a Euclidean space, you can picture it as an arrow with a direction and magnitude. In AI, vectors represent data points, features, embeddings, or parameters; a 768-entry embedding is the same idea as a 2D arrow, just in a space we cannot draw.

```text
v = [3, 4]        -- a 2D vector
w = [1, 0, -2]    -- a 3D vector
```

A 2D vector `[3, 4]` points to coordinates (3, 4) on a plane. Its length (magnitude) is 5 (the 3-4-5 triangle).

### Matrices: grids of numbers

A matrix is a 2D grid with rows and columns. An `m x n` matrix has `m` rows and `n` columns. The grid is also a machine: multiplying it by an `n`-entry input vector produces an `m`-entry output vector.

```text
A = | 1  2  3 |     -- 2x3 matrix (2 rows, 3 columns)
    | 4  5  6 |
```

Each column tells you where one input basis direction goes. For example, the first column of `A` is the output of `A @ [1, 0, 0]`. A general input combines those columns using its entries as coefficients:

$$
A\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix}
=x_1\begin{bmatrix}1\\4\end{bmatrix}
+x_2\begin{bmatrix}2\\5\end{bmatrix}
+x_3\begin{bmatrix}3\\6\end{bmatrix}.
$$

That is why a matrix is called a **linear transformation**, not merely a table. In neural networks, weight matrices transform input vectors into output vectors. A layer with 784 inputs and 128 outputs uses a `128 x 784` weight matrix.

### Why shapes matter

Matrix multiplication has a strict rule: `(m x n) @ (n x p) = (m x p)`. The inner dimensions must match.

```text
(128 x 784) @ (784 x 1) = (128 x 1)
  weights       input       output

Inner dimensions: 784 = 784  -- valid
```

If you get a shape mismatch error in PyTorch, this is why.

The rule is easier to remember by meaning: each of the 128 output neurons takes a dot product with all 784 input values. The shared inner dimension counts the values paired in each dot product; the outer dimensions count how many outputs remain.

### The operations map

| Operation | What it does | Neural network use |
|-----------|-------------|-------------------|
| Addition | Element-wise combine | Adding bias to output |
| Scalar multiply | Scale every element | Learning rate * gradients |
| Matrix multiply | Transform vectors | Layer forward pass |
| Transpose | Swap rows and columns | Reorienting weights for gradient and attention calculations |
| Determinant | Area/volume scale factor (square matrices only) | Diagnosing invertibility; rarely computed in ordinary neural-network training |
| Inverse | Undo an invertible square transformation | Solving linear systems; usually avoided explicitly in production code |
| Identity | Do-nothing transformation | Expressing skip connections and identity-preserving transformations |

### Element-wise vs matrix multiplication

This distinction trips up beginners constantly.

Element-wise: multiply matching positions. The operands must have the same shape or compatible broadcasting shapes. No information moves between positions.

```text
| 1  2 |   | 5  6 |   | 5  12 |
| 3  4 | * | 7  8 | = | 21 32 |
```

Matrix multiplication: dot products of rows and columns. Inner dimensions must match. Geometrically, the right matrix transforms first and the left matrix transforms its result, so multiplication composes transformations and order matters.

```text
| 1  2 |   | 5  6 |   | 1*5+2*7  1*6+2*8 |   | 19  22 |
| 3  4 | @ | 7  8 | = | 3*5+4*7  3*6+4*8 | = | 43  50 |
```

Different operations, different results, different rules.

### Broadcasting

When a batch of outputs is stored as a matrix, one bias vector must be added to every example. Broadcasting lets an array operation behave *as if* the smaller array were repeated; frameworks generally do not materialize all those copies.

```text
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

Broadcasting stretches the vector across rows:

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

NumPy compares dimensions from right to left: dimensions are compatible when they are equal or one of them is `1`; missing leading dimensions are treated as `1`. Other frameworks use closely related rules, though axis conventions can differ. Understanding the rule prevents accidental additions along the wrong axis.

### Determinants and inverses: what problem do they answer?

A square matrix can stretch, rotate, reflect, or collapse space. Its determinant measures the signed area or volume scaling. If the determinant is zero, at least one direction was collapsed, so two different inputs can land on the same output and no inverse can recover which input you started with.

The inverse `A^-1`, when it exists, satisfies `A^-1 @ A = I` and reverses the transformation. These ideas explain invertibility, but neural-network code rarely computes determinants or explicit inverses during a normal forward pass. Numerical software usually solves `Ax = b` directly because that is faster and more stable than first forming `A^-1`.

### Why transpose appears

The transpose changes an `m x n` matrix into an `n x m` matrix by exchanging rows and columns. It does not undo a transformation. Instead, it reorients the same coefficients so dimensions line up for another multiplication—for example, attention forms all query-key dot products with `Q @ K.T`, and gradient formulas often reuse a weight matrix in transposed orientation.

```figure
vector-projection
```

## Build It

### Step 1: Vector class

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        if self.size != other.size:
            raise ValueError("Vector sizes must match")
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        if self.size != other.size:
            raise ValueError("Vector sizes must match")
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        if self.size != other.size:
            raise ValueError("Vector sizes must match")
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### Step 2: Matrix class with core operations

The determinant code below uses `ad - bc` for a `2 x 2` matrix. For a larger square matrix, **cofactor expansion** chooses each entry in the first row, deletes that entry's row and column to form a smaller **minor**, and combines the smaller determinants with alternating signs. This recursive version makes the definition visible but is far too slow for large matrices; production libraries use matrix factorizations instead.

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        if not self.data or not self.data[0]:
            raise ValueError("Matrix cannot be empty")
        if any(len(row) != len(self.data[0]) for row in self.data):
            raise ValueError("Matrix rows must have equal length")
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        if self.shape != other.shape:
            raise ValueError("Matrix shapes must match for addition")
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        if self.shape != other.shape:
            raise ValueError("Matrix shapes must match for subtraction")
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        if self.shape != other.shape:
            raise ValueError("Matrix shapes must match for element-wise multiplication")
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        if self.cols != other.rows:
            raise ValueError("Inner dimensions must match for matrix multiplication")
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.rows != self.cols:
            raise ValueError("Determinant requires a square matrix")
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        if self.shape != (2, 2):
            raise ValueError("inverse_2x2 requires a 2x2 matrix")
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

For a `2 x 2` matrix, the inverse swaps the diagonal entries, negates the off-diagonal entries, and divides by the determinant:

$$
\begin{bmatrix}a&b\\c&d\end{bmatrix}^{-1}
=\frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}.
$$

The division is impossible when `ad - bc = 0`, matching the geometric fact that a collapsed direction cannot be recovered.

### Step 3: See it work

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)
```

### Step 4: Connect to neural networks

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = Matrix([[0.1], [0.1]])

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias
output = relu_matrix(pre_activation)

print(f"Input shape: {inputs.shape}")
print(f"Weight shape: {weights.shape}")
print(f"Output shape: {output.shape}")
print(f"Output: {output.data}")
```

This is one dense layer applied to one input: `output = relu(W @ x + b)`. The affine part `W @ x + b` is what defines a dense layer; an activation such as ReLU is commonly applied afterward. Not every neural-network layer is dense—attention, convolution, normalization, and routing use other structures—but matrix multiplication remains a core building block.

## Use It

NumPy does everything above in fewer lines and orders of magnitude faster.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B (element-wise) =\n", A * B)
print("A @ B (matrix multiply) =\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")
```

For user-defined Python objects, the `@` operator dispatches to methods such as `__matmul__`; NumPy arrays provide an optimized implementation that can call compiled linear-algebra kernels such as BLAS. It is the same math and is often dramatically faster for large arrays, but the exact speedup depends on shape, dtype, hardware, and library build.

Broadcasting in NumPy:

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
```

NumPy broadcasts the 1D bias across both rows. Neural-network frameworks use the same general idea to add one learned bias per output feature across a batch, while the exact bias shape depends on how the batch and feature axes are arranged.

## Ship It

This lesson produces a prompt for teaching matrix operations through geometric intuition. See `outputs/prompt-matrix-operations.md`.

The Matrix class built here is the foundation for the mini neural network framework we build in Phase 3, Lesson 10.

## Exercises

1. **Verify the inverse.** Multiply `A @ A.inverse_2x2()` and confirm you get the identity matrix, allowing for tiny floating-point rounding errors. Try it with three different 2x2 matrices. What happens when the determinant is zero?

2. **Implement 3x3 inverse.** Extend the Matrix class to compute inverses for 3x3 matrices using the adjugate method. Test it against NumPy's `np.linalg.inv`.

3. **Build a two-layer network.** Using only your Matrix class (no NumPy), create a two-layer neural network: input (3) -> hidden (4) -> output (2). Initialize random weights, run a forward pass, and verify all shapes are correct.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Vector | "An arrow" | An ordered list of numbers. In AI: a point in high-dimensional space. |
| Matrix | "A table of numbers" | A grid that can represent a linear transformation from one coordinate space to another. Matrices also represent datasets and other relations, so context matters. |
| Matrix multiply | "Just multiply the numbers" | Dot products between every row of the first matrix and every column of the second. Order matters. |
| Transpose | "Flip it" | Swap rows and columns. Turns an `m x n` matrix into `n x m` and reorients coefficients for compatible products. |
| Determinant | "Some number from the matrix" | For a square matrix, measures signed area/volume scaling. Zero means the transformation collapses at least one direction. |
| Inverse | "Undo the matrix" | A square matrix that reverses an invertible transformation. It exists exactly when the determinant is nonzero. |
| Identity matrix | "The boring matrix" | The matrix equivalent of multiplying by 1. It expresses the unchanged path in a residual connection, although implementations usually add `x` directly. |
| Broadcasting | "Magic shape fixing" | Applying an operation as if compatible size-1 or missing dimensions were repeated, usually without copying the data. |
| Element-wise | "Regular multiplication" | Multiply matching positions. Both arrays must have the same shape (or be broadcastable). |

## Further Reading

- [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) - visual intuition for every operation covered here
- [NumPy documentation on broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) - the exact rules NumPy follows
- [Stanford CS229 Linear Algebra Review](http://cs229.stanford.edu/section/cs229-linalg.pdf) - concise reference for ML-specific linear algebra
