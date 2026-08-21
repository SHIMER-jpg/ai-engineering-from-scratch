# Tensor Operations

> Tensors are the common language between data and deep learning. Every image, every sentence, every gradient flows through them.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01 (Linear Algebra Intuition), 02 (Vectors, Matrices & Operations)
**Time:** ~90 minutes

## Learning Objectives

- Implement a tensor class with shape, strides, reshape, transpose, and element-wise operations from scratch
- Apply broadcasting rules to operate on tensors of different shapes without copying data
- Write einsum expressions for dot products, matrix multiplications, outer products, and batched operations
- Trace the exact tensor shapes through every step of multi-head attention

## The Problem

You build a transformer. The forward pass looks clean. You run it and get: `RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`. You stare at the shapes. You try a transpose. Now it says `Expected 4D input (got 3D input)`. You add an unsqueeze. Something else breaks.

Shape errors are the most common bug in deep learning code. They are not hard conceptually -- each operation has a shape contract -- but they multiply fast. A transformer has dozens of reshapes, transposes, and broadcasts chained together. One wrong axis and the error cascades. Worse, some shape mistakes do not throw errors at all. They silently produce garbage by broadcasting along the wrong dimension or summing over the wrong axis.

A matrix has two axes; real workloads often need more named roles at once. A batch of 32 RGB images at 224x224 is represented as a 4D tensor with axes `(batch, channels, height, width)`, for example `(32, 3, 224, 224)`. Multi-head self-attention commonly represents queries as `(batch, heads, sequence, head_dim)`. A tensor array generalizes the storage and operations of vectors and matrices to any number of axes. Mastering those axis contracts makes shape errors systematic to debug, although semantic mistakes can still produce valid-looking shapes.

## The Concept

### What a tensor is

In NumPy and deep-learning frameworks, a **tensor** is a multi-dimensional array whose elements have one data type. Strictly speaking, a mathematical tensor is a coordinate-independent multilinear object; this lesson uses the practical framework meaning: an n-dimensional array that represents its coordinates. A scalar, vector, and matrix are therefore rank-0, rank-1, and rank-2 tensor arrays.

The number of axes is the tensor's **rank** (also called `ndim` or order). This is unrelated to **matrix rank**, which counts independent rows or columns. An **axis** is a numbered position in the shape, and the **shape** gives the size of every axis. Axis meanings are conventions supplied by the program: shape `(32, 3, 224, 224)` alone does not tell the computer which axis is channels.

```mermaid
graph LR
    S["Scalar<br/>rank 0<br/>shape: ()"] --> V["Vector<br/>rank 1<br/>shape: (3,)"]
    V --> M["Matrix<br/>rank 2<br/>shape: (2,3)"]
    M --> T3["3D Tensor<br/>rank 3<br/>shape: (2,2,2)"]
    T3 --> T4["4D Tensor<br/>rank 4<br/>shape: (B,C,H,W)"]
```

Total elements = product of all sizes. A shape `(2, 3, 4)` holds `2 * 3 * 4 = 24` elements.

### Tensor shapes in deep learning

Different data types map to specific tensor shapes by convention.

```mermaid
graph TD
    subgraph Vision
        V1["(B, C, H, W)<br/>32, 3, 224, 224"]
    end
    subgraph NLP
        N1["(B, T, D)<br/>16, 128, 768"]
    end
    subgraph Attention
        A1["(B, H, T, D)<br/>16, 12, 128, 64"]
    end
    subgraph Weights
        W1["Linear: (out, in)<br/>Conv2D: (out_c, in_c, kH, kW)<br/>Embedding: (vocab, dim)"]
    end
```

PyTorch `Conv2d` conventionally accepts NCHW (channels-first), while TensorFlow/Keras commonly defaults to NHWC (channels-last); both ecosystems have operations and configuration for other formats. These names describe **logical axis order**, not necessarily the physical order of bytes. Mixing conventions may raise an error, but it can also silently treat the wrong axis as channels when sizes happen to fit. A different physical memory format may affect performance without changing the logical shape.

### How memory layout works

A dense array ultimately refers to a one-dimensional storage buffer plus metadata. **Strides** tell indexing how far the storage address moves when an index advances by one along an axis. This lesson's scratch class and PyTorch report strides in elements; NumPy's `.strides` reports bytes.

```mermaid
graph LR
    subgraph "Row-major (C order)"
        R["a b c d e f<br/>strides: (3, 1)"]
    end
    subgraph "Column-major (F order)"
        C["a d b e c f<br/>strides: (1, 2)"]
    end
```

In NumPy and PyTorch, a basic transpose/permute normally creates a **view**: it changes shape and strides without moving the underlying values. Relative to standard row-major order, that view is often non-contiguous, so its logical rows are no longer adjacent in storage. “Contiguous” is always relative to a memory format; a transposed 2D NumPy array can, for example, be Fortran-contiguous rather than C-contiguous.

The scratch `Tensor` is intentionally simpler: it owns a Python list in contiguous row-major order. Its `reshape` copies that list, and its `permute`/`transpose` copies and reorders values before computing fresh contiguous strides. That teaches the value mapping correctly, but it does **not** implement shared-storage views. The framework examples later in the lesson demonstrate real view and contiguity behavior.

### Broadcasting rules

Broadcasting lets an operation act *as if* an operand were repeated without first copying that operand to the expanded shape. Align shapes from the right. Two aligned dimensions are compatible when they are equal or one is 1; a missing leading dimension behaves like 1. The result uses the shared size, or the non-1 size when one side is 1. The result itself still needs storage unless an operation is fused or lazy, and frameworks may represent an expanded operand with a zero stride.

```text
Tensor A:     (8, 1, 6, 1)
Tensor B:        (7, 1, 5)
Padded B:     (1, 7, 1, 5)
Result:       (8, 7, 6, 5)
```

Read broadcasting from the last axis toward the first; axis names are not considered. For example, `(B, T, D) + (D,)` is valid because `D` aligns with the final axis. If the same values have shape `(B,)`, they will **not** automatically align with the batch axis; reshape them to `(B, 1, 1)`.

### Einsum: the universal tensor operation

Einstein summation labels each axis with a letter local to one expression; the letters have no built-in meaning. A label shared by operands means those axes must have compatible sizes and their values are paired. Labels omitted from the explicit output are summed over, while output labels remain as axes in the written order. Repeating a label within one operand selects a diagonal, as in `ii->i`; omitting it from the output then sums that diagonal, as in `ii->`.

```mermaid
graph LR
    subgraph "matmul: ik,kj -> ij"
        A["A(I,K)"] --> |"sum over k"| C["C(I,J)"]
        B["B(K,J)"] --> |"sum over k"| C
    end
```

Key patterns: `i,i->` (dot product), `i,j->ij` (outer product), `ii->` (trace), `ij->ji` (transpose), `bij,bjk->bik` (batch matmul), `bhtd,bhsd->bhts` (attention scores). In the last expression, `b` and `h` select a batch and head, `t` selects a query position, `s` selects a key position, and only `d` is contracted.

```figure
tensor-broadcast
```

## Build It

The code lives in `code/tensors.py`. Each step references the implementation there.

### Step 1: Tensor storage and strides

A tensor stores a flat list of numbers plus shape metadata. Strides tell the indexing logic how to map multi-dimensional indices to flat positions.

```python
class Tensor:
    def __init__(self, data, shape=None):
        if isinstance(data, (list, tuple)):
            self._data, self._shape = self._flatten_nested(data)
        elif isinstance(data, np.ndarray):
            self._data = data.flatten().tolist()
            self._shape = tuple(data.shape)
        else:
            self._data = [data]
            self._shape = ()

        if shape is not None:
            total = reduce(lambda a, b: a * b, shape, 1)
            if total != len(self._data):
                raise ValueError(
                    f"Cannot reshape {len(self._data)} elements into shape {shape}"
                )
            self._shape = tuple(shape)

        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        if len(shape) == 0:
            return ()
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)
```

For shape `(3, 4)`, strides are `(4, 1)` -- skip 4 elements to advance one row, skip 1 element to advance one column.

### Step 2: Reshape, squeeze, unsqueeze

Reshape changes how the same logical element order is grouped into axes. The total number of elements must stay the same. Use `-1` for at most one dimension to infer its size.

```python
t = Tensor(list(range(12)), shape=(2, 6))
r = t.reshape((3, 4))
r = t.reshape((-1, 3))
```

Whether reshape shares storage is implementation-dependent. The scratch method copies. NumPy and PyTorch return a view when the current strides permit it and may copy otherwise; PyTorch `.view(...)` is the stricter API that fails when a compatible shared-storage view is impossible. Mutating a view can therefore mutate its source, while mutating a copy cannot.

Squeeze removes axes of size 1. Unsqueeze inserts one. Inserting singleton axes makes broadcasting intent explicit. A bias `(D,)` already broadcasts across `(B, T, D)`; `(1, 1, D)` states that intent visibly. By contrast, a per-batch scale `(B,)` must become `(B, 1, 1)` to align with the batch axis.

```python
t = Tensor(list(range(6)), shape=(1, 3, 1, 2))
s = t.squeeze()
v = Tensor([1, 2, 3])
u = v.unsqueeze(0)
```

### Step 3: Transpose and permute

Transpose swaps two axes. Permute reorders all axes. This is how you convert between NCHW and NHWC.

```python
mat = Tensor(list(range(6)), shape=(2, 3))
tr = mat.transpose(0, 1)

t4d = Tensor(list(range(24)), shape=(1, 2, 3, 4))
perm = t4d.permute((0, 2, 3, 1))
```

In NumPy/PyTorch, transpose and permute usually return a strided view, which is often non-contiguous in the default row-major format. PyTorch `view` fails only when the requested view is incompatible with those strides; use `reshape` when a possible copy is acceptable, or `.contiguous().view(...)` when an explicit contiguous copy is intended. In the scratch class shown here, transpose and permute already copy into contiguous storage.

### Step 4: Element-wise operations and reductions

Element-wise ops (add, multiply, subtract) apply independently at each result index. Equal-shaped operands preserve shape; broadcast operands produce the broadcasted shape. Reductions (sum, mean, max) combine values along one or more axes and remove those axes by default. NumPy and PyTorch can retain reduced axes at size 1 with `keepdims=True` and `keepdim=True`, respectively, which is useful for later broadcasting.

```python
a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])
c = a + b
d = a * 2
s = a.sum(axis=0)
```

Global average pooling in a CNN: `(B, C, H, W).mean(axis=[2, 3])` produces `(B, C)`. Sequence mean pooling in NLP: `(B, T, D).mean(axis=1)` produces `(B, D)`.

### Step 5: Broadcasting with NumPy

The `demo_broadcasting_numpy()` function in `tensors.py` shows the core patterns.

```python
activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
result = activations + bias

images = np.random.randn(2, 3, 4, 4)
scale = np.array([0.5, 1.0, 1.5]).reshape(1, 3, 1, 1)
result = images * scale

a = np.array([1, 2, 3]).reshape(-1, 1)
b = np.array([10, 20, 30, 40]).reshape(1, -1)
outer = a * b
```

Pairwise distance via broadcasting: reshape `(M, 2)` to `(M, 1, 2)` and `(N, 2)` to `(1, N, 2)`, subtract, square, sum along last axis, take square root. Result: `(M, N)`.

### Step 6: Einsum operations

The `demo_einsum()` and `demo_einsum_gallery()` functions walk through every common pattern.

```python
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])
dot = np.einsum("i,i->", a, b)

A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=float)
matmul = np.einsum("ik,kj->ij", A, B)

batch_A = np.random.randn(4, 3, 5)
batch_B = np.random.randn(4, 5, 2)
batch_mm = np.einsum("bij,bjk->bik", batch_A, batch_B)
```

For the straightforward algorithm, the work of a contraction scales with the product of all kept and contracted index sizes. For `bij,bjk->bik` with B=32, I=128, J=64, K=128, there are `32 * 128 * 64 * 128 = 33,554,432` multiplied terms accumulated into outputs. Actual libraries may reorder contractions, fuse kernels, or use hardware-specific algorithms, so an einsum expression specifies the result rather than one mandatory execution plan.

### Step 7: Attention mechanism via einsum

The `demo_attention_einsum()` function implements multi-head attention end to end.

Let `B` be batch size, `H` the number of heads, `T` the number of query tokens, `S` the number of key/value tokens, `D` the per-head width, and `E = H * D` the model width. Self-attention has `S = T` and derives Q, K, and V from the same input; cross-attention may have `S != T` and derives K/V from a different input. The demo is self-attention and omits projection biases and masks for clarity.

```python
B, H, T, D = 2, 4, 8, 16
E = H * D

X = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02
W_k = np.random.randn(E, E) * 0.02
W_v = np.random.randn(E, E) * 0.02
W_o = np.random.randn(E, E) * 0.02

Q = np.einsum("bte,ek->btk", X, W_q)
K = np.einsum("bte,ek->btk", X, W_k)
V = np.einsum("bte,ek->btk", X, W_v)
Q = Q.reshape(B, T, H, D).transpose(0, 2, 1, 3)
K = K.reshape(B, T, H, D).transpose(0, 2, 1, 3)
V = V.reshape(B, T, H, D).transpose(0, 2, 1, 3)

scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D)
weights = softmax(scores, axis=-1)
attn_output = np.einsum("bhts,bhsd->bhtd", weights, V)

concat = attn_output.transpose(0, 2, 1, 3).reshape(B, T, E)
output = np.einsum("bte,ek->btk", concat, W_o)
```

Every step is a tensor operation: projection (matmul via einsum), head splitting (reshape + transpose), attention scores (batch matmul via einsum), weighted sum (batch matmul via einsum), head merging (transpose + reshape), output projection (matmul via einsum).

For each batch, head, and query position, the score row contains one dot product with every key position. Dividing by `sqrt(D)` keeps dot-product scale from growing with head width under common initialization assumptions, helping softmax avoid immediate saturation. Softmax over the final `s` axis turns that row into nonnegative weights summing to 1; causal or padding masks must be applied to scores before softmax in a real model. The weighted sum then mixes the value vectors over `s`. Q/K dot products measure learned compatibility, not automatically semantic similarity.

## Use It

### Scratch vs NumPy

| Operation | Scratch (Tensor class) | NumPy |
|---|---|---|
| Create | `Tensor([[1,2],[3,4]])` | `np.array([[1,2],[3,4]])` |
| Reshape | `t.reshape((3,4))` | `a.reshape(3,4)` |
| Transpose | `t.transpose(0,1)` | `a.T` or `a.transpose(0,1)` |
| Squeeze | `t.squeeze(0)` | `np.squeeze(a, 0)` |
| Sum | `t.sum(axis=0)` | `a.sum(axis=0)` |
| Einsum | N/A | `np.einsum("ij,jk->ik", a, b)` |

### Scratch vs PyTorch

```python
import torch

t = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
t.shape
t.stride()
t.is_contiguous()

t.reshape(3, 2)
t.unsqueeze(0)
t.transpose(0, 1)
t.transpose(0, 1).contiguous()

torch.einsum("ik,kj->ij", A, B)
```

PyTorch adds autograd, devices, dtypes, and optimized kernels. The core ideas transfer, but APIs differ in details such as stride units, axis argument names, view guarantees, supported broadcasting, and whether an operation returns a view or copy. Check a framework operation's contract rather than assuming identical behavior from the scratch class.

### Every neural network layer as a tensor operation

| Operation | Tensor Form | Einsum |
|---|---|---|
| Linear layer | `Y = X @ W.T + b` | `"bd,od->bo"` + bias |
| Attention QKV | `Q = X @ W_q` | `"btd,dh->bth"` |
| Attention scores | `Q @ K.T / sqrt(d)` | `"bhtd,bhsd->bhts"` |
| Attention output | `softmax(scores) @ V` | `"bhts,bhsd->bhtd"` |
| Batch norm | `(X - mean) / sqrt(var + eps) * gamma + beta` | reductions + element-wise + broadcast |
| Softmax | `exp(x - max(x)) / sum(exp(x - max(x)))` | element-wise + reductions |

For batch normalization, the reduction axes depend on the data layout and layer: with NCHW activations, training statistics are commonly computed per channel over batch and spatial axes. Softmax must name its axis; attention normalizes over key positions, not over heads or feature width.

## Ship It

This lesson produces two reusable prompts:

1. **`outputs/prompt-tensor-shapes.md`** -- A systematic prompt for debugging tensor shape mismatches. Includes decision tables for every common operation (matmul, broadcast, cat, Linear, Conv2d, BatchNorm, softmax) and a fix lookup table.

2. **`outputs/prompt-tensor-debugger.md`** -- A step-by-step debugging prompt you paste into any AI assistant when a shape error is blocking you. Feed it the error message and your tensor shapes, get back the exact fix.

## Exercises

1. **Easy -- Reshape round-trip.** Take a tensor of shape `(2, 3, 4)`. Reshape it to `(6, 4)`, then to `(24,)`, then back to `(2, 3, 4)`. Verify element order is preserved at each step by printing the flat data.

2. **Medium -- Implement broadcasting.** Extend the `Tensor` class with a `broadcast_to(shape)` method that expands dimensions of size 1 to match a target shape. Then modify `_elementwise_op` to automatically broadcast before operating. Test with shapes `(3, 1)` and `(1, 4)` producing `(3, 4)`.

3. **Hard -- Build einsum from scratch.** Implement a basic `einsum(subscripts, *tensors)` function that handles at least: dot product (`i,i->`), matrix multiply (`ij,jk->ik`), outer product (`i,j->ij`), and transpose (`ij->ji`). Parse the subscript string, identify contracted indices, and loop over all index combinations. Compare your results against `np.einsum`.

4. **Hard -- Attention shape tracker.** Write a function that takes `batch_size`, `seq_len`, `embed_dim`, and `num_heads` as inputs and prints the exact shape at every step of multi-head attention: input, Q/K/V projection, head split, attention scores, softmax weights, weighted sum, head merge, output projection. Verify against the `demo_attention_einsum()` output.

## Key Terms

| Term | What people say | What it actually means |
|---|---|---|
| Tensor | "A matrix but more dimensions" | A multi-dimensional array with uniform type and defined shape, strides, and operations |
| Rank | "The number of dimensions" | The number of axes. A matrix has rank 2, not rank equal to its matrix rank |
| Shape | "The size of the tensor" | A tuple listing the size along each axis. `(2, 3)` means 2 rows, 3 columns |
| Stride | "How memory is laid out" | The storage-address step for advancing one position along an axis; PyTorch uses elements and NumPy uses bytes |
| Broadcasting | "It just works when shapes differ" | A strict set of rules: align from right, dimensions must be equal or one must be 1 |
| Contiguous | "The tensor is normal" | Strides match a recognized dense memory format; this is format-relative, not a property of the values |
| Einsum | "A fancy way to write matmul" | A general notation that expresses any tensor contraction, outer product, trace, or transpose in one line |
| View | "Same as reshape" | An array sharing storage with its source but possibly using different shape/stride metadata; only some reshape requests are compatible with a view |
| Contraction | "Summing over an index" | Multiplying entries and summing over one or more labeled axes, so those contracted labels do not appear in the output |
| NCHW / NHWC | "PyTorch vs TensorFlow format" | Logical image-axis orders. NCHW puts channels before spatial axes; NHWC puts channels after them. Physical storage format is a separate concern |

## Further Reading

- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) -- The canonical rules with visual examples
- [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html) -- When views work and when they copy
- [einops](https://github.com/arogozhnikov/einops) -- A library that makes tensor reshaping readable and safe
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) -- Visualizes the tensor shapes flowing through attention
- [Einstein Summation in NumPy](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) -- Full einsum documentation with examples
