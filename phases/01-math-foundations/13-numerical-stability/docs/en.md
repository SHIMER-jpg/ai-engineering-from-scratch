# Numerical Stability

> Floating point is a leaky abstraction. It will bite you during training, and you will not see it coming.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 1, Lessons 01-04
**Time:** ~120 minutes

## Learning Objectives

- Implement numerically stable softmax and log-sum-exp using the max-subtraction trick
- Identify overflow, underflow, and catastrophic cancellation in floating-point computations
- Verify analytical gradients against numerical gradients using centered finite differences
- Explain why bfloat16 is preferred over float16 for training and how loss scaling prevents gradient underflow

## The Problem

Your model trains for three hours, then the loss becomes NaN. You add a print statement. The logits are fine at step 9,000. At step 9,001 they are `inf`. By step 9,002 every gradient is `nan` and training is dead.

Or: your model trains to completion but accuracy is 2% worse than the paper claims. You check everything. Architecture matches. Hyperparameters match. Data matches. The problem is that the paper used float32 and you used float16 without the right scaling. Thirty-two bits of accumulated rounding error quietly ate your accuracy.

Or: you implement cross-entropy loss from scratch. It works on small logits. When logits exceed 100, it returns `inf`. The softmax overflowed because `exp(100)` is larger than float32 can represent. Every ML framework handles this with a two-line trick. You did not know the trick existed.

Numerical stability is not a theoretical concern. It can be the difference between a training run that succeeds and one that silently fails. Not every training bug is numerical, but numerical failures are especially difficult to diagnose because the first bad value may appear thousands of operations before the visible `nan`.

## The Concept

### IEEE 754: How Computers Store Real Numbers

Real-number arithmetic is exact on paper. Floating-point arithmetic is a finite approximation: after most operations, the exact result is rounded to the nearest representable value. A useful model is

```text
computed result = round(exact result)
```

Repeated operations therefore accumulate rounding error, and algebraically equivalent formulas can behave differently on a computer.

Most CPUs and accelerators store non-integer model values using IEEE 754 formats. A binary float has three fields: a sign bit, an exponent, and a fraction field. The significand is the leading binary digit together with that fraction.

```text
Float32 layout (32 bits total):
[1 sign] [8 exponent] [23 fraction]

Normal finite value = (-1)^sign * 2^(exponent - 127) * 1.fraction
```

That formula is for *normal* finite float32 values. Zero, subnormal values, infinities, and NaNs use special encodings. The significand determines precision (how many nearby values can be distinguished); the exponent determines range (how large or small the magnitude can be).

```text
Format     Bits   Exponent  Fraction  Decimal digits  Range (approx)
float64    64     11        52        ~15-16          +/- 1.8e308
float32    32     8         23        ~7-8            +/- 3.4e38
float16    16     5         10        ~3-4            +/- 65,504
bfloat16   16     8         7         ~2-3            +/- 3.4e38
```

float32 gives about 7 decimal digits of precision, but the spacing is relative to magnitude: representable values are farther apart for larger numbers. Near 1, adjacent float32 values differ by roughly `1.19e-7`; near one million, they differ by `0.0625`. “Seven digits” is a useful estimate, not a fixed decimal cutoff.

float16 gives you about 3 digits. The largest number it can represent is 65,504. That is disturbingly small for ML where logits, gradients, and activations routinely exceed this.

bfloat16 keeps float32's 8-bit exponent, so it has roughly the same dynamic range, but only 7 fraction bits. It has less precision than float16 but is much harder to overflow or underflow. On hardware with native support, that tradeoff often makes bfloat16 easier to use for training; float32 accumulation is still commonly used for reductions and weight updates.

### Why 0.1 + 0.2 != 0.3

The number 0.1 cannot be represented exactly in binary floating point. In base 2, it is a repeating fraction:

```text
0.1 in binary = 0.0001100110011001100110011... (repeating forever)
```

The value must be rounded to fit the chosen format. In float32, the stored value nearest to 0.1 is approximately 0.100000001490116. Python's built-in `float`, however, is normally float64, so the following output demonstrates the same representation issue at 64-bit precision rather than float32 specifically.

```console
In Python:
>>> 0.1 + 0.2
0.30000000000000004

>>> 0.1 + 0.2 == 0.3
False
```

This matters for ML because:

1. A value mathematically equal to a threshold may land just above or below it after rounding
2. Accumulating many small values (gradient updates over thousands of steps) drifts from the true sum
3. Checksums and reproducibility tests fail if you compare floats with `==`

For values produced by inexact calculations, compare with a scale-aware tolerance such as `math.isclose(a, b, rel_tol=..., abs_tol=...)`. Exact equality is still appropriate for deliberately exact values such as integer-valued counters stored as floats, zeros assigned by the program, and sentinels you control.

### Machine Epsilon Is Local Spacing Near 1

Machine epsilon is the distance from `1.0` to the next larger representable value in a format. For float32 it is `2^-23`, approximately `1.19e-7`. It does **not** mean every computation has that absolute error: spacing grows with magnitude, and accumulated error also depends on the operation order and conditioning of the problem.

### Catastrophic Cancellation

When you subtract two nearly equal floating point numbers, the significant digits cancel and you are left with rounding noise promoted to leading digits.

```text
a = 1.0000001    (stored as 1.00000011920929 in float32)
b = 1.0000000    (stored as 1.00000000000000 in float32)

True difference:  0.0000001
Computed:         0.00000011920929

Relative error: 19.2%
```

That is a 19% relative error from a single subtraction. In ML, this happens whenever you:

- Compute variance of data with a large mean: `E[x^2] - E[x]^2` when E[x] is large
- Subtract nearly equal log-probabilities
- Compute finite-difference gradients with too-small epsilon

The subtraction does not create error from nowhere: the inputs were already rounded. It removes their shared leading digits, exposing the earlier rounding error as a large fraction of the small result. The fix is to rearrange formulas to avoid subtracting large, nearly equal numbers. For variance, use the Welford algorithm or center the data first. For probability calculations, use stable log-space identities rather than subtracting nearly equal probabilities.

### Overflow and Underflow

Overflow happens when a finite result's magnitude is too large for the format. Near zero, IEEE 754 first uses **subnormal** values: these trade precision for a gradual transition toward zero. A result underflows when it is tiny enough to become subnormal or round all the way to zero. Some accelerator modes flush subnormals directly to zero for speed.

```text
Float32 boundaries:
  Maximum:  3.4028235e+38
  Minimum positive (normal): 1.175e-38
  Minimum positive (subnormal): 1.401e-45
  Overflow:  anything > 3.4e38 becomes inf
  Below the smallest subnormal: rounds to 0.0
```

The `exp()` function is the primary source of overflow in ML:

```text
exp(88.7)  = 3.40e+38   (barely fits in float32)
exp(89.0)  = inf         (overflow)
exp(-87.3) = 1.18e-38   (near the normal/subnormal boundary)
exp(-104)  = 0.0         (underflow to zero)
```

The `log()` function hits the other direction:

```text
log(0.0)   = -inf
log(-1.0)  = nan
log(1e-45) = -103.3      (fine)
log(1e-46) = -inf        (input underflowed to 0, then log(0) = -inf)
```

These examples describe IEEE/array semantics such as NumPy's, which normally emit a warning and return `inf` or `nan`. Python's scalar `math.log(0.0)` and `math.log(-1.0)` instead raise `ValueError`, and scalar division by zero raises `ZeroDivisionError`. Always know which numeric API and dtype your code is actually using.

In ML, `exp()` appears in softmax, sigmoid, and probability computations. `log()` appears in cross-entropy, log-likelihoods, and KL divergence. The combination `log(exp(x))` is a minefield without the right tricks.

### The Log-Sum-Exp Trick

Computing `log(sum(exp(x_i)))` directly is numerically dangerous. If any `x_i` is large, `exp(x_i)` overflows. If all `x_i` are very negative, every `exp(x_i)` underflows to zero and `log(0)` is `-inf`.

The trick: subtract the maximum value before exponentiating. This is valid because adding the same constant to every logit changes the numerator and denominator by the same multiplicative factor.

```text
log(sum(exp(x_i))) = max(x) + log(sum(exp(x_i - max(x))))
```

Why this works for a non-empty collection of finite values: after subtracting `max(x)`, the largest exponent is `exp(0) = 1`. No positive exponent can overflow. Very small terms may still underflow to zero, but they are negligible relative to the maximum; at least one term is 1, so the sum itself cannot underflow to zero.

Proof:

```text
log(sum(exp(x_i)))
= log(sum(exp(x_i - c + c)))                    (add and subtract c)
= log(sum(exp(x_i - c) * exp(c)))               (exp(a+b) = exp(a)*exp(b))
= log(exp(c) * sum(exp(x_i - c)))               (factor out exp(c))
= c + log(sum(exp(x_i - c)))                    (log(a*b) = log(a) + log(b))
```

Set `c = max(x)` and overflow is eliminated.

Production implementations also define edge cases explicitly. An empty reduction represents `log(0) = -inf`; if the maximum is `+inf` or every value is `-inf`, blindly computing `x_i - max(x)` creates `inf - inf` and therefore `nan`. Library functions such as `numpy.logaddexp.reduce`, `torch.logsumexp`, and fused cross-entropy kernels handle these cases and usually accumulate sensitive reductions in a wider dtype.

This trick appears everywhere in ML:
- Softmax normalization
- Cross-entropy loss computation
- Log-probability summation in sequence models
- Mixture of Gaussians
- Variational inference

### Why Softmax Needs the Max-Subtraction Trick

Softmax converts logits to probabilities:

```text
softmax(x_i) = exp(x_i) / sum(exp(x_j))
```

Without the trick, logits of [100, 101, 102] cause overflow:

```text
exp(100) = 2.69e43
exp(101) = 7.31e43
exp(102) = 1.99e44
sum      = 2.99e44

These exceed float32's maximum (~3.4e38):
exp(88.7) is already at the float32 limit.
exp(100) = inf in float32.
```

With the trick, subtract max(x) = 102:

```text
exp(100 - 102) = exp(-2) = 0.135
exp(101 - 102) = exp(-1) = 0.368
exp(102 - 102) = exp(0)  = 1.000
sum = 1.503

softmax = [0.090, 0.245, 0.665]
```

In exact arithmetic the probabilities are identical; in floating point they agree up to rounding. The shifted computation is stable for finite logits. Softmax also turns differences into probabilities: adding a constant to every logit changes nothing, while larger gaps make the distribution sharper.

### NaN and Inf: Detection and Prevention

`nan` (Not a Number) and `inf` (infinity) propagate virally through computation. One `nan` in a gradient update makes the weight `nan`, which makes every subsequent output `nan`. Training is dead within one step.

How `inf` appears:
- `exp()` of a large positive number
- Division by zero in IEEE array/tensor arithmetic: `1.0 / 0.0`
- `float32` overflow in accumulations

How `nan` appears:
- `0.0 / 0.0`
- `inf - inf`
- `inf * 0`
- `sqrt()` of a negative number
- `log()` of a negative number
- Any arithmetic involving an existing `nan`

Detection:

```python
import math

math.isnan(float("nan"))     # True
math.isinf(float("-inf"))    # True for +inf or -inf
math.isfinite(1.0)            # True for neither nan nor inf
```

Prevention strategies:

1. Use algebraically stable implementations such as log-sum-exp, `log_softmax`, `log1p`, and `expm1`
2. Validate mathematical domains before division, square roots, and logarithms
3. Use an epsilon only when it represents an intentional floor or regularizer; `y + 1e-8` can bias results and does not protect against `y = -1e-8`
4. Clip or rescale values only when the model definition permits it; arbitrary clamping changes the function being computed
5. Use gradient clipping to limit update size when exploding gradients are expected
6. During debugging, assert finiteness at stage boundaries to locate the *first* invalid tensor

### Numerical Gradient Checking

Analytical gradients (from backpropagation) can have bugs. Numerical gradient checking verifies them by computing gradients with finite differences.

For one coordinate, the centered difference formula is:

```text
df/dx ~= (f(x + h) - f(x - h)) / (2h)
```

For a smooth function in exact arithmetic, its truncation error is `O(h^2)`, while forward difference has `O(h)` truncation error. In floating point, making `h` smaller eventually makes cancellation and rounding error worse.

Choose `h` relative to the parameter scale and dtype. Values around `1e-5` are often reasonable for float64 checks, but there is no universal choice; float32 usually needs a larger step and looser tolerance. Run gradient checks in float64 when possible, disable randomness, and avoid points where the function is not differentiable.

The check: compute the relative difference between analytical and numerical gradients.

```text
relative_error = |grad_analytical - grad_numerical| / max(|grad_analytical|, |grad_numerical|, 1e-8)
```

Interpret the result in context. A small relative error across several step sizes is evidence that the analytical gradient is correct; it is not proof. Relative error is also noisy when both gradients are near zero, so inspect absolute error too. Fixed thresholds such as `1e-5` are heuristics tied to dtype, scale, smoothness, and operation count.

Always check gradients when implementing a new layer or loss function. PyTorch provides `torch.autograd.gradcheck()` for this.

### Mixed Precision Training

Modern accelerators can execute eligible low-precision matrix operations faster and with less memory traffic than float32. The actual speedup depends on hardware, tensor shapes, framework kernels, and whether the workload is compute- or memory-bound. **Mixed precision** does not mean “make everything float16”; it assigns dtypes by numerical need.

```text
1. Autocast eligible forward operations to float16 or bfloat16
2. Keep sensitive reductions and selected operations in float32
3. Backpropagate through the dtypes chosen for those operations
4. Keep optimizer state, and commonly parameters/updates, in float32
```

Autocast is a framework policy: matrix multiplications may use a low-precision input dtype while reductions accumulate in float32, and numerically sensitive operators remain float32. The exact policy is operation- and hardware-dependent.

The problem with float16 gradients is range. The smallest positive *normal* float16 value is about `6.10e-5`, while subnormals extend to about `5.96e-8`. Small gradients therefore lose precision and sufficiently small ones round to zero; hardware that flushes subnormals to zero loses them even earlier.

The fix is loss scaling:

```text
1. Multiply loss by a large scale factor (e.g., 1024)
2. Backward pass computes gradients of (loss * 1024)
3. All gradients are 1024x larger (pushed above float16 underflow)
4. Unscale gradients before clipping, checking, or updating weights
5. Net effect: same update, but no underflow
```

The last claim is idealized: rounding has already occurred, so scaling cannot recover information lost before the scale was applied. It does preserve many gradients that would otherwise underflow during backpropagation.

Dynamic loss scaling adjusts the factor automatically. A scaler starts with a chosen value, skips the optimizer step and lowers the scale if unscaled gradients contain `inf` or `nan`, and may raise it after a run of finite steps. The starting value and growth schedule are framework policies, not universal constants. Loss scaling helps float16 underflow; it does not fix unstable model math or float16 overflow in the forward pass.

### bfloat16 vs float16: Range Versus Precision

```text
float16:   [1 sign] [5 exponent] [10 fraction]
bfloat16:  [1 sign] [8 exponent] [ 7 fraction]
```

float16 has more fraction bits (10 versus 7) but limited range (maximum 65,504). bfloat16 has less precision but approximately float32's dynamic range (maximum about 3.39e38).

For training neural networks:

- If activations or gradients exceed 65,504, float16 overflows while bfloat16 may remain finite.
- Float16 training often needs dynamic loss scaling. bfloat16 usually does not because its exponent range is wider, though finite checks and stable formulas remain necessary.
- bfloat16 conversion preserves float32's exponent width but rounds away 16 low fraction bits. The conversion is lossy even though the exponent range is retained.

There is no universal “float16 for inference, bfloat16 for training” rule. The best format depends on hardware support, calibrated value ranges, accuracy targets, and kernel availability. Integer quantization and float8 are also common inference choices. bfloat16 is attractive for training because its range reduces scaling burden; float16 can offer finer relative precision when values remain in range.

### Gradient Clipping

Exploding gradients occur when backpropagated derivatives become very large, often through repeated multiplication by Jacobians whose amplifying directions have magnitude greater than one. A large gradient combined with the learning rate can cause a destructive parameter update.

Two types of clipping:

**Clip by value:** clamp each gradient element independently.

```text
grad = clamp(grad, -max_val, max_val)
```

Simple but can change the direction of the gradient vector.

**Clip by norm:** scale the entire gradient vector so its norm does not exceed a threshold.

```text
if ||grad|| > max_norm:
    grad = grad * (max_norm / ||grad||)
```

Preserves the direction of the concatenated gradient vector when a single global scale factor is used. This is what `torch.nn.utils.clip_grad_norm_()` normally does across the supplied parameters.

The threshold is a hyperparameter tied to architecture, optimizer, loss reduction, batch size, and training recipe. Values such as `1.0` are common starting points, not universal defaults. Under mixed precision, unscale gradients before measuring or clipping their norm.

Gradient clipping limits update magnitude but does not repair NaNs, an excessive learning rate, a bad loss formula, or already-overflowed gradients. Treat it as one control in a stable training design, not as a substitute for finding the source of divergence.

### Normalization Layers as Numerical Stabilizers

Batch normalization, layer normalization, and RMS normalization control activation scale and can improve optimization. Batch normalization may also have a regularizing effect through batch statistics; layer normalization and RMS normalization should not generally be described as regularizers. Normalization can reduce the chance of extreme values, but it does not guarantee that overflow or exploding gradients cannot occur.

Without normalization, activations can grow or shrink exponentially through layers:

```text
Layer 1: values in [0, 1]
Layer 5: values in [0, 100]
Layer 10: values in [0, 10,000]
Layer 50: values in [0, inf]
```

Normalization recenters and rescales activations at every layer:

```text
LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + epsilon) * gamma + beta
```

The epsilon is placed inside the square root in the common definition and prevents division by zero when variance is zero. Its value is dtype- and implementation-dependent. The learned parameters `gamma` and `beta` let each normalized feature recover a useful scale and offset.

The mean and variance must themselves be computed stably, usually with wider accumulation. Normalization keeps each normalized group near a controlled scale, which helps, but later weights and nonlinearities can still create extreme values.

### Common ML Numerical Bugs

**Bug: Loss is NaN after a few epochs.**
Possible causes: unstable loss math, excessive learning rate, invalid inputs, division by zero, or an earlier non-finite activation or gradient.
Fix: locate the first non-finite tensor, then correct that operation. Stable fused losses, a lower learning rate, or clipping may help depending on the cause.

**Bug: Loss is stuck at log(num_classes).**
Cause: model outputs are near-uniform probabilities. Often means gradients are vanishing or the model is not learning at all.
Fix: check that data labels are correct, verify the loss function, check for dead ReLUs.

**Bug: Validation accuracy is lower than expected by 1-3%.**
Possible causes include data/evaluation differences, nondeterminism, optimization choices, or unsuitable mixed-precision policy; the symptom alone does not diagnose underflow.
Fix: reproduce a float32 baseline, inspect gradient finiteness and zero rates, then test dynamic loss scaling or bfloat16 if precision is implicated.

**Bug: Gradient norms are 0.0 for some layers.**
Cause: dead ReLU neurons (all inputs negative), or float16 underflow.
Fix: use LeakyReLU or GELU, use gradient scaling, check weight initialization.

**Bug: Model works on one GPU but gives different results on another.**
Cause: non-deterministic floating point accumulation order. GPU parallel reductions sum in different orders on different hardware, and floating point addition is not associative.
Fix: accept small differences (1e-6), or set `torch.use_deterministic_algorithms(True)` and accept the speed penalty.

**Bug: `exp()` returns `inf` in loss computation.**
Cause: raw logits passed to `exp()` without the max-subtraction trick.
Fix: use a fused loss such as `torch.nn.functional.cross_entropy()` when possible, or `log_softmax()` if log-probabilities are required. Do not compute `log(softmax(x))` as two separate operations.

**Bug: Training diverges after switching from float32 to float16.**
Possible cause: float16 overflow or underflow, including loss of subnormal gradients.
Fix: use mixed precision with loss scaling (AMP), or use bfloat16 instead.

```figure
logsumexp-stability
```

## Build It

### Step 1: Demonstrate floating point precision limits

```python
print("=== Floating Point Precision ===")
print(f"0.1 + 0.2 = {0.1 + 0.2}")
print(f"0.1 + 0.2 == 0.3? {0.1 + 0.2 == 0.3}")
print(f"Difference: {(0.1 + 0.2) - 0.3:.2e}")
```

### Step 2: Implement naive vs stable softmax

```python
import math

def softmax_naive(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(logits):
    if not logits:
        raise ValueError("softmax requires at least one logit")
    if not all(math.isfinite(z) for z in logits):
        raise ValueError("this implementation requires finite logits")
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

safe_logits = [2.0, 1.0, 0.1]
print(f"Naive:  {softmax_naive(safe_logits)}")
print(f"Stable: {softmax_stable(safe_logits)}")

dangerous_logits = [1000.0, 1001.0, 1002.0]
print(f"Stable: {softmax_stable(dangerous_logits)}")
# With Python's math module, softmax_naive(dangerous_logits) raises OverflowError.
# Array libraries may instead warn and produce inf/nan, depending on settings.
```

### Step 3: Implement stable log-sum-exp

```python
def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    if not values:
        return float("-inf")  # log of an empty sum: log(0)
    if any(math.isnan(v) for v in values):
        return float("nan")
    c = max(values)
    if c == float("inf"):
        return c
    if c == float("-inf"):
        return c
    return c + math.log(sum(math.exp(v - c) for v in values))

safe = [1.0, 2.0, 3.0]
print(f"Naive:  {logsumexp_naive(safe):.6f}")
print(f"Stable: {logsumexp_stable(safe):.6f}")

large = [1000.0, 1001.0, 1002.0]
print(f"Stable: {logsumexp_stable(large):.6f}")
# With Python's math module, logsumexp_naive(large) raises OverflowError.
```

### Step 4: Implement stable cross-entropy

```python
def cross_entropy_naive(true_class, logits):
    probs = softmax_naive(logits)
    return -math.log(probs[true_class])

def cross_entropy_stable(true_class, logits):
    if not 0 <= true_class < len(logits):
        raise IndexError("true_class is outside the logits")
    if not all(math.isfinite(z) for z in logits):
        raise ValueError("this implementation requires finite logits")
    return logsumexp_stable(logits) - logits[true_class]

logits = [2.0, 5.0, 1.0]
true_class = 1
print(f"Naive:  {cross_entropy_naive(true_class, logits):.6f}")
print(f"Stable: {cross_entropy_stable(true_class, logits):.6f}")
```

The stable loss computes `logsumexp(z) - z_y` directly. It never materializes a probability and then takes its logarithm, which would lose the true-class probability if that value rounded to zero. In production, prefer a framework's fused cross-entropy because it also handles batching, dtype promotion, reductions, and optimized backward computation.

### Step 5: Gradient checking

```python
def numerical_gradient(f, x, h=1e-5):
    grad = []
    for i in range(len(x)):
        x_plus = x[:]
        x_minus = x[:]
        x_plus[i] += h
        x_minus[i] -= h
        grad.append((f(x_plus) - f(x_minus)) / (2 * h))
    return grad

def check_gradient(analytical, numerical, tolerance=1e-5):
    if len(analytical) != len(numerical):
        raise ValueError("gradient lengths differ")
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        denom = max(abs(a), abs(n), 1e-8)
        rel_error = abs(a - n) / denom
        status = "OK" if rel_error < tolerance else "FAIL"
        print(f"  param {i}: analytical={a:.8f} numerical={n:.8f} "
              f"rel_error={rel_error:.2e} [{status}]")

def f(params):
    x, y = params
    return x**2 + 3*x*y + y**3

def f_grad(params):
    x, y = params
    return [2*x + 3*y, 3*x + 3*y**2]

point = [2.0, 1.0]
analytical = f_grad(point)
numerical = numerical_gradient(f, point)
check_gradient(analytical, numerical)
```

## Use It

### Mixed precision simulation

```python
import struct

def float32_to_float16_round(x):
    packed = struct.pack('f', x)
    f32 = struct.unpack('f', packed)[0]
    packed16 = struct.pack('e', f32)
    return struct.unpack('e', packed16)[0]

def simulate_bfloat16(x):
    # Round a finite float32 to nearest bfloat16, ties to even, then
    # store the bfloat16 value in a float32 container for inspection.
    packed = struct.pack('>f', x)
    bits = int.from_bytes(packed, 'big')
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack('>f', rounded.to_bytes(4, 'big'))[0]
```

This is a storage simulation, not mixed-precision training: the returned Python value is still a float64 object holding a value representable in the target format. Real kernels also choose accumulator dtypes and rounding behavior. Production code should use framework dtypes rather than bit manipulation.

### Gradient clipping

```python
def clip_by_norm(gradients, max_norm):
    if max_norm <= 0 or not math.isfinite(max_norm):
        raise ValueError("max_norm must be finite and positive")
    if not all(math.isfinite(g) for g in gradients):
        raise ValueError("cannot repair non-finite gradients by clipping")
    total_norm = math.hypot(*gradients)
    if total_norm > max_norm:
        scale = max_norm / total_norm
        return [g * scale for g in gradients]
    return gradients

grads = [10.0, 20.0, 30.0]
clipped = clip_by_norm(grads, max_norm=5.0)
print(f"Original norm: {math.hypot(*grads):.2f}")
print(f"Clipped norm:  {math.hypot(*clipped):.2f}")
print(f"Direction preserved: {[c/clipped[0] for c in clipped]} == {[g/grads[0] for g in grads]}")
```

### NaN/Inf detection

```python
def check_tensor(name, values):
    has_nan = any(math.isnan(v) for v in values)
    has_inf = any(math.isinf(v) for v in values)
    if has_nan or has_inf:
        print(f"WARNING {name}: nan={has_nan} inf={has_inf}")
        return False
    return True

check_tensor("good", [1.0, 2.0, 3.0])
check_tensor("bad",  [1.0, float('nan'), 3.0])
check_tensor("ugly", [1.0, float('inf'), 3.0])
```

See `code/numerical.py` for complete implementations with all edge cases demonstrated.

## Ship It

This lesson produces:
- `code/numerical.py` with stable softmax, log-sum-exp, cross-entropy, gradient checking, and mixed precision simulation
- `outputs/prompt-numerical-debugger.md` for diagnosing NaN/Inf and numerical issues in training

These stable implementations reappear in Phase 3 when building the training loop and in Phase 4 when implementing attention mechanisms.

## Exercises

1. **Catastrophic cancellation.** Compute the variance of [1000000.0, 1000001.0, 1000002.0] using the naive formula `E[x^2] - E[x]^2` in float32. Then compute it using Welford's online algorithm. Compare the errors against the true variance (0.6667).

2. **Precision hunt.** Starting from float32 `x = 1.0`, repeatedly halve `x` while `float32(1.0) + x != float32(1.0)`. The last value that still changes 1 is machine epsilon; the first value that no longer changes it is approximately half an epsilon under round-to-nearest. Verify the former matches `numpy.finfo(numpy.float32).eps`. Be explicit about float32 casts because Python's built-in `float` is normally float64.

3. **Log-sum-exp edge cases.** Test your `logsumexp_stable` function with: (a) all values equal, (b) one value much larger than the rest, (c) all values very negative (-1000). Verify it gives correct results where the naive version fails.

4. **Gradient checking a neural network layer.** Implement a single linear layer `y = Wx + b` and its analytical backward pass. Use `numerical_gradient` to verify correctness for a 3x2 weight matrix.

5. **Loss scaling experiment.** Simulate training with float16: create random gradients in the range [1e-9, 1e-3], convert to float16, and measure what fraction become zero. Then apply loss scaling (multiply by 1024), convert to float16, scale back, and measure the zero fraction again.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| IEEE 754 | "The float standard" | International standard defining binary floating point formats, rounding rules, and special values (inf, nan). Every modern CPU and GPU implements it. |
| Machine epsilon | "The precision limit" | The gap between 1.0 and the next larger representable value in a format. For float32, it is about 1.19e-7; spacing elsewhere scales with magnitude. |
| Catastrophic cancellation | "Precision loss from subtraction" | When subtracting nearly equal floating point numbers, significant digits cancel and rounding noise dominates the result. |
| Overflow | "Number too big" | A result exceeds the maximum representable value and becomes inf. exp(89) overflows float32. |
| Underflow | "Number too small" | A tiny result loses precision by entering the subnormal range or rounds to zero. Float32 `exp(-104)` rounds to zero. |
| Log-sum-exp trick | "Subtract the max first" | Computing `log(sum(exp(x)))` by factoring out `exp(max(x))`. It prevents exponent overflow and keeps the sum nonzero for non-empty finite input. |
| Stable softmax | "Softmax that does not explode" | Subtracting the largest finite logit before exponentiating. It avoids positive exponent overflow while preserving probabilities up to rounding. |
| Gradient checking | "Verify your backprop" | Comparing analytical gradients from backpropagation against numerical gradients from finite differences to catch implementation bugs. |
| Mixed precision | "Float16 forward, float32 backward" | A per-operation dtype policy: eligible operations use a low-precision format, while sensitive operations and accumulations use wider precision. The backward pass is not necessarily all float32. |
| Loss scaling | "Prevent gradient underflow" | Multiplying the loss before backprop to shift float16 gradients into a representable range, then unscaling before clipping or updating. Dynamic scaling skips non-finite steps and adjusts the factor. |
| bfloat16 | "Brain floating point" | A 16-bit format with 8 exponent bits (roughly float32 range) and 7 fraction bits (less precision than float16). Often convenient for training on supported hardware. |
| Gradient clipping | "Cap the gradient norm" | Scaling a finite gradient vector so its norm does not exceed a threshold. It limits update size but does not repair an unstable computation. |
| NaN | "Not a Number" | Special float value from undefined operations (0/0, inf-inf, sqrt(-1)). Propagates through all subsequent arithmetic. |
| Inf | "Infinity" | Special float value from overflow or division by zero. Can combine to produce NaN (inf - inf, inf * 0). |
| Numerical gradient | "Brute force derivative" | Approximating a derivative by evaluating f(x+h) and f(x-h) and dividing by 2h. Slow but reliable for verification. |

## Further Reading

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg 1991)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) -- the definitive reference, dense but complete
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) -- the NVIDIA paper that introduced loss scaling for float16 training
- [AMP: Automatic Mixed Precision (PyTorch docs)](https://pytorch.org/docs/stable/amp.html) -- practical guide to mixed precision in PyTorch
- [bfloat16 format (Google Cloud TPU docs)](https://cloud.google.com/tpu/docs/bfloat16) -- why Google chose this format for TPUs
- [Kahan Summation (Wikipedia)](https://en.wikipedia.org/wiki/Kahan_summation_algorithm) -- algorithm for reducing rounding error in floating point sums
