# Complex Numbers for AI

> The square root of -1 is not imaginary. It is the key to rotations, frequencies, and half of signal processing.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04 (linear algebra, calculus)
**Time:** ~60 minutes

## Learning Objectives

- Perform complex arithmetic (add, multiply, divide, conjugate) in both rectangular and polar form
- Apply Euler's formula to convert between complex exponentials and trigonometric functions
- Implement the Discrete Fourier Transform using complex roots of unity
- Explain how complex rotations underlie RoPE and sinusoidal positional encodings in transformers

## The Problem

You open a paper on Fourier transforms and there is `i` everywhere. You look at transformer positional encodings and see `sin` and `cos` at different frequencies -- the real and imaginary parts of complex exponentials. You read about quantum computing and find everything expressed in complex vector spaces.

Complex numbers seem abstract. A number system built on the square root of -1 feels like a mathematical trick. But it is not a trick. It is the natural language of rotations and oscillations. Every time something spins, vibrates, or oscillates, complex numbers are the right tool.

Complex numbers provide the most compact route to understanding the Discrete Fourier Transform and its fast FFT algorithms. They also make the geometry of RoPE (Rotary Position Embedding) and sinusoidal positional encodings much easier to see, even though both can be implemented entirely with real-valued sine, cosine, and 2D rotation blocks.

This lesson builds complex arithmetic from scratch, connects it to geometry, and shows you exactly where complex numbers appear in machine learning.

## The Concept

### What is a complex number?

A complex number has two parts: a real part and an imaginary part.

```text
z = a + bi

where:
  a is the real part
  b is the imaginary part
  i is the imaginary unit, defined by i^2 = -1
```

The notation names the coordinates: `Re(z) = a` and `Im(z) = b`. The imaginary part is the real coefficient `b`, not the term `bi`. Two complex numbers are equal exactly when both coordinates match.

Why introduce this new direction at all? The equation `x^2 + 1 = 0` has no real solution. Declaring a number `i` with `i^2 = -1` gives the solutions `x = +/-i`, and combinations `a + bi` are closed under addition, subtraction, multiplication, and division by nonzero numbers. More strongly, the Fundamental Theorem of Algebra says every nonconstant polynomial with complex coefficients has a complex root (and a degree-`n` polynomial has `n` roots when multiplicity is counted). In that precise sense, the complex numbers complete ordinary polynomial algebra.

Geometrically, this extends the number line into a plane. The real numbers sit on one axis, the imaginary multiples on the perpendicular axis, and every complex number is a point or displacement in this plane. This geometry is an interpretation of the arithmetic, not a second definition.

### Complex arithmetic

**Addition.** Add the real parts together, add the imaginary parts together.

```text
(a + bi) + (c + di) = (a + c) + (b + d)i

Example: (3 + 2i) + (1 + 4i) = 4 + 6i
```

**Multiplication.** Use the distributive law and remember that i^2 = -1.

```text
(a + bi)(c + di) = ac + adi + bci + bdi^2
                 = ac + adi + bci - bd
                 = (ac - bd) + (ad + bc)i

Example: (3 + 2i)(1 + 4i) = 3 + 12i + 2i + 8i^2
                            = 3 + 14i - 8
                            = -5 + 14i
```

**Conjugate.** Flip the sign of the imaginary part.

```text
conjugate of (a + bi) = a - bi
```

The product of a complex number and its conjugate is always real:

```text
(a + bi)(a - bi) = a^2 + b^2
```

The right side is `|z|^2`, the squared distance from the origin. Conjugation therefore gives a convenient way to turn a nonzero complex denominator into a positive real number.

**Division.** Multiply numerator and denominator by the conjugate of the denominator.

```text
(a + bi) / (c + di) = (a + bi)(c - di) / (c^2 + d^2)
                      = ((ac + bd) + (bc - ad)i) / (c^2 + d^2)
```

This eliminates the imaginary part from the denominator, giving you a clean complex number. Division is undefined when `c = d = 0`, just as real division by zero is undefined.

### The complex plane

The complex plane maps every complex number to a 2D point. The horizontal axis is the real axis, the vertical axis is the imaginary axis.

```text
z = 3 + 2i  corresponds to the point (3, 2)
z = -1 + 0i corresponds to the point (-1, 0) on the real axis
z = 0 + 4i  corresponds to the point (0, 4) on the imaginary axis
```

A complex number is simultaneously a point and a vector from the origin. This dual interpretation is what makes complex numbers useful for geometry.

### Polar form

Any point in the plane can be described by its distance from the origin and its angle from the positive real axis.

```text
z = r * (cos(theta) + i*sin(theta))

where:
  r = |z| = sqrt(a^2 + b^2)     (magnitude, or modulus)
  theta = atan2(b, a)             (phase, or argument)
```

Here `r >= 0`. For `z != 0`, the angle is not unique: `theta`, `theta + 2*pi`, and every full-turn variant describe the same point. `atan2` returns one principal angle. The zero number has modulus `0` but no defined argument, because the origin points in no direction.

Rectangular form (a + bi) is good for addition. Polar form (r, theta) is good for multiplication.

**Multiplication in polar form.** Multiply the magnitudes, add the angles.

```text
z1 = r1 * e^(i*theta1)
z2 = r2 * e^(i*theta2)

z1 * z2 = (r1 * r2) * e^(i*(theta1 + theta2))
```

This is why complex numbers are perfect for rotations. Multiplying by `w = s*e^(i*phi)` scales every distance by `s` and rotates every angle by `phi`; when `s = 1`, it is a pure rotation.

### Euler's formula

The bridge between complex exponentials and trigonometry:

```text
e^(i*theta) = cos(theta) + i*sin(theta)
```

One way to justify the formula is to substitute `i*theta` into the power series for `e^x`: the even powers collect into the cosine series and the odd powers collect into `i` times the sine series. So this is an identity, not a visual analogy. When theta = pi:

```text
e^(i*pi) = cos(pi) + i*sin(pi) = -1 + 0i = -1

Therefore: e^(i*pi) + 1 = 0
```

Five fundamental constants (e, i, pi, 1, 0) linked in one equation.

### Why Euler's formula matters for ML

Euler's formula says that `e^(i*theta)` traces the unit circle as theta varies. At theta = 0, you are at (1, 0). At theta = pi/2, you are at (0, 1). At theta = pi, you are at (-1, 0). At theta = 3*pi/2, you are at (0, -1). A full rotation is theta = 2*pi.

This means complex exponentials ARE rotations. And rotations are everywhere in signal processing and ML.

### Connection to 2D rotations

Multiplying the complex number (x + yi) by e^(i*theta) rotates the point (x, y) by angle theta around the origin.

```text
Rotation via complex multiplication:
  (x + yi) * (cos(theta) + i*sin(theta))
  = (x*cos(theta) - y*sin(theta)) + (x*sin(theta) + y*cos(theta))i

Rotation via matrix multiplication:
  [cos(theta)  -sin(theta)] [x]   [x*cos(theta) - y*sin(theta)]
  [sin(theta)   cos(theta)] [y] = [x*sin(theta) + y*cos(theta)]
```

They produce identical results. Complex multiplication IS 2D rotation. The rotation matrix is just complex multiplication written in matrix notation.

```mermaid
graph TD
    subgraph "Complex Multiplication = 2D Rotation"
        A["z = x + yi<br/>Point (x, y)"] -->|"multiply by e^(i*theta)"| B["z' = z * e^(i*theta)<br/>Point rotated by theta"]
    end
    subgraph "Equivalent Matrix Form"
        C["vector [x, y]"] -->|"multiply by rotation matrix"| D["[x cos theta - y sin theta,<br/> x sin theta + y cos theta]"]
    end
    B -.->|"same result"| D
```

### Phasors and rotating signals

A complex exponential e^(i*omega*t) is a point rotating around the unit circle at angular frequency omega. As t increases, the point traces the circle.

The real part of this rotating point is cos(omega*t). The imaginary part is sin(omega*t). A sinusoidal signal is the shadow of a rotating complex number.

```text
e^(i*omega*t) = cos(omega*t) + i*sin(omega*t)

Real part:      cos(omega*t)    -- a cosine wave
Imaginary part: sin(omega*t)    -- a sine wave
```

This is the phasor representation. Instead of tracking a wiggly sine wave, you track a smoothly rotating arrow. Phase shifts become angle offsets. Amplitude changes become magnitude changes. Addition of signals becomes vector addition.

### Roots of unity

The N-th roots of unity are N points equally spaced on the unit circle:

```text
omega_N = e^(2*pi*i/N)
w_k = omega_N^k = e^(2*pi*i*k/N)    for k = 0, 1, 2, ..., N-1
```

For N = 4, the roots are: 1, i, -1, -i (the four compass points).
For N = 8, you get the four compass points plus the four diagonals.

They are called roots of unity because each satisfies `w_k^N = 1`. Multiplication by the primitive root `omega_N` advances one equal step around the circle. Roots of unity supply the phase factors used to sample complex sinusoids in the Discrete Fourier Transform; a single point `w_k` should not itself be confused with an entire frequency basis sequence.

### Connection to the DFT

The Discrete Fourier Transform of a signal x[0], x[1], ..., x[N-1] is:

```text
X[k] = sum_{n=0}^{N-1} x[n] * e^(-2*pi*i*k*n/N)
```

For fixed `k`, the samples `e^(2*pi*i*k*n/N)` as `n` varies form the `k`-th complex sinusoid. The minus sign conjugates that sinusoid, so `X[k]` is an unnormalized complex inner product: it measures alignment with frequency bin `k`. Its magnitude encodes strength and its argument encodes phase. The bins mean `k` cycles per `N` samples (or `k*sample_rate/N` hertz when a sample rate is known); bins above `N/2` represent negative frequencies under the usual ordering.

This lesson uses the common convention with no scale factor in the forward DFT and `1/N` in the inverse. Other texts distribute the normalization differently, but a matched forward/inverse pair gives the same reconstruction. The FFT is not a different transform: it is a faster algorithm for computing this same DFT.

For a real-valued signal, the spectrum has conjugate symmetry: `X[N-k] = conjugate(X[k])` (indices modulo `N`). That is why a real sine wave produces a positive-frequency peak and a mirrored negative-frequency peak; those two bins jointly encode one real oscillation.

### Why i is not imaginary

The word "imaginary" is a historical accident. Descartes used it dismissively. But i is no more imaginary than negative numbers were when people first rejected them. Negative numbers answer "what do you subtract 5 from 3 to get?" The imaginary unit answers "what do you square to get -1?"

More usefully: multiplication by `i` acts as a 90-degree rotation. Multiply a real number by `i` once, and it rotates 90 degrees to the imaginary axis. Multiply by `i` again (`i^2`), and it rotates another 90 degrees -- now it points in the negative real direction. That is why `i^2 = -1`: two quarter-turns make a half-turn.

This is why complex numbers are everywhere in engineering. Anything that rotates -- electromagnetic waves, quantum states, signal oscillations, positional encodings -- is naturally described by complex numbers.

### Complex exponentials vs trigonometric functions

Before Euler's formula, engineers wrote signals as A*cos(omega*t + phi) -- amplitude A, frequency omega, phase phi. This works but makes arithmetic painful. Adding two cosines with different phases requires trigonometric identities.

With complex exponentials, `A*e^(i*(omega*t + phi))` is a complex representation whose real part is the cosine signal. Adding representations is complex addition. Multiplying by a phasor adds phase (or frequency when that phasor varies with time), while multiplying general complex values multiplies magnitudes and adds angles.

Complex exponential notation is widespread in signal processing because it makes these operations cleaner. A real sinusoid can be recovered as the real part of one complex exponential, or equivalently as the sum of matched positive- and negative-frequency exponentials. Not every complex signal is merely bookkeeping for a real one: some systems genuinely represent two real channels as in-phase and quadrature components.

### Connection to transformers

**Sinusoidal positional encodings** (original Transformer paper):

```text
PE(pos, 2j) = sin(pos / 10000^(2j/d))
PE(pos, 2j+1) = cos(pos / 10000^(2j/d))
```

Here `j` is a coordinate-pair index, not the imaginary unit. Each sine/cosine pair can be viewed as the two coordinates of a unit complex phasor at one frequency (the order is swapped relative to the usual `cos + i sin` convention, which does not change the core idea). Low frequencies change slowly across positions; high frequencies change quickly. Together the scales give the model several ways to compare positional offsets. They are deterministic features, not a guarantee that every arbitrarily large position has a mathematically unique finite-precision encoding.

**RoPE (Rotary Position Embedding)** takes this further. It groups query and key coordinates into 2D pairs and rotates each pair by a position-dependent angle. Implementations can use real 2x2 rotation blocks or treat each pair as one complex number; complex tensors are not required. When the rotated query at position `m` is dotted with the rotated key at position `n`, the shared absolute rotations cancel algebraically, leaving dependence on the relative angle `n - m`. RoPE modifies the query-key attention score; it does not make the whole transformer a complex-valued network.

| Operation | Algebraic Form | Geometric Meaning |
|-----------|---------------|-------------------|
| Addition | (a+c) + (b+d)i | Vector addition in the plane |
| Multiplication | (ac-bd) + (ad+bc)i | Rotate and scale |
| Conjugate | a - bi | Reflect over real axis |
| Magnitude | sqrt(a^2 + b^2) | Distance from origin |
| Phase | atan2(b, a) | Angle from positive real axis |
| Division | multiply by conjugate | Reverse rotation and rescale |
| Power | r^n * e^(i*n*theta) | Rotate n times, scale by r^n |

```mermaid
graph LR
    subgraph "Unit Circle"
        direction TB
        U1["e^(i*0) = 1"] -.-> U2["e^(i*pi/2) = i"]
        U2 -.-> U3["e^(i*pi) = -1"]
        U3 -.-> U4["e^(i*3pi/2) = -i"]
        U4 -.-> U1
    end
    subgraph "Applications"
        A1["Euler's formula:<br/>e^(i*theta) = cos + i*sin"]
        A2["DFT uses roots of unity:<br/>e^(2*pi*i*k/N)"]
        A3["RoPE uses rotation:<br/>q * e^(i*m*theta)"]
    end
    U1 --> A1
    U1 --> A2
    U1 --> A3
```

```figure
roots-of-unity
```

## Build It

### Step 1: Complex class

Build a Complex number class that supports arithmetic, magnitude, phase, and conversion between rectangular and polar forms.

```python
import math

class Complex:
    def __init__(self, real, imag=0.0):
        self.real = real
        self.imag = imag

    def __add__(self, other):
        return Complex(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        r = self.real * other.real - self.imag * other.imag
        i = self.real * other.imag + self.imag * other.real
        return Complex(r, i)

    def __truediv__(self, other):
        denom = other.real ** 2 + other.imag ** 2
        if denom == 0:
            raise ZeroDivisionError("division by zero complex number")
        r = (self.real * other.real + self.imag * other.imag) / denom
        i = (self.imag * other.real - self.real * other.imag) / denom
        return Complex(r, i)

    def magnitude(self):
        return math.sqrt(self.real ** 2 + self.imag ** 2)

    def phase(self):
        return math.atan2(self.imag, self.real)

    def conjugate(self):
        return Complex(self.real, -self.imag)
```

### Step 2: Polar conversion and Euler's formula

```python
def to_polar(z):
    return z.magnitude(), z.phase()

def from_polar(r, theta):
    return Complex(r * math.cos(theta), r * math.sin(theta))

def euler(theta):
    return Complex(math.cos(theta), math.sin(theta))
```

Verify: `euler(theta).magnitude()` should always be 1.0. `euler(0)` should give (1, 0). `euler(pi)` should give (-1, 0).

### Step 3: Rotation

Rotating a point (x, y) by angle theta is one complex multiplication:

```python
point = Complex(3, 4)
rotated = point * euler(math.pi / 4)
```

The magnitude stays the same. Only the angle changes.

### Step 4: DFT from complex arithmetic

```python
def dft(signal):
    N = len(signal)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            total = total + Complex(signal[n], 0) * euler(angle)
        result.append(total)
    return result
```

This is the O(N^2) DFT. Each output X[k] is the sum of the signal samples multiplied by roots of unity.

### Step 5: Inverse DFT

The inverse DFT reconstructs the original signal from its spectrum. The only changes from the forward DFT: flip the sign in the exponent and divide by N.

```python
def idft(spectrum):
    N = len(spectrum)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            total = total + spectrum[k] * euler(angle)
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

This gives reconstruction up to floating-point roundoff. Apply DFT, then the matching IDFT, and you get back the original signal to machine precision. The transform itself loses no information; discarding or modifying spectrum values can.

### Step 6: Roots of unity

```python
def roots_of_unity(N):
    return [euler(2 * math.pi * k / N) for k in range(N)]
```

Verify two properties:
- Every root has magnitude exactly 1.
- For `N > 1`, the sum of all `N` roots is zero (they cancel out by symmetry).

More precisely, the `N` sampled sequences `phi_k[n] = e^(2*pi*i*k*n/N)` are mutually orthogonal under the complex inner product: the sum of `conjugate(phi_k[n]) * phi_l[n]` over `n` is `N` when `k = l` and `0` otherwise. That orthogonality is what makes them a basis and yields the inverse DFT. The `N` root points alone are not vectors in an `N`-dimensional basis.

## Use It

Python has built-in complex number support. The literal `j` represents the imaginary unit.

```python
z = 3 + 2j
w = 1 + 4j

print(z + w)
print(z * w)
print(abs(z))

import cmath
print(cmath.phase(z))
print(cmath.exp(1j * cmath.pi))
```

For arrays, numpy handles complex numbers natively:

```python
import numpy as np

z = np.array([1+2j, 3+4j, 5+6j])
print(np.abs(z))
print(np.angle(z))
print(np.conj(z))
print(np.real(z))
print(np.imag(z))

samples = np.arange(128)
signal = np.sin(2 * np.pi * 5 * samples / 128)
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(128, d=1/128)
```

## Ship It

Run `code/complex_numbers.py` to generate `outputs/skill-complex-arithmetic.md`.

## Exercises

1. **Complex arithmetic by hand.** Compute (2 + 3i) * (4 - i) and verify with the code. Then compute (5 + 2i) / (1 - 3i). Draw both results on the complex plane and check that multiplication rotated and scaled the first number.

2. **Rotation sequence.** Start with the point (1, 0). Multiply by e^(i*pi/6) twelve times. Verify that you return to (1, 0) after 12 multiplications. Print the coordinates at each step and confirm they trace a regular 12-gon.

3. **DFT of a known signal.** For `n = 0, ..., 31`, create `x[n] = sin(2*pi*3*n/32) + 0.5*sin(2*pi*7*n/32)`. Run your DFT. Verify peaks at bins `3` and `7` and their conjugate-symmetric mirrors `29` and `25`. With this lesson's unnormalized forward DFT, the magnitudes are `N*A/2`: the bin-7 peak is half the bin-3 peak.

4. **Roots of unity visualization.** Compute the 8th roots of unity. Verify that they sum to zero. Verify that multiplying any root by the primitive root e^(2*pi*i/8) gives the next root.

5. **Rotation matrix equivalence.** For 10 random angles and 10 random points, verify that complex multiplication gives the same result as matrix-vector multiplication with the 2x2 rotation matrix. Print the maximum numerical difference.

## Key Terms

| Term | What it means |
|------|---------------|
| Complex number | A number a + bi where a is the real part, b is the imaginary part, and i^2 = -1 |
| Imaginary unit | The number i, defined by i^2 = -1; multiplication by i acts as a 90-degree rotation in the complex plane |
| Complex plane | The 2D plane where the x-axis is real and the y-axis is imaginary. Also called the Argand plane |
| Magnitude (modulus) | The distance from the origin: sqrt(a^2 + b^2). Written as &#124;z&#124; in math and `abs(z)` in code |
| Phase (argument) | An angle from the positive real axis, defined modulo `2*pi`; `atan2(b, a)` selects a principal value. Written as arg(z) |
| Conjugate | The mirror image across the real axis: conjugate of a + bi is a - bi |
| Polar form | Expressing z as r * e^(i*theta) instead of a + bi. Makes multiplication easy |
| Euler's formula | e^(i*theta) = cos(theta) + i*sin(theta). Connects exponentials to trigonometry |
| Phasor | A rotating complex number e^(i*omega*t) representing a sinusoidal signal |
| Roots of unity | The N complex numbers e^(2*pi*i*k/N) for k = 0 to N-1. N equally spaced points on the unit circle |
| DFT | Discrete Fourier Transform. Decomposes a signal into complex sinusoidal components using roots of unity |
| RoPE | Rotary Position Embedding. Applies pairwise 2D rotations (equivalently, complex multiplication) so query-key scores depend on relative position |

## Further Reading

- [Visual Introduction to Euler's Formula](https://betterexplained.com/articles/intuitive-understanding-of-eulers-formula/) - builds geometric intuition without heavy notation
- [Su et al.: RoFormer (2021)](https://arxiv.org/abs/2104.09864) - the paper introducing Rotary Position Embedding using complex rotations
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - the original Transformer paper with sinusoidal positional encodings
- [3Blue1Brown: Euler's formula with introductory group theory](https://www.youtube.com/watch?v=mvmuCPvRoWQ) - visual explanation of why e^(i*pi) = -1
- [Needham: Visual Complex Analysis](https://global.oup.com/academic/product/visual-complex-analysis-9780198534464) - the best visual treatment of complex numbers, full of geometric insight
- [Strang: Introduction to Linear Algebra, Ch. 10](https://math.mit.edu/~gs/linearalgebra/) - complex numbers in the context of linear algebra and eigenvalues
