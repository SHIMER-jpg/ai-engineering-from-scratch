# The Fourier Transform

> A finite sampled signal can be re-expressed as a weighted sum of discrete complex sinusoids; the Fourier transform finds those weights.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-04, 19 (complex numbers)
**Time:** ~90 minutes

## Learning Objectives

- Implement the DFT from scratch and verify it against the O(N log N) Cooley-Tukey FFT
- Interpret frequency coefficients: extract amplitude, phase, and power spectrum from a signal
- Apply the convolution theorem to perform convolution via FFT multiplication
- Connect Fourier frequency decomposition to transformer positional encodings and CNN convolution layers

## The Problem

An audio recording is a sequence of pressure measurements over time. A stock price is a sequence of values over days. An image is a grid of pixel intensities over space. All of these are data in the time domain (or space domain). You see values changing over some index.

But many patterns are invisible in the time domain. Is this audio signal a pure tone or a chord? Does this stock price have a weekly cycle? Does this image have a repeating texture? These questions are about frequency content, and the time domain hides it.

The Fourier transform converts data from the time domain to the frequency domain. For the DFT, this means treating a finite list of samples as one period of a repeating signal and decomposing it into a fixed set of complex sinusoids. Each coefficient carries magnitude (strength) and phase (alignment). Converting that magnitude into a physical sinusoid amplitude requires a normalization convention, explained below.

This matters for ML because frequency-domain thinking appears in many systems. CNN libraries usually compute sliding cross-correlation, a close relative of convolution; either operation can sometimes be accelerated in the frequency domain. Sinusoidal transformer position encodings use multiple frequencies, though they are not themselves a Fourier transform. Many audio models consume spectrogram-derived features, and time-series models use spectra to expose periodic patterns.

## The Concept

### Bridge from samples and complex numbers

A sample index and a frequency-bin index answer different questions:

- `n` identifies **when** (or where) a measurement was taken: `x[n]`.
- `k` identifies **which discrete oscillation** is being tested: `X[k]`.

If samples are taken every `1/fs` seconds, sample `n` occurs at `t_n = n/fs`. The DFT basis for bin `k` completes `k` cycles across the `N`-sample record. Euler's identity connects the complex notation to familiar waves:

```text
e^(i theta) = cos(theta) + i sin(theta)
```

Multiplying by `e^(-i theta)` and summing measures how strongly the samples align with that rotating unit vector. The real and imaginary parts retain the cosine-like and sine-like alignment together, which is why the coefficients are complex even when the input is real.

This is the same change-of-basis idea used earlier in linear algebra, now with a basis chosen in advance: the `N` sampled complex sinusoids are mutually orthogonal over the `N` sample positions. The DFT coefficient is the coordinate along one of those frequency directions. Unlike Gram-Schmidt, the DFT does not construct a basis from the input signal; it tests the signal against this fixed Fourier basis.

### The DFT definition

Given N samples x[0], x[1], ..., x[N-1], the Discrete Fourier Transform produces N frequency coefficients X[0], X[1], ..., X[N-1]:

```text
X[k] = sum_{n=0}^{N-1} x[n] * e^(-2*pi*i*k*n/N)

for k = 0, 1, ..., N-1
```

Each `X[k]` is a complex coefficient. Its magnitude `|X[k]|` measures how strongly bin `k` is present under this unnormalized forward-DFT convention, and `angle(X[k])` gives its phase relative to the record boundary. The bin number is not a frequency in hertz until the sample rate is known: `f_k = k fs/N` for the nonnegative bins.

The key insight: `e^(-2*pi*i*k*n/N)` is a rotating phasor at frequency k. The DFT computes the correlation between the signal and each of N equally-spaced frequencies. If the signal contains energy at frequency k, the correlation is large. If not, it is near zero.

### What each coefficient means

**X[0]: the DC component.** This is the sum of all samples -- proportional to the mean. It represents the constant (zero-frequency) offset of the signal.

```text
X[0] = sum_{n=0}^{N-1} x[n] * e^0 = sum of all samples
```

**Positive-frequency bins.** For even `N`, bins `1` through `N/2 - 1` represent positive frequencies; for odd `N`, they run through `(N-1)/2`. Bin `k` represents `k` cycles per `N` samples. Higher `k` means faster oscillation up to Nyquist.

**X[N/2]: the Nyquist bin (even N only).** It represents `fs/2`, the highest distinct sampled frequency. Nyquist is set by the sample rate, not by `N`; increasing `N` at fixed `fs` makes bins closer together but does not raise Nyquist.

**Upper-index bins are negative frequencies.** Interpret bin `k > N/2` as `(k-N)fs/N`. For real-valued signals, `X[N-k] = conj(X[k])`, so these bins carry the conjugate counterparts of the positive-frequency bins rather than new independent information. For complex inputs, that symmetry need not hold. Negative frequencies are not "fake": together with positive frequencies they encode the direction of complex rotation, and both are needed to reconstruct a real sinusoid.

### Inverse DFT

The inverse DFT reconstructs the original signal from its frequency coefficients:

```text
x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * e^(2*pi*i*k*n/N)

for n = 0, 1, ..., N-1
```

The only differences from the forward DFT under **this convention** are the positive exponent and the `1/N` factor. Other libraries may split normalization between the forward and inverse transforms, so always check the convention before comparing coefficients.

Mathematically, the inverse DFT reconstructs all `N` samples exactly: the DFT is an invertible change of basis, not compression. Computer arithmetic introduces tiny roundoff errors. Discarding phase, dropping bins, or rounding coefficients *does* lose information.

### The FFT: making it fast

The DFT as defined above is O(N^2): for each of N output coefficients, you sum over N input samples. For N = 1 million, that is 10^12 operations.

The Fast Fourier Transform (FFT) is a family of algorithms that computes the same DFT in `O(N log N)` arithmetic operations. The rough comparison `N log2 N` versus `N^2` explains the scale-up, although actual operation counts and runtime constants depend on the implementation and hardware.

The Cooley-Tukey algorithm (the most common FFT) works by divide and conquer:

1. Split the signal into even-indexed and odd-indexed samples.
2. Compute the DFT of each half recursively.
3. Combine the two half-size DFTs using "twiddle factors" e^(-2*pi*i*k/N).

```text
X[k] = E[k] + e^(-2*pi*i*k/N) * O[k]          for k = 0, ..., N/2 - 1
X[k + N/2] = E[k] - e^(-2*pi*i*k/N) * O[k]    for k = 0, ..., N/2 - 1

where E = DFT of even-indexed samples
      O = DFT of odd-indexed samples
```

The symmetry means each level of recursion does O(N) work, and there are log2(N) levels. Total: O(N log N).

```mermaid
graph TD
    subgraph "8-point FFT (Cooley-Tukey)"
        X["x[0..7]<br/>8 samples"] -->|"split even/odd"| E["Even: x[0,2,4,6]"]
        X -->|"split even/odd"| O["Odd: x[1,3,5,7]"]
        E -->|"4-pt FFT"| EK["E[0..3]"]
        O -->|"4-pt FFT"| OK["O[0..3]"]
        EK -->|"combine with twiddle factors"| XK["X[0..7]"]
        OK -->|"combine with twiddle factors"| XK
    end
    subgraph "Complexity"
        C1["DFT: O(N^2) = 64 multiplications"]
        C2["FFT: O(N log N) = 24 multiplications"]
    end
```

This simple radix-2 Cooley-Tukey implementation requires a power-of-two length. FFTs in general do not: mixed-radix, Bluestein, and other algorithms handle many lengths. Production libraries often support arbitrary lengths, although padding to a nearby efficient length can improve speed. Padding is an implementation choice and changes the density of sampled frequency points; it does not add measured information.

### Spectral analysis

The **raw squared-magnitude spectrum** is `|X[k]|^2`. With the DFT convention above, Parseval's theorem uses a `1/N` factor, so normalization is required when interpreting this as energy or power in physical units.

The **phase spectrum** is `angle(X[k])`, the phase offset of each bin. Magnitude is useful for detecting frequencies, but phase controls timing and waveform shape and is essential for exact reconstruction. It is safe to ignore phase only when the task truly needs magnitude-only features.

```text
Power at frequency k:  P[k] = |X[k]|^2 = X[k].real^2 + X[k].imag^2
Phase at frequency k:  phi[k] = atan2(X[k].imag, X[k].real)
```

For a real signal containing a sinusoid exactly on a DFT bin, a common **single-sided amplitude spectrum** is `2|X[k]|/N` for interior positive-frequency bins. Do not double DC or, for even `N`, the Nyquist bin. A two-sided amplitude spectrum instead uses `|X[k]|/N` for every bin. Windowing changes amplitude too, so amplitude estimation may also require correction by the window's coherent gain.

### Frequency resolution

The frequency resolution of the DFT depends on the number of samples N and the sampling rate fs.

```text
Frequency of bin k:      f_k = k * fs / N
Frequency resolution:    delta_f = fs / N
Maximum frequency:       f_max = fs / 2  (Nyquist)
```

Because `T = N/fs`, bin spacing is also `1/T`. A longer observation gives denser bins and usually helps separate nearby stationary tones. Actual separability also depends on the window and signal-to-noise ratio: windows that suppress leakage broaden each peak. To sample higher frequencies without aliasing, you need a higher sample rate and an appropriate anti-aliasing filter.

### The convolution theorem

This is one of the most important results in signal processing and directly relevant to CNNs.

**Convolution in the time domain equals pointwise multiplication in the frequency domain.**

```text
x * h = IFFT(FFT(x) . FFT(h))

where * is convolution and . is element-wise multiplication
```

Why this matters:

- Direct convolution of two signals of length N and M takes O(N*M) operations.
- If the padded transform length is `L >= N + M - 1`, FFT-based convolution takes `O(L log L)`.
- For large kernels, FFT convolution is dramatically faster.
- Some convolutional layers with large kernels are implemented this way; many use direct, tiled, or other optimized algorithms instead.

The equation as written uses the lesson's convention: the forward DFT is unscaled and the inverse carries `1/L`. With another normalization convention, an additional scale factor may be needed. An `L`-point DFT product naturally produces length-`L` circular convolution (indices wrap modulo `L`). For linear convolution of lengths `N` and `M`, zero-pad both to at least `N + M - 1` before transforming; a longer efficient FFT length is also valid, then trim the result.

```mermaid
graph LR
    subgraph "Time Domain"
        TA["Signal x[n]"] -->|"convolve (slow: O(NM))"| TC["Output y[n]"]
        TB["Filter h[n]"] -->|"convolve"| TC
    end
    subgraph "Frequency Domain"
        FA["FFT(x)"] -->|"multiply (fast: O(N))"| FC["FFT(x) * FFT(h)"]
        FB["FFT(h)"] -->|"multiply"| FC
        FC -->|"IFFT"| FD["y[n]"]
    end
    TA -.->|"FFT"| FA
    TB -.->|"FFT"| FB
    FD -.->|"same result"| TC
```

### Windowing

The DFT assumes the signal is periodic -- it treats the N samples as one period of an infinitely repeating signal. If the signal does not start and end at the same value, this creates a discontinuity at the boundary, which shows up as spurious high-frequency content. This is called spectral leakage.

Windowing reduces leakage by tapering the signal near its ends before computing the DFT (some windows reach zero exactly; others do not). This is a tradeoff, not a free cleanup: lower side lobes reduce contamination from strong nearby tones, while a wider main lobe makes close tones harder to separate and changes measured amplitude.

Common windows:

| Window | Shape | Main lobe width | Side lobe level | Use case |
|--------|-------|----------------|-----------------|----------|
| Rectangular | Flat (no window) | Narrowest | Highest (-13 dB) | When signal is exactly periodic in N samples |
| Hann | Raised cosine | Moderate | Low (-31 dB) | General purpose spectral analysis |
| Hamming | Modified cosine | Moderate | Lower (-42 dB) | Audio processing, speech analysis |
| Blackman | Triple cosine | Wide | Very low (-58 dB) | When side lobe suppression is critical |

```text
Hann window:    w[n] = 0.5 * (1 - cos(2*pi*n / (N-1)))
Hamming window: w[n] = 0.54 - 0.46 * cos(2*pi*n / (N-1))
```

Apply the window by multiplying it element-wise with the signal before the DFT: `X = DFT(x * w)`.

### DFT properties

| Property | Time Domain | Frequency Domain |
|----------|-------------|-----------------|
| Linearity | a*x + b*y | a*X + b*Y |
| Circular time shift by m | x[(n - m) mod N] | X[k] * e^(-2*pi*i*k*m/N) |
| Integer-bin frequency shift by k0 | x[n] * e^(2*pi*i*k0*n/N) | X[(k-k0) mod N] |
| Convolution | x * h | X * H (pointwise) |
| Pointwise multiplication | x[n]h[n] | (1/N) times the circular convolution of X and H |
| Parseval's theorem | sum \|x[n]\|^2 | (1/N) * sum \|X[k]\|^2 |
| Conjugate symmetry (real input) | x[n] real | X[k] = conj(X[N-k]) |

Parseval's theorem says the time-domain energy equals the properly normalized frequency-domain energy. The factor shown is specific to the unnormalized-forward, `1/N`-inverse convention used here.

### Connection to positional encodings

The original Transformer uses sinusoidal positional encodings:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each dimension pair `(2i, 2i+1)` evaluates sine and cosine at a different angular frequency. The frequencies are geometrically spaced from high to low. This is Fourier-like feature construction, but no DFT is being computed: position is mapped directly to a bank of sinusoidal features.

The key properties this provides:

- **Position signal:** Across the intended finite context, the frequency bank is designed to make positions distinguishable; global uniqueness for every possible real or integer position is not guaranteed by a simple slogan.
- **Bounded values:** sin and cos are always in [-1, 1].
- **Relative displacement structure:** For each sine/cosine pair, angle-addition identities express the encoding at `p+k` as a rotation of the encoding at `p` whose coefficients depend on `k`. This makes relative offsets accessible to learned linear operations; it does not guarantee that attention will learn or use them.

### Connection to CNNs

A convolution layer applies a learned kernel while sliding it across a signal or image. Most deep-learning APIs actually compute **cross-correlation** (the kernel is not reversed). The distinction rarely affects learning because the kernel is learned, but the standard convolution theorem applies directly to mathematical convolution; cross-correlation uses a conjugation or reversed kernel in the corresponding frequency expression.

By the convolution theorem, this is equivalent to:
1. FFT the input
2. FFT the kernel
3. Multiply in frequency domain
4. IFFT the result

Standard CNN implementations generally favor highly optimized direct or tiled methods for small kernels such as `3 x 3`. FFT-based methods can win for sufficiently large kernels or spatial sizes, but padding, transforms, memory traffic, and batch shape determine the crossover. FNet is a separate transformer-style example: it replaces self-attention sublayers with unparameterized Fourier mixing and reported competitive results on some benchmarks. That does not mean an FFT is universally a drop-in replacement for attention.

### Spectrograms and the Short-Time Fourier Transform

A single FFT gives you the frequency content of the entire signal, but tells you nothing about when those frequencies occur. A chirp (a signal whose frequency increases over time) and a chord (all frequencies present simultaneously) can have the same magnitude spectrum.

The Short-Time Fourier Transform (STFT) solves this by computing FFTs on overlapping, windowed frames. Its output is complex and retains local magnitude and phase. A **spectrogram** usually means the magnitude squared (sometimes magnitude) of that STFT: time on one axis, frequency on the other, and intensity showing local spectral strength.

```text
STFT procedure:
1. Choose a window size (e.g., 1024 samples)
2. Choose a hop size (e.g., 256 samples -- 75% overlap)
3. For each window position:
   a. Extract the windowed segment
   b. Apply a Hann/Hamming window
   c. Compute FFT
   d. Store the magnitude spectrum as one column of the spectrogram
```

Window size controls the STFT tradeoff: longer frames improve frequency discrimination but blur when events happen; shorter frames improve time localization but broaden frequency peaks. Hop size controls how densely frames are sampled and, together with the window, affects whether inverse STFT reconstruction is possible.

Spectrogram-derived features are common inputs to audio ML models, but not universal. Whisper, for example, uses log-mel spectrograms. A mel filter bank pools FFT-bin energy into perceptually motivated, nonuniform frequency bands; taking a logarithm compresses dynamic range.

### Aliasing

If a continuous signal contains frequencies above `fs/2`, sampling at rate `fs` can fold them into lower frequencies. The value exactly at `fs/2` is the special Nyquist boundary and has only one alternating sample pattern. More generally, continuous frequencies separated by integer multiples of `fs` produce the same sampled complex exponential; for real cosines, reflection around multiples of `fs` also creates ambiguity. A 90 Hz cosine sampled at 100 Hz therefore has the same samples as a 10 Hz cosine.

```text
Example:
  True signal: 90 Hz cosine wave
  Sampling rate: 100 Hz
  Apparent frequency: 100 - 90 = 10 Hz

  The samples from the 90 Hz cosine at 100 Hz sampling rate
  are identical to the samples from a 10 Hz cosine.
  No amount of math can recover the original 90 Hz.
```

This is why analog-to-digital converters use an analog low-pass anti-aliasing filter before sampling. In ML, subsampling signals or feature maps can similarly alias high spatial or temporal frequencies unless filtering occurs first; anti-aliased downsampling methods make that tradeoff explicit.

### Zero-padding does not increase resolution

A common misconception is that zero-padding a signal before an FFT improves its ability to resolve two nearby tones. It does not. Zero-padding samples the same finite-record discrete-time Fourier transform on a denser frequency grid, producing a smoother spectrum and enabling more precise interpolation of an isolated peak. It cannot create the missing observation time needed to separate unresolved components.

The natural bin spacing is `1/T`, where `T = N/fs`. The rule `T approximately 1/delta_f` is a useful scale, not a universal resolution guarantee: window choice, amplitudes, noise, and the estimator also matter. No amount of zero-padding changes the underlying record length.

```figure
fourier-synthesis
```

## Build It

### Step 1: DFT from scratch

The O(N^2) DFT follows directly from the definition.

```python
import math

class Complex:
    ...

def dft(x):
    N = len(x)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            xn = x[n] if isinstance(x[n], Complex) else Complex(x[n])
            total = total + xn * w
        result.append(total)
    return result
```

### Step 2: Inverse DFT

Same structure, positive exponent, divide by N.

```python
def idft(X):
    N = len(X)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            total = total + X[k] * w
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

### Step 3: FFT (Cooley-Tukey)

The radix-2 fast path splits even and odd indices, recurses, and combines with twiddle factors. This teaching implementation falls back to the direct DFT whenever a recursive subproblem has odd length, so it returns correct results for other nonempty lengths but may lose the `O(N log N)` advantage. A production FFT uses more algorithms and careful numerical engineering.

```python
def fft(x):
    N = len(x)
    if N == 0:
        return []
    if N <= 1:
        return [x[0] if isinstance(x[0], Complex) else Complex(x[0])]
    if N % 2 != 0:
        return dft(x)

    even = fft([x[i] for i in range(0, N, 2)])
    odd = fft([x[i] for i in range(1, N, 2)])

    result = [Complex(0)] * N
    for k in range(N // 2):
        angle = -2 * math.pi * k / N
        twiddle = Complex(math.cos(angle), math.sin(angle))
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t
    return result
```

### Step 4: Spectral analysis helpers

```python
def power_spectrum(X):
    return [xk.real ** 2 + xk.imag ** 2 for xk in X]

def convolve_fft(x, h):
    N = len(x) + len(h) - 1
    padded_N = 1
    while padded_N < N:
        padded_N *= 2

    x_padded = x + [0.0] * (padded_N - len(x))
    h_padded = h + [0.0] * (padded_N - len(h))

    X = fft(x_padded)
    H = fft(h_padded)

    Y = [xk * hk for xk, hk in zip(X, H)]

    y = idft(Y)
    return [y[n].real for n in range(N)]
```

## Use It

For real work, use NumPy's optimized FFT implementation. For real-valued input, `rfft` returns only the nonnegative-frequency half, including Nyquist when `N` is even.

```python
import numpy as np

fs = 256
signal = np.sin(2 * np.pi * 5 * np.arange(256) / fs)
spectrum = np.fft.rfft(signal)
freqs = np.fft.rfftfreq(len(signal), d=1/fs)

raw_squared_magnitude = np.abs(spectrum) ** 2

# Single-sided amplitude for this unwindowed real signal.
amplitude = np.abs(spectrum) / len(signal)
amplitude[1:-1] *= 2  # even N: do not double DC or Nyquist
```

Windowing with NumPy:

```python
window = np.hanning(len(signal))
windowed = signal * window
spectrum = np.fft.rfft(windowed)
```

For direct linear convolution:

```python
kernel = np.array([0.25, 0.5, 0.25])
result = np.convolve(signal, kernel, mode="full")
```

Here is a minimal NumPy STFT. It returns complex coefficients; square their magnitudes only when a power-like spectrogram is what the model needs.

```python
def stft_numpy(x, frame_size=256, hop_size=64):
    if len(x) < frame_size:
        x = np.pad(x, (0, frame_size - len(x)))
    window = np.hanning(frame_size)
    frames = []
    for start in range(0, len(x) - frame_size + 1, hop_size):
        frame = x[start:start + frame_size] * window
        frames.append(np.fft.rfft(frame))
    return np.stack(frames, axis=1)

Zxx = stft_numpy(signal)
spectrogram = np.abs(Zxx) ** 2
```

The spectrogram matrix has shape (n_frequencies, n_time_frames). Each column is the power spectrum at one time window. This is what audio ML models consume as input.

## Ship It

Run `code/fourier.py` to generate `outputs/prompt-spectral-analyzer.md`.

## Exercises

1. **Pure tone identification.** Create a signal with a single sine wave at an unknown frequency (between 1 and 50 Hz), sampled at 128 Hz for 1 second. Use your DFT to identify the frequency. Verify the answer matches. Now add Gaussian noise with standard deviation 0.5 and repeat. How does noise affect the spectrum?

2. **FFT vs DFT verification.** Generate a random signal of length 64. Compute both DFT (O(N^2)) and FFT. Verify that all coefficients match to within 1e-10. Time both functions on signals of length 256, 512, 1024, and 2048. Plot the ratio of DFT time to FFT time.

3. **Convolution theorem proof by example.** Create signal x = [1, 2, 3, 4, 0, 0, 0, 0] and filter h = [1, 1, 1, 0, 0, 0, 0, 0]. Compute their circular convolution directly (nested loop). Then compute it via FFT (transform, multiply, inverse transform). Verify the results match. Now do linear convolution by zero-padding appropriately.

4. **Windowing effects.** Create a signal that is the sum of two sine waves at 10 Hz and 12 Hz, sampled at 128 Hz for 1 second. Repeat after shifting the tones off the DFT-bin centers (for example, 10.3 Hz and 12.3 Hz). Compare rectangular, Hann, and Hamming windows. Discuss the tradeoff between leakage suppression and main-lobe width instead of assuming one window must always separate the peaks best.

5. **Positional encoding analysis.** Generate sinusoidal positional encodings for `d_model = 128` and `max_pos = 512`. Use the cosine angle-difference identity to explain why their dot product depends on displacement, then verify numerically that pairs with the same `|p1-p2|` match up to floating-point error. Plot the result against displacement: does it decay monotonically, or oscillate because it is a sum of cosines?

## Key Terms

| Term | What it means |
|------|---------------|
| DFT (Discrete Fourier Transform) | Converts N time-domain samples into N frequency-domain coefficients. Each coefficient is the correlation with a complex sinusoid at that frequency |
| FFT (Fast Fourier Transform) | An O(N log N) algorithm to compute the DFT. The Cooley-Tukey algorithm splits even/odd indices recursively |
| Inverse DFT | Reconstructs the time-domain signal from frequency coefficients. Same formula as DFT with flipped exponent sign and 1/N scaling |
| Frequency bin | Index `k` in the DFT output. For upper bins, signed frequency is `(k-N)fs/N`, not `k fs/N` interpreted as a new positive frequency |
| DC component | X[0], the zero-frequency coefficient. Proportional to the signal mean |
| Nyquist frequency | `fs/2`, the boundary of the unaliased frequency interval at sampling rate `fs`; content above it folds into aliases |
| Power spectrum | A squared-magnitude spectrum with a stated normalization; raw `\|X[k]\|^2` alone depends on DFT length and convention |
| Phase spectrum | `angle(X[k])`, the phase of each frequency coefficient; necessary for exact waveform reconstruction |
| Spectral leakage | Spurious frequency content caused by treating a non-periodic signal as periodic. Reduced by windowing |
| Window function | A tapering function (Hann, Hamming, Blackman) applied before DFT to reduce spectral leakage |
| Twiddle factor | The complex exponential e^(-2*pi*i*k/N) used to combine sub-DFTs in the FFT butterfly computation |
| Convolution theorem | Circular convolution maps to pointwise DFT multiplication; padding makes it compute linear convolution. Scaling follows the chosen DFT convention |
| Circular convolution | Convolution where the signal wraps around. This is what the DFT naturally computes |
| Linear convolution | Standard convolution without wraparound. Achieved by zero-padding before DFT |
| Parseval's theorem | Total energy is preserved through the Fourier transform. sum \|x[n]\|^2 = (1/N) sum \|X[k]\|^2 |
| Aliasing | When frequencies above Nyquist appear as lower frequencies due to insufficient sampling rate |

## Further Reading

- [Cooley & Tukey: An Algorithm for the Machine Calculation of Complex Fourier Series (1965)](https://www.ams.org/journals/mcom/1965-19-090/S0025-5718-1965-0178586-1/) - the original FFT paper that changed computing
- [3Blue1Brown: But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY) - the best visual introduction to Fourier transforms
- [Lee-Thorp et al.: FNet: Mixing Tokens with Fourier Transforms (2021)](https://arxiv.org/abs/2105.03824) - replaces self-attention with FFT in transformers
- [Smith: The Scientist and Engineer's Guide to Digital Signal Processing](http://www.dspguide.com/) - free online textbook covering FFT, windowing, and spectral analysis in depth
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - sinusoidal positional encodings derived from Fourier frequency decomposition
- [Radford et al.: Whisper (2022)](https://arxiv.org/abs/2212.04356) - speech recognition using mel-spectrograms as input representation
