"""preprocessing.py

purpose: Apply filtering, trimming and normalization to audio signals
author: Adam Ostheidt
date: 2026-11-22
"""

import numpy as np

FS = 16000          # project sampling rate (Hz)
F_LOW = 100.0       # band-pass lower edge (Hz)
F_HIGH = 4000.0     # band-pass upper edge (Hz)
NUM_TAPS = 401      # FIR length (odd -> Type I linear phase)

#################################################
### Hamming window
#################################################
def hamming(N):
    """Hamming window w[n] = 0.54 - 0.46 cos(2*pi*n/(N-1)), n = 0..N-1."""
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))

#################################################
### FIR design
#################################################
def design_bandpass(f_low, f_high, fs, num_taps=NUM_TAPS):
    """Windowed-sinc band-pass FIR.

    Ideal band-pass = (ideal low-pass at f_high) - (ideal low-pass at f_low).
    An ideal low-pass with cutoff fc has impulse response
        h[m] = (2*fc/fs) * sinc(2*fc*m/fs),   sinc(u) = sin(pi u)/(pi u),
    which is infinite, so we (1) keep num_taps samples centred on m = 0 and
    (2) multiply by a Hamming window to tame the truncation ripple (Gibbs).
    Finally we scale so the gain at the passband centre is exactly 1.
    """
    if num_taps % 2 == 0:
        raise ValueError("num_taps must be odd (symmetric filter with integer delay)")
    m = np.arange(num_taps) - (num_taps - 1) / 2          # ..., -1, 0, 1, ...
    lp = lambda fc: (2 * fc / fs) * np.sinc(2 * fc * m / fs)
    h = (lp(f_high) - lp(f_low)) * hamming(num_taps)
    f_mid = 0.5 * (f_low + f_high)
    h /= np.abs(freq_response(h, fs, [f_mid])[0])
    return h


def freq_response(h, fs, freqs_hz):
    """H(e^{jw}) = sum_n h[n] e^{-jwn}, evaluated directly (no FFT) at freqs_hz."""
    w = 2 * np.pi * np.asarray(freqs_hz, dtype=float) / fs
    n = np.arange(len(h))
    return np.exp(-1j * np.outer(w, n)) @ h


#################################################
### Apply Filtering
#################################################
def convolve(x, h):
    """Full linear convolution y[n] = sum_k h[k] x[n-k], length len(x)+len(h)-1.

    Built as a sum of delayed, scaled copies of x (one per filter tap).
    """
    y = np.zeros(len(x) + len(h) - 1)
    for k, hk in enumerate(h):
        y[k:k + len(x)] += hk * x
    return y


def filter_fir(x, h):
    """Apply FIR h to x and remove its group delay.

    A symmetric filter of length N delays every frequency by (N-1)/2 samples.
    We drop that many samples from the front so the output lines up with the
    input and has the same length.  The first/last (N-1)/2 samples contain
    start-up transients because x is implicitly zero outside its length.
    """
    delay = (len(h) - 1) // 2
    return convolve(x, h)[delay:delay + len(x)]



#################################################
### Trim silence
#################################################
def trim_silence(x, fs, frame_ms=25, hop_ms=10, ratio=0.002, pad_ms=50):
    """Trim leading/trailing silence using short-time energy.

    Split x into overlapping frames, compute E = sum(x^2) per frame, and mark a
    frame "active" if E > ratio * (largest frame energy).  Keep from the first
    active frame to the last, plus pad_ms of margin either side so soft word
    onsets/endings (e.g. a quiet 's') are not clipped.
    ratio = 0.002 means -27 dB below the loudest frame (can test and adjust this).

    Returns (trimmed, start, end) with trimmed = x[start:end].
    """
    frame = int(fs * frame_ms / 1000)
    hop = int(fs * hop_ms / 1000)
    if len(x) < frame:
        return x, 0, len(x)
    n_frames = 1 + (len(x) - frame) // hop
    energy = np.array([np.sum(x[i * hop:i * hop + frame] ** 2) for i in range(n_frames)])
    if energy.max() == 0:
        return x, 0, len(x)
    active = np.where(energy > ratio * energy.max())[0]
    pad = int(fs * pad_ms / 1000)
    start = max(0, active[0] * hop - pad)
    end = min(len(x), active[-1] * hop + frame + pad)
    return x[start:end], start, end


#################################################
### Normalize
#################################################
def normalize_peak(x):
    """Scale so max |x| = 1 (silent signals are returned unchanged)."""
    p = np.max(np.abs(x))
    return x / p if p > 0 else x


#################################################
### Full preprocess 
#################################################
def preprocess(x, fs, f_low=F_LOW, f_high=F_HIGH,
               num_taps=NUM_TAPS, trim=True):
    """Full preprocess pipeline.  

    Order: band-pass (also removes DC) -> trim -> normalize.
    """
    if fs != FS:
        raise ValueError(f"expected {FS} Hz audio, got {fs} Hz (resample first)")
    h = design_bandpass(f_low, f_high, fs, num_taps)
    y = filter_fir(np.asarray(x, dtype=float), h)
    if trim:
        y, _, _ = trim_silence(y, fs)
    return normalize_peak(y)

