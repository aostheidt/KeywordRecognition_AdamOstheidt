"""mfcc.py

purpose: Stage 5 - feature extraction (log Mel filterbank energies, no DCT).
         windowed frames -> FFT -> power spectrum -> Mel filterbank -> log
author: Adam Ostheidt
date: 2026-11-29
"""

import numpy as np

FS = 16000          # project sampling rate (Hz)
N_FFT = 512         # FFT length (frame is 400 samples, zero-padded up to 512)
N_MELS = 26         # number of triangular Mel filters
F_MIN = 100.0       # lowest Mel filter edge (Hz), matches the band-pass lower edge
F_MAX = 4000.0      # highest Mel filter edge (Hz), matches the band-pass upper edge
LOG_FLOOR = 1e-10   # energies are clipped to this before the log (avoids log(0))


#################################################
### Mel scale
#################################################
def hz_to_mel(f):
    """Mel scale: m = 1127 * ln(1 + f/700)."""
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=float) / 700.0)


def mel_to_hz(m):
    """Inverse Mel scale: f = 700 * (exp(m/1127) - 1)."""
    return 700.0 * (np.exp(np.asarray(m, dtype=float) / 1127.0) - 1.0)


#################################################
### FFT and power spectrum
#################################################
def power_spectrum(frames, n_fft=N_FFT):
    """Power spectrum of each windowed frame.

    frames : (n_frames, frame_len) array (already Hamming-windowed)
    returns: (n_frames, n_fft//2 + 1) array,  P[k] = |X[k]|^2 / n_fft

    np.fft.rfft zero-pads each frame to n_fft samples and returns only the
    non-negative frequencies (k = 0 .. n_fft/2), because a real signal's
    spectrum is mirrored and the negative half carries no new information.
    """
    if frames.shape[1] > n_fft:
        raise ValueError("frame is longer than n_fft; increase N_FFT")
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return (np.abs(spectrum) ** 2) / n_fft


#################################################
### Mel filterbank
#################################################
def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, fs=FS, f_min=F_MIN, f_max=F_MAX):
    """Triangular Mel filterbank, shape (n_mels, n_fft//2 + 1).

    1. Place n_mels + 2 points equally spaced on the Mel scale between f_min and f_max.
    2. Convert them back to Hz.  Filter m is a triangle that rises from point m
       to point m+1 (its peak, height 1) and falls to point m+2.
    3. Evaluate each triangle at the frequency of every FFT bin (k * fs / n_fft).
    Neighbouring triangles overlap, and the spacing widens with frequency.
    """
    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_freqs = np.arange(n_fft // 2 + 1) * fs / n_fft

    fb = np.zeros((n_mels, len(bin_freqs)))
    for m in range(n_mels):
        lo, mid, hi = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (bin_freqs - lo) / (mid - lo)
        falling = (hi - bin_freqs) / (hi - mid)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def mel_energies(power, fb):
    """Energy in each Mel filter: (n_frames, n_bins) @ (n_bins, n_mels) -> (n_frames, n_mels)."""
    return power @ fb.T


#################################################
### Log
#################################################
def log_energies(energies, floor=LOG_FLOOR):
    """Natural log of the filter energies, with a floor so log(0) never happens."""
    return np.log(np.maximum(energies, floor))


#################################################
### Full feature extraction
#################################################
def log_mel_features(frames, fs=FS, n_fft=N_FFT, n_mels=N_MELS,
                     f_min=F_MIN, f_max=F_MAX):
    """Log Mel filterbank energies for a set of windowed frames -> (n_frames, n_mels)."""
    power = power_spectrum(frames, n_fft)
    fb = mel_filterbank(n_mels, n_fft, fs, f_min, f_max)
    return log_energies(mel_energies(power, fb))


def mean_normalize(features):
    """Subtract each feature's mean over the whole word (mean normalization: removes a constant gain or channel effect)."""
    return features - features.mean(axis=0, keepdims=True)
