"""wav_functions.py 

purpose: load or save wav file
author: Adam Ostheidt
date: 2026-11-22
"""

import numpy as np
from scipy.io import wavfile      


def load_wav(path):
    """Load a WAV file -> (x[n] float64 in [-1, 1], fs).  Stereo is averaged to mono."""
    fs, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):     # scale ints to [-1, 1)
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
        data = np.clip(data, -1.0, 1.0)
    else:
        data = data.astype(np.float64)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data, fs


def save_wav(path, x, fs):
    """Save float signal in [-1, 1] as 16-bit PCM (useful for storing templates)."""
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
    wavfile.write(path, int(fs), pcm)
