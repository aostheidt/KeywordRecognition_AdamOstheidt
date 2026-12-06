"""framing.py

purpose: Stage 4 - split a signal into overlapping frames and apply a Hamming window.
author: Adam Ostheidt
date: 2026-11-29
"""

import numpy as np

from preprocess import hamming     # the same Hamming window used by the filter design


def frame_signal(x, fs, frame_ms=25, hop_ms=10):
    """Split x into overlapping frames and apply a Hamming window to each.

    frame_ms : frame length (25 ms = 400 samples at 16 kHz)
    hop_ms   : step between frame starts (10 ms = 160 samples, i.e. 60% overlap)
    Returns an array of shape (n_frames, frame_len); row i is
    x[i*hop : i*hop + frame_len] * hamming(frame_len).
    Signals shorter than one frame are zero-padded to one frame.
    """
    frame = int(fs * frame_ms / 1000)
    hop = int(fs * hop_ms / 1000)
    x = np.asarray(x, dtype=float)
    if len(x) < frame:
        x = np.concatenate([x, np.zeros(frame - len(x))])
    n_frames = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]   # (n_frames, frame)
    return x[idx] * hamming(frame)
