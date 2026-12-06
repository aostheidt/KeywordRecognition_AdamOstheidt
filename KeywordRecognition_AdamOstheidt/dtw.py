"""dtw.py

purpose: Stage 6 - Dynamic Time Warping between two MFCC sequences.
         Simplest form: Euclidean local distance, three allowed steps
         (diagonal, down, right), no slope or band constraints.
author: Adam Ostheidt
date: 2026-11-29
"""

import numpy as np


def distance_matrix(a, b):
    """d[i, j] = Euclidean distance between frame i of a and frame j of b.

    a : (n, n_coeffs) features of the first word
    b : (m, n_coeffs) features of the second word
    """
    diff = a[:, None, :] - b[None, :, :]          # (n, m, n_coeffs)
    return np.sqrt(np.sum(diff ** 2, axis=2))


def accumulated_cost(d):
    """D[i, j] = d[i, j] + min(D[i-1, j], D[i, j-1], D[i-1, j-1]).

    D[i, j] is the cheapest total cost of any path from (0, 0) to (i, j).
    """
    n, m = d.shape
    D = np.full((n, m), np.inf)
    D[0, 0] = d[0, 0]
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            best = np.inf
            if i > 0:
                best = min(best, D[i - 1, j])
            if j > 0:
                best = min(best, D[i, j - 1])
            if i > 0 and j > 0:
                best = min(best, D[i - 1, j - 1])
            D[i, j] = d[i, j] + best
    return D


def backtrack(D):
    """Follow the cheapest path from (n-1, m-1) back to (0, 0).

    Returns the path as a list of (i, j) pairs from start to end.
    """
    i, j = D.shape[0] - 1, D.shape[1] - 1
    path = [(i, j)]
    while (i, j) != (0, 0):
        options = []
        if i > 0 and j > 0:
            options.append((D[i - 1, j - 1], (i - 1, j - 1)))
        if i > 0:
            options.append((D[i - 1, j], (i - 1, j)))
        if j > 0:
            options.append((D[i, j - 1], (i, j - 1)))
        _, (i, j) = min(options, key=lambda t: t[0])
        path.append((i, j))
    return path[::-1]


def dtw_distance(a, b):
    """DTW distance between two feature sequences.

    The total path cost is divided by (n + m) so that a longer word does not
    automatically score worse than a shorter one.  0 means a perfect match.
    """
    D = accumulated_cost(distance_matrix(a, b))
    return D[-1, -1] / (len(a) + len(b))


def dtw_align(a, b):
    """Same as dtw_distance but also returns what is needed for plotting.

    Returns (distance, path, d, D): the normalised distance, the warping path,
    the local distance matrix and the accumulated cost matrix.
    """
    d = distance_matrix(a, b)
    D = accumulated_cost(d)
    return D[-1, -1] / (len(a) + len(b)), backtrack(D), d, D
