"""evaluate.py

purpose: The keyword-detection pipeline (stages 1-7) and its evaluation.
         wav -> load -> preprocess -> frame + Hamming window -> log Mel features
         -> DTW against every template -> smallest distance -> threshold.
         Running this file scores every test recording and suggests a threshold.
author: Adam Ostheidt
date: 2026-11-29
"""

import os
import numpy as np

import wav_functions as wf
import preprocess as pp
import framing
import mfcc
import dtw

ROOT = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(ROOT, "Audio_Files")
TEMPLATE_DIR = os.path.join(AUDIO_DIR, "Templates")        # recordings of the code word
KEYWORD_DIR = os.path.join(AUDIO_DIR, "Input_Audio", "Keyword")   # test recordings of the code word
OTHER_DIR = os.path.join(AUDIO_DIR, "Input_Audio", "Other")       # test recordings of other words

USE_CMN = True      # mean normalization on/off (easy to compare both)
THRESHOLD = 4.8   


#################################################
### Stages 1-5: wav file -> log Mel features
#################################################
def features_from_wav(path, use_cmn=USE_CMN):
    """Run one wav file through load, preprocess, framing and log Mel feature extraction.

    Templates and test input MUST go through exactly this function, so they
    are processed identically.
    """
    x, fs = wf.load_wav(path)
    y = pp.preprocess(x, fs)                 # band-pass, trim silence, normalize
    frames = framing.frame_signal(y, fs)     # 25 ms Hamming-windowed frames, 10 ms hop
    feats = mfcc.log_mel_features(frames, fs=fs)   # (n_frames, 26)
    return mfcc.mean_normalize(feats) if use_cmn else feats


def list_wavs(folder):
    """Sorted list of .wav file paths in a folder."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"folder not found: {folder}")
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".wav"))
    return [os.path.join(folder, n) for n in names]


def load_templates(folder=TEMPLATE_DIR, use_cmn=USE_CMN):
    """Extract features for every template recording -> list of (name, features)."""
    paths = list_wavs(folder)
    if not paths:
        raise FileNotFoundError(f"no .wav files in {folder}")
    return [(os.path.basename(p), features_from_wav(p, use_cmn)) for p in paths]


#################################################
### Stage 6: DTW against the templates
#################################################
def score_all(feats, templates):
    """DTW distance between feats and EVERY template -> list of (template name, distance)."""
    return [(name, dtw.dtw_distance(t_feats, feats)) for name, t_feats in templates]


def score(feats, templates):
    """Smallest DTW distance between feats and any template.

    Returns (distance, name_of_closest_template).
    """
    name, dist = min(score_all(feats, templates), key=lambda t: t[1])
    return dist, name


def leave_one_out(templates):
    """How far is each template from the OTHER templates?

    For every template, take its smallest DTW distance to the remaining
    templates.  This shows how much your own recordings of the code word vary,
    and needs no other-word recordings.  Returns a list of
    (template name, distance, closest other template).
    """
    rows = []
    for i, (name, feats) in enumerate(templates):
        others = [t for j, t in enumerate(templates) if j != i]
        dist, closest = score(feats, others)
        rows.append((name, dist, closest))
    return rows


#################################################
### Stage 7: threshold decision
#################################################
def detect(path, templates, threshold, use_cmn=USE_CMN):
    """Decide whether the code word was spoken in the wav file at `path`.

    Returns (is_keyword, distance, closest_template).  The word is accepted
    when its smallest DTW distance is at or below the threshold.
    """
    dist, name = score(features_from_wav(path, use_cmn), templates)
    return dist <= threshold, dist, name


#################################################
### Evaluation
#################################################
def score_folder(folder, templates, use_cmn=USE_CMN):
    """Score every wav in a folder -> list of (file name, distance, closest template)."""
    rows = []
    for p in list_wavs(folder):
        dist, name = score(features_from_wav(p, use_cmn), templates)
        rows.append((os.path.basename(p), dist, name))
    return rows


def rates(keyword_dists, other_dists, threshold):
    """Accept when distance <= threshold.  Returns (true_accept_rate, true_reject_rate)."""
    tar = float(np.mean(np.asarray(keyword_dists) <= threshold))
    trr = float(np.mean(np.asarray(other_dists) > threshold))
    return tar, trr


def choose_threshold(keyword_dists, other_dists):
    """Pick the threshold with the best balanced accuracy on the test recordings.

    Candidates are the midpoints between neighbouring observed distances.
    Balanced accuracy = (true accept rate + true reject rate) / 2.  If several
    thresholds tie, the middle one is used.
    """
    kw, ot = np.asarray(keyword_dists), np.asarray(other_dists)
    if len(kw) == 0 or len(ot) == 0:
        raise ValueError("need at least one keyword and one other-word recording")
    values = np.unique(np.concatenate([kw, ot]))
    if len(values) < 2:
        return float(values[0])
    candidates = (values[:-1] + values[1:]) / 2
    bal = np.array([np.mean(rates(kw, ot, t)) for t in candidates])
    best = candidates[bal == bal.max()]
    return float(best[len(best) // 2])


def run(use_cmn=USE_CMN, template_dir=TEMPLATE_DIR, keyword_dir=KEYWORD_DIR, other_dir=OTHER_DIR):
    """Score all test recordings and return a dict with everything main.py needs."""
    templates = load_templates(template_dir, use_cmn)
    kw_rows = score_folder(keyword_dir, templates, use_cmn)
    ot_rows = score_folder(other_dir, templates, use_cmn)
    kw = [r[1] for r in kw_rows]
    ot = [r[1] for r in ot_rows]
    threshold = choose_threshold(kw, ot)
    tar, trr = rates(kw, ot, threshold)
    return dict(templates=templates, keyword_rows=kw_rows, other_rows=ot_rows,
                keyword_dists=kw, other_dists=ot, threshold=threshold,
                true_accept_rate=tar, true_reject_rate=trr)


def print_report(res, threshold=None):
    """Print every tested file, then which keywords were missed and which other words
    were wrongly accepted.

    threshold : value to judge with.  Default: THRESHOLD above if you set it,
                otherwise the one suggested from these recordings.
    """
    suggested = threshold is None and THRESHOLD is None
    if threshold is None:
        threshold = THRESHOLD if THRESHOLD is not None else res["threshold"]
    t = threshold
    print(f"{len(res['templates'])} templates loaded\n")
    for title, rows in (("KEYWORD recordings (should be accepted)", res["keyword_rows"]),
                        ("OTHER-WORD recordings (should be rejected)", res["other_rows"])):
        print(title)
        for name, dist, closest in rows:
            print(f"  {name:<28} distance {dist:7.3f}   closest: {closest:<20} "
                  f"{'ACCEPT' if dist <= t else 'reject'}")
        print()

    missed = [name for name, d, _ in res["keyword_rows"] if d > t]
    false_acc = [name for name, d, _ in res["other_rows"] if d <= t]
    n_kw, n_ot = len(res["keyword_rows"]), len(res["other_rows"])
    print(f"Threshold: {t:.3f}" + ("  (suggested from these recordings)" if suggested else ""))
    print(f"  keywords accepted : {n_kw - len(missed)}/{n_kw}")
    print("  MISSED KEYWORDS   : " + (", ".join(missed) if missed else "none"))
    print(f"  others rejected   : {n_ot - len(false_acc)}/{n_ot}")
    print("  FALSE ACCEPTS     : " + (", ".join(false_acc) if false_acc else "none"))
    if suggested:
        print("Note: this threshold was chosen on these same recordings, so the results "
              "are optimistic.")


if __name__ == "__main__":
    print_report(run())
