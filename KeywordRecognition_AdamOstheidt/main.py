"""main.py file in the KeywordRecognition system

purpose: Implement all the functions from the different
         stages in system and plot results
author: Adam Ostheidt
date: 2026-11-22
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import wav_functions as wf, preprocess as pp
import framing, mfcc, dtw
import evaluate as ev


# specify the working directory, and where to save files
PROJECT = os.path.dirname(os.path.abspath(__file__))   # the folder this file is in
AUDIO_OUT = os.path.join(PROJECT, "Audio_Files", "Processed_Audio")
PLOT_OUT = os.path.join(PROJECT, "Output")
TEMPLATE_DIR = os.path.join(PROJECT, "Audio_Files", "Templates")
KEYWORD_DIR = os.path.join(PROJECT, "Audio_Files", "Input_Audio", "Keyword")   # recordings of the code word
OTHER_DIR = os.path.join(PROJECT, "Audio_Files", "Input_Audio", "Other")       # recordings of other words

os.makedirs(AUDIO_OUT, exist_ok=True)   # creates the folder(s) if missing
os.makedirs(PLOT_OUT, exist_ok=True)


#################################################
### Plot helpers (used further down)
#################################################
# colours: one series = blue, signed values = blue <-> red around a gray midpoint
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#dc3c3d"])


def style():
    """Clean plot style for the figures below (called after the first stage plot is saved)."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": BASE,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
    })


def plot_frame_fft(frames, fs, path):
    """One frame before and after the Hamming window, and its power spectrum."""
    i = int(np.argmax(np.sum(frames ** 2, axis=1)))          # loudest frame
    windowed = frames[i]
    raw = windowed / pp.hamming(len(windowed))
    t_ms = np.arange(len(windowed)) / fs * 1000
    power = mfcc.power_spectrum(frames[i:i + 1])[0]
    freqs = np.arange(len(power)) * fs / mfcc.N_FFT

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    a.plot(t_ms, raw, color=INK2, lw=1, label="before window")
    a.plot(t_ms, windowed, color=BLUE, lw=1.2, label="after Hamming window")
    a.set(title=f"Frame {i} (25 ms)", xlabel="time (ms)", ylabel="amplitude")
    a.set_ylim(-1.1, 1.5)                     # headroom so the legend does not cover the waveform
    a.legend(frameon=False, loc="upper left", ncol=2)
    b.plot(freqs, 10 * np.log10(power + 1e-12), color=BLUE, lw=1.2)
    b.set(title="Power spectrum of the windowed frame", xlabel="frequency (Hz)", ylabel="power (dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_features(frames, feats, fs, path):
    """Spectrogram, Mel filterbank, log Mel energies and the features DTW uses."""
    hop_s = 0.010
    t_max = len(frames) * hop_s
    power = mfcc.power_spectrum(frames)
    fb = mfcc.mel_filterbank(fs=fs)
    log_mel = mfcc.log_energies(mfcc.mel_energies(power, fb))
    freqs = np.arange(power.shape[1]) * fs / mfcc.N_FFT

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    a, b, c, d = axs.ravel()

    im = a.imshow(10 * np.log10(power.T + 1e-12), origin="lower", aspect="auto", cmap=SEQ,
                  extent=[0, t_max, 0, fs / 2], vmin=-60)
    a.set(title="Spectrogram (windowed FFT, power in dB)", xlabel="time (s)", ylabel="frequency (Hz)")
    a.grid(False)
    fig.colorbar(im, ax=a, label="dB")

    for row in fb:
        b.plot(freqs, row, color=BLUE, lw=1)
    b.set(title=f"Mel filterbank ({fb.shape[0]} triangular filters)", xlabel="frequency (Hz)",
          ylabel="filter gain")

    im = c.imshow(log_mel.T, origin="lower", aspect="auto", cmap=SEQ,
                  extent=[0, t_max, 0.5, fb.shape[0] + 0.5])
    c.set(title="Log Mel energies", xlabel="time (s)", ylabel="Mel filter number")
    c.grid(False)
    fig.colorbar(im, ax=c, label="log energy")

    v = np.max(np.abs(feats))
    im = d.imshow(feats.T, origin="lower", aspect="auto", cmap=DIV, vmin=-v, vmax=v,
                  extent=[0, t_max, 0.5, feats.shape[1] + 0.5])
    d.set(title="DTW features (log Mel" + (", mean-normalised)" if ev.USE_CMN else ")"),
          xlabel="time (s)", ylabel="Mel filter number")
    d.grid(False)
    fig.colorbar(im, ax=d, label="value")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dtw(feats, template_name, template_feats, path):
    """Local distance matrix with the DTW warping path on top."""
    dist, wpath, d, _ = dtw.dtw_align(template_feats, feats)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(d, origin="lower", aspect="auto", cmap=SEQ)
    ys, xs = zip(*wpath)
    ax.plot(xs, ys, color=ORANGE, lw=2, label="warping path")
    ax.set(title=f"DTW alignment, distance {dist:.3f}",
           xlabel="input frame", ylabel=f"template frame ({template_name})")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left")
    fig.colorbar(im, ax=ax, label="frame distance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_template_distances(dists, reference, path):
    """DTW distance from the input to each template, with the template-vs-template range."""
    names = [n.replace(".wav", "") for n, _ in dists]
    values = [d for _, d in dists]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(values)), values, color=BLUE, width=0.6)
    ax.axhline(reference, color=INK2, lw=1.5, ls="--",
               label=f"largest template-vs-template distance ({reference:.2f})")
    ax.set_xticks(range(len(values)), names, rotation=45, ha="right")
    ax.set(ylabel="DTW distance", title="Distance from the input to each template",
           ylim=(0, max(max(values), reference) * 1.3))      # headroom for the legend
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distances(res, threshold, path):
    """Smallest DTW distance of every tested recording, with the threshold."""
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, (label, dists, color) in enumerate((("Code word", res["keyword_dists"], BLUE),
                                               ("Other words", res["other_dists"], ORANGE))):
        ax.scatter(k + rng.uniform(-0.2, 0.2, len(dists)), dists, s=60, color=color,
                   edgecolor="white", linewidth=2, label=f"{label} (n={len(dists)})", zorder=3)
    ax.axhline(threshold, color=INK2, lw=1.5, ls="--", label=f"threshold {threshold:.2f}")
    ax.set_xticks([0, 1], ["Code word", "Other words"])
    ax.set(xlim=(-0.5, 1.5), ylabel="smallest DTW distance to a template",
           title="Tested recordings: accept at or below the threshold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


#################################################
### Stages 1-2: load and preprocess every input recording
#################################################
SAVE_PROCESSED_WAV = True   # also save the final trimmed + normalised audio (what the system analyses)
# Which folders get a stage plot and saved WAV files.
# Add ("Templates", TEMPLATE_DIR) to include the template recordings as well.
GROUPS = [("Keyword", KEYWORD_DIR), ("Other", OTHER_DIR)]


def preprocess_and_save(path, group):
    """Run one recording through stages 1-3, save its stage plot and WAV file(s).

    Saves  Output/Stages/<group>/<name>_stages.png
           Audio_Files/Processed_Audio/<group>/<name>_bandpass.wav
           Audio_Files/Processed_Audio/<group>/<name>_processed.wav   (if SAVE_PROCESSED_WAV)
    Returns (x_norm, fs).
    """
    name = os.path.splitext(os.path.basename(path))[0]
    plot_dir = os.path.join(PLOT_OUT, "Stages", group)
    audio_dir = os.path.join(AUDIO_OUT, group)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)

    # Load a WAV file
    x, fs = wf.load_wav(path)

    # Process the audio signal
    h = pp.design_bandpass(pp.F_LOW, pp.F_HIGH, fs)
    x_bp = pp.filter_fir(x, h)                       # band-pass FIR
    x_trim, start, end = pp.trim_silence(x_bp, fs)   # silence removal
    x_norm = pp.normalize_peak(x_trim)

    # Plot every stage of preprocessing
    stages = [("Loaded x[n]", x), ("Band-pass 100-4000 Hz", x_bp),
              ("Silence trimmed", x_trim), ("Normalised", x_norm)]
    fig, axs = plt.subplots(len(stages), 1, figsize=(10, 10))
    for ax, (stage_name, sig) in zip(axs, stages):
        ax.plot(np.arange(len(sig)) / fs, sig)
        ax.set_title(stage_name)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"{group}: {os.path.basename(path)}")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(plot_dir, f"{name}_stages.png"), dpi=150)
    plt.close(fig)

    wf.save_wav(os.path.join(audio_dir, f"{name}_bandpass.wav"), pp.normalize_peak(x_bp), fs)
    if SAVE_PROCESSED_WAV:
        wf.save_wav(os.path.join(audio_dir, f"{name}_processed.wav"), x_norm, fs)
    return x_norm, fs


# The figures further down use one example: the first recording in the Keyword folder
keyword_files = ev.list_wavs(KEYWORD_DIR)
if not keyword_files:
    raise FileNotFoundError(f"No .wav files in {KEYWORD_DIR}")
INPUT_WAV = keyword_files[0]
print(f"Example recording for the figures below: {os.path.basename(INPUT_WAV)}")

processed = {}
for group, folder in GROUPS:
    for path in ev.list_wavs(folder):
        processed[path] = preprocess_and_save(path, group)

print(f"Saved a stage plot and WAV file for each of the {len(processed)} recordings")
print("Saved audio to:", AUDIO_OUT)
print("Saved plots to:", os.path.join(PLOT_OUT, "Stages"))
x_norm, fs = processed[INPUT_WAV]


#################################################
### Stages 3-4: framing, windowing, log Mel features of the example
#################################################
style()
frames = framing.frame_signal(x_norm, fs)         # 25 ms Hamming-windowed frames, 10 ms hop
# Same processing every template and test recording gets
feats = ev.features_from_wav(INPUT_WAV)
plot_frame_fft(frames, fs, os.path.join(PLOT_OUT, "frame_fft.png"))
plot_features(frames, feats, fs, os.path.join(PLOT_OUT, "features.png"))
print(f"Example: {len(frames)} frames of {frames.shape[1]} samples -> log Mel features {feats.shape}")


#################################################
### Stage 5: DTW of every recording against the templates
#################################################
print("\nScoring all recordings (this takes a moment)...\n")
res = ev.run(template_dir=TEMPLATE_DIR, keyword_dir=KEYWORD_DIR, other_dir=OTHER_DIR)
templates = res["templates"]

# How much do your own recordings of the code word differ from each other?
loo_dists = [d for _, d, _ in ev.leave_one_out(templates)]
print(f"Template vs the other templates: smallest distances range "
      f"{min(loo_dists):.3f} to {max(loo_dists):.3f}, mean {np.mean(loo_dists):.3f}\n")

# DTW alignment and per-template distances for the example recording
dists = ev.score_all(feats, templates)
best_name, best_dist = min(dists, key=lambda t: t[1])
plot_dtw(feats, best_name, dict(templates)[best_name], os.path.join(PLOT_OUT, "dtw_alignment.png"))
plot_template_distances(dists, max(loo_dists), os.path.join(PLOT_OUT, "template_distances.png"))


#################################################
### Stage 6: threshold decision on every tested recording
#################################################
# Uses THRESHOLD from evaluate.py if you have set it, otherwise the suggested one
threshold = ev.THRESHOLD if ev.THRESHOLD is not None else res["threshold"]
ev.print_report(res, threshold if ev.THRESHOLD is not None else None)
plot_distances(res, threshold, os.path.join(PLOT_OUT, "test_distances.png"))
print(f"\nFigures saved in {PLOT_OUT}")
