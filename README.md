# Keyword Detection System

A keyword detector for a Linear Physical Systems final project. Given a WAV file containing one spoken word, it decides whether the word is the code word, **start**. The filtering, framing, Mel filterbank and dynamic time warping (DTW) are written by hand in Python. Only the FFT (NumPy) and WAV file reading (SciPy) come from libraries.

## How it works

```
WAV file -> band-pass filter -> trim silence -> normalize -> frames + Hamming window
         -> FFT -> power -> Mel filters -> log -> DTW against 10 templates -> threshold
```

| Stage | File | What it does |
|---|---|---|
| Load / save | `wav_functions.py` | Reads and writes 16 kHz WAV files |
| Preprocess | `preprocess.py` | 401-tap FIR band-pass (100–4000 Hz), silence trimming, peak normalization |
| Framing | `framing.py` | 25 ms frames, 10 ms hop, Hamming window |
| Features | `mfcc.py` | FFT, power spectrum, 26 Mel filters, log, mean normalization |
| Matching | `dtw.py` | DTW distance between two feature sequences |
| Pipeline | `evaluate.py` | Runs everything, scores recordings, suggests a threshold |
| Figures | `main.py` | Saves stage plots, processed audio and the figures below |

The word is **accepted** when its smallest DTW distance to any template is at or below the threshold.

## Reproduce the results

1. Install Python 3 and the packages:
   ```
   pip install numpy scipy matplotlib
   ```
2. Keep the folders next to the code files as they are in this repo:
   ```
   Audio_Files/
     Templates/            10 recordings of the code word
     Input_Audio/Keyword/  test recordings of the code word including Doppler effect code words
     Input_Audio/Other/    test recordings of other words
   ```
3. Print the accept/reject report and a suggested threshold:
   ```
   python evaluate.py
   ```
4. Create all figures and processed audio (saved in `Output/` and `Audio_Files/Processed_Audio/`):
   ```
   python main.py
   ```

To fix the threshold, set `THRESHOLD` at the top of `evaluate.py`. Set `USE_CMN = False` there to turn off mean normalization.
To discover a starting threshold, set `python evaluate.py`  as startup file and run it. However this uses any Doppler audios as well, so the recommended threshold may be too high.

## Results

**Features.** Spectrogram, the Mel filterbank, log Mel energies, and the mean-normalized features that DTW compares.

![Features](KeywordRecognition_AdamOstheidt/Output/features.png)

**DTW.** The orange line is the cheapest way to line up the input with a template. Dark cells are frames that differ a lot.

![DTW alignment](KeywordRecognition_AdamOstheidt/Output/dtw_alignment.png)  
**One input against all ten templates.**

![Template distances](KeywordRecognition_AdamOstheidt/Output/template_distances.png)

**All test recordings.** Points at or below the dashed line are accepted.

![Test distances](KeywordRecognition_AdamOstheidt/Output/test_distances.png)
With the suggested threshold of 4.80, 3 of 5 code-word recordings were accepted and 12 of 13 other words were rejected. The threshold was chosen on these same recordings, so these numbers are optimistic. The test set is small and all recordings are from one speaker.

## Design decisions

- **FIR band-pass, 401 taps:** linear phase, always stable; the 200-sample delay is removed after filtering.
- **100–4000 Hz:** most speech information lies in this range. The Mel filters use the same range.
- **Simple DTW:** Euclidean distance, three equal-weight steps, no slope limits, divided by the combined length of both words.
- **Mean normalization:** subtracting each feature's mean over the word removes constant differences in recording level.
