# features.py
# Feature extraction following the FYP methodology:
# - MFCC + deltas (summary statistics)
# - Pitch stats (pyin / yin fallback)
# - Prosodic & pause features (pause count, avg pause, speech ratio)
# - Spectral statistics (flatness, centroid, bandwidth, rolloff, flux)
# - Bispectral proxy (approximation for bicoherence features)
#
# This implementation follows the report and is ready to be used by train_svm.py and realtime.py
# Reference: FYP report uploaded by user. :contentReference[oaicite:0]{index=0}

import numpy as np
import librosa

# ---- MFCC features ----
def mfcc_features(y, sr, n_mfcc=13):
    """
    Compute MFCCs and return summary statistics (mean & std for MFCC, delta, delta2)
    Returns a 6 * n_mfcc vector: [mean(mfcc), std(mfcc), mean(d1), std(d1), mean(d2), std(d2)]
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)

    feats = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(d1, axis=1),
        np.std(d1, axis=1),
        np.mean(d2, axis=1),
        np.std(d2, axis=1)
    ])
    return feats


# ---- Pitch features ----
def pitch_features(y, sr):
    """
    Estimate pitch using pyin if available, otherwise yin.
    Return: mean, std, max, min of voiced F0 values (4 values)
    """
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=50, fmax=400, sr=sr)
        f0 = np.where(np.isnan(f0), 0.0, f0)
    except Exception:
        # fallback to yin
        f0 = librosa.yin(y, fmin=50, fmax=400, sr=sr)
        f0 = np.where(np.isnan(f0), 0.0, f0)

    voiced = f0[f0 > 0]
    if voiced.size == 0:
        return np.array([0.0, 0.0, 0.0, 0.0])
    return np.array([np.mean(voiced), np.std(voiced), np.max(voiced), np.min(voiced)])


# ---- Prosodic / Pause features ----
def prosody_pause_features(segments, total_duration_s):
    """
    segments: list of (start, end) in seconds (from segmentation)
    total_duration_s: total audio duration in seconds
    Returns:
      [total_dur, speech_dur, num_pauses, avg_pause_len, speech_ratio]
    """
    total = float(total_duration_s)
    if not segments:
        return np.array([total, 0.0, 0, 0.0, 0.0])

    speech_dur = sum([e - s for s, e in segments])
    pauses = []
    for i in range(1, len(segments)):
        pauses.append(max(0.0, segments[i][0] - segments[i-1][1]))
    num_pauses = len(pauses)
    avg_pause = float(np.mean(pauses)) if pauses else 0.0
    speech_ratio = speech_dur / total if total > 0 else 0.0
    return np.array([total, speech_dur, num_pauses, avg_pause, speech_ratio])


# ---- Spectral statistics ----
def spectral_stats(y, sr):
    """
    Compute spectral flatness, centroid, bandwidth, rolloff and spectral flux approximation.
    Returns 5 values.
    """
    S = np.abs(librosa.stft(y))
    flatness = np.mean(librosa.feature.spectral_flatness(S=S))
    centroid = np.mean(librosa.feature.spectral_centroid(S=S, sr=sr))
    bandwidth = np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr))
    flux = np.mean(librosa.onset.onset_strength(y=y, sr=sr))
    return np.array([flatness, centroid, bandwidth, rolloff, flux])


# ---- Bispectral proxy ----
def bispectral_proxy(y, sr, nfft=1024, triplet_count=60):
    """
    Approximate bispectral-like features by computing triple products of spectral magnitudes.
    This is a proxy for bicoherence used in the thesis figures (fast approximation).
    Returns mean, std, max, min of sampled triple-products.
    """
    S = librosa.stft(y, n_fft=nfft)
    mags = np.abs(S)
    freq_bins = mags.shape[0]
    rng = np.random.RandomState(0)
    triplets = rng.randint(0, freq_bins, size=(triplet_count, 3))
    vals = []
    for a, b, c in triplets:
        vals.append(np.mean(mags[a, :] * mags[b, :] * mags[c, :]))
    vals = np.array(vals)
    return np.array([np.mean(vals), np.std(vals), np.max(vals), np.min(vals)])


# ---- Full extraction for a file path (used by training scripts) ----
def extract_all_features(path, sr=22050):
    """
    Given path to wav file, load, preprocess (call preprocess module), segment and compute features.
    Returns a 1D numpy vector with concatenated features.
    """
    import librosa
    from src.preprocess import spectral_subtract, median_filter_time, nlms_like_denoise
    from src.segmentation import segment_zcr_energy, merge_close_segments

    # load
    y, sr = librosa.load(path, sr=sr)

    # preprocess chain (as in the thesis methodology)
    y = spectral_subtract(y, sr)
    y = median_filter_time(y, kernel_size=5)
    y = nlms_like_denoise(y, mu=0.3, filter_len=32)

    # segmentation
    segs = segment_zcr_energy(y, sr)
    segs = merge_close_segments(segs, max_gap=0.1)

    # feature groups
    mfcc_f = mfcc_features(y, sr)
    pitch_f = pitch_features(y, sr)
    pros_f = prosody_pause_features(segs, len(y) / sr)
    spec_f = spectral_stats(y, sr)
    bispec_f = bispectral_proxy(y, sr)

    feat = np.concatenate([mfcc_f, pitch_f, pros_f, spec_f, bispec_f])
    return feat
