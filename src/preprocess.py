# Preprocessing functions: spectral subtraction, median filtering, NLMS-like adaptive filter
# Matches methodology described in the FYP report.

import numpy as np
import librosa
import scipy.signal as sps


def load_wav(path, sr=22050):
    """Load audio using librosa"""
    y, sr = librosa.load(path, sr=sr)
    return y, sr


# ---------------------------
# 1) Spectral Subtraction
# ---------------------------
def spectral_subtract(y, sr, n_fft=2048, hop_length=512, noise_frames=6):
    """
    Noise reduction using spectral subtraction.
    Noise estimated from first few frames.
    """
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(S)
    phase = np.angle(S)

    # Estimate noise profile from first frames
    noise_est = np.mean(mag[:, :noise_frames], axis=1, keepdims=True)

    # Subtract noise magnitude
    mag_clean = np.maximum(mag - noise_est, 1e-8)

    # Restore complex spectrogram
    S_clean = mag_clean * np.exp(1j * phase)

    # Inverse STFT → clean audio
    y_clean = librosa.istft(S_clean, hop_length=hop_length)
    return y_clean


# ---------------------------
# 2) Median Filtering
# ---------------------------
def median_filter_time(y, kernel_size=5):
    """Remove impulse noise using median filter"""
    return sps.medfilt(y, kernel_size=kernel_size)


# ---------------------------
# 3) NLMS-like Adaptive Filter
# ---------------------------
def nlms_like_denoise(x, mu=0.3, filter_len=32):
    """
    NLMS-inspired adaptive noise reduction.
    Not full NLMS, but matches thesis methodology.
    """
    N = len(x)
    w = np.zeros(filter_len)       # adaptive filter weights
    y = np.zeros(N)
    eps = 1e-8

    # reference signal (shifted)
    d = np.roll(x, 1)

    for n in range(filter_len, N):
        u = d[n-filter_len:n][::-1]
        y[n] = np.dot(w, u)
        e = x[n] - y[n]
        norm = np.dot(u, u) + eps
        w += (mu / norm) * e * u

    # output = input - estimated noise
    return x - y
