# segmentation.py
# Voice segmentation using Zero Crossing Rate (ZCR) and short-time energy (RMS)
# This follows the methodology described in the FYP report.

import numpy as np
import librosa

def segment_zcr_energy(y, sr, frame_length=1024, hop_length=512,
                       zcr_thresh=0.1, energy_thresh=0.02,
                       min_segment_duration=0.05):
    """
    Segment audio into voiced segments based on ZCR and RMS energy.
    Returns a list of (start_time, end_time) tuples (seconds).
    Parameters:
      y, sr             : audio signal and sample rate
      frame_length      : frame length for features
      hop_length        : hop length for features
      zcr_thresh        : threshold for zero crossing rate (lower -> voiced)
      energy_thresh     : RMS energy threshold (above -> voiced)
      min_segment_duration: minimum duration (sec) to keep a segment
    """
    # compute frame features (use keyword args to match librosa API)
    zcr = librosa.feature.zero_crossing_rate(y=y,
                                             frame_length=frame_length,
                                             hop_length=hop_length)[0]
    energy = librosa.feature.rms(y=y,
                                 frame_length=frame_length,
                                 hop_length=hop_length)[0]

    # voiced frame mask: low zcr + sufficient energy
    voiced_frames = (zcr < zcr_thresh) & (energy > energy_thresh)

    # frame times
    frames = np.arange(len(voiced_frames))
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

    # convert voiced_frames -> segments
    segments = []
    start = None
    for i, is_voiced in enumerate(voiced_frames):
        t = times[i]
        if is_voiced and start is None:
            start = t
        if (not is_voiced) and (start is not None):
            end = t
            # enforce minimum duration
            if (end - start) >= min_segment_duration:
                segments.append((start, end))
            start = None

    # if ended in voiced region, close it
    if start is not None:
        end = times[-1] if len(times) > 0 else len(y)/sr
        if (end - start) >= min_segment_duration:
            segments.append((start, end))

    return segments


def merge_close_segments(segments, max_gap=0.1):
    """
    Merge segments with small gaps between them.
    `segments` is a list of (start, end) tuples sorted by start.
    `max_gap` is in seconds.
    """
    if not segments:
        return []

    merged = []
    cur_s, cur_e = segments[0]
    for s, e in segments[1:]:
        if s - cur_e <= max_gap:
            # extend current
            cur_e = max(cur_e, e)
        else:
            merged.ap
