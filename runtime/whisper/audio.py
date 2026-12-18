"""Audio I/O + log-mel features for Whisper, numpy only (no torch, no librosa).

`log_mel` reproduces transformers' WhisperFeatureExtractor (`_torch_extract_fbank_features`):
pad/trim to 30 s at 16 kHz, periodic Hann window, reflect-padded STFT (n_fft 400,
hop 160), power spectrum, Slaney-normalised 80-band mel filterbank, log10 with a
1e-10 floor, dynamic-range clip at max-8, then (x + 4) / 4.  It is checked against
the transformers extractor to <=1e-5 in tests/test_whisper.py.
"""
from __future__ import annotations

import wave

import numpy as np

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
CHUNK = 30 * SR          # 480000 samples


def load_wav(path: str):
    """Returns (float32 mono samples in [-1, 1], sample rate).

    Plain PCM WAV goes through the stdlib `wave` module; anything else (FLAC, ...)
    falls back to soundfile when it happens to be installed."""
    try:
        with wave.open(path, "rb") as w:
            nch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
        if width == 2:
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 4:
            x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            x = v.astype(np.float32) / float(1 << 23)
        else:
            raise ValueError("unsupported WAV sample width %d" % width)
    except (wave.Error, ValueError):
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        nch = 1 if x.ndim == 1 else x.shape[1]
        x = x.reshape(-1) if nch == 1 else x.mean(axis=1)
        return np.asarray(x, dtype=np.float32), int(sr)
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return np.asarray(x, dtype=np.float32), int(sr)


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Band-limited resampling via the frequency domain (ideal low-pass + FFT).

    One rfft/irfft pair: downsampling keeps the lowest n_out/2 bins, upsampling
    zero-pads, and the inverse transform is scaled by n_out/n_in.  This is the
    same ideal-interpolation kernel sinc resamplers use, without the polyphase
    tap count, and runs in ~50 ms for a 30 s clip."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n_in = len(x)
    n_out = int(round(n_in * sr_out / sr_in))
    X = np.fft.rfft(x)
    if n_out >= n_in:
        Y = np.zeros(n_out // 2 + 1, dtype=np.complex128)
        k = len(X)
        Y[:k] = X
    else:
        Y = X[: n_out // 2 + 1].copy()
    y = np.fft.irfft(Y, n_out) * (n_out / n_in)
    return y.astype(np.float32)


def _hz_to_slaney_mel(f):
    """librosa's Slaney mel scale: linear to 1 kHz (3*m/200), log above it."""
    f = np.asarray(f, dtype=np.float64)
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) * (27.0 / np.log(6.4)),
                    3.0 * f / 200.0)


def _slaney_mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), 200.0 * m / 3.0)


def _mel_filterbank(n_fft: int = N_FFT, n_mels: int = N_MELS, sr: int = SR,
                    fmin: float = 0.0, fmax: float = 8000.0) -> np.ndarray:
    """80-band Slaney filterbank, identical to transformers' mel_filter_bank(norm="slaney")."""
    n_bins = 1 + n_fft // 2
    fftfreqs = np.linspace(0.0, sr // 2, n_bins, dtype=np.float64)
    mels = np.linspace(_hz_to_slaney_mel(fmin), _hz_to_slaney_mel(fmax), n_mels + 2)
    freqs = _slaney_mel_to_hz(mels)
    diff = np.diff(freqs)
    slopes = freqs[None, :] - fftfreqs[:, None]                  # (n_bins, n_mels+2)
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= (2.0 / (freqs[2:] - freqs[:-2]))[None, :]              # slaney area norm
    return fb.copy()                                             # (n_bins, n_mels)


_MEL_FB = _mel_filterbank()


def log_mel(x: np.ndarray) -> np.ndarray:
    """16 kHz mono float32 waveform -> (80, 3000) float32 log-mel features."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x) < CHUNK:
        x = np.pad(x, (0, CHUNK - len(x)))
    else:
        x = x[:CHUNK]
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)        # periodic Hann
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + len(x) // HOP                              # 3001
    idx = np.arange(n_frames)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = xp[idx] * win
    spec = np.fft.rfft(frames, axis=1)                         # (3001, 201)
    power = (spec.real ** 2 + spec.imag ** 2)[:-1].astype(np.float32)   # (3000, 201)
    mel = power @ _MEL_FB.astype(np.float32)                   # (3000, 80)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec.T.astype(np.float32))  # (80, 3000)


def save_wav(path: str, x: np.ndarray, sr: int = SR) -> None:
    """16-bit PCM mono WAV."""
    x = np.clip(np.asarray(x, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
