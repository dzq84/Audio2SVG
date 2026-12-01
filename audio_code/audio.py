"""Audio I/O, BigVGAN-compatible Mel features, and optional waveform synthesis."""
from functools import lru_cache
from math import gcd
from pathlib import Path

import librosa
import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly
import soundfile as sf

from .codec import BANDS, HOP, SAMPLE_RATE

FFT = 1024
VOCODER_REPO = "nvidia/bigvgan_v2_22khz_80band_256x"
VOCODER_REVISION = "633ff708ed5b74903e86ff1298cf4a98e921c513"


def read_pcm16(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        ratio = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // ratio, rate // ratio)
    return np.clip(np.rint(mono * 32768), -32768, 32767).astype(np.int16)


@lru_cache(maxsize=1)
def _features():
    filters = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=FFT, n_mels=BANDS)
    window = np.hanning(FFT + 1)[:-1].astype(np.float32)
    return filters, window


def mel_from_pcm16(pcm):
    if pcm.ndim != 1 or len(pcm) < HOP or len(pcm) % HOP:
        raise ValueError("Supply mono PCM aligned to whole hops.")
    filters, window = _features()
    audio = pcm.astype(np.float32) / 32768
    padding = (FFT - HOP) // 2
    framed = np.lib.stride_tricks.sliding_window_view(np.pad(audio, padding, mode="reflect"), FFT)[::HOP]
    spectrum = rfft(framed * window, axis=-1)
    magnitude = np.sqrt(spectrum.real**2 + spectrum.imag**2 + 1e-9)
    return np.ascontiguousarray(np.log(np.maximum(filters @ magnitude.T, 1e-5)))


def write_wav(path, pcm):
    sf.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")


def load_vocoder(repo, weights, device):
    import sys
    if repo is not None:
        sys.path.insert(0, str(Path(repo).resolve()))
    from bigvgan import BigVGAN
    if weights is None:
        from huggingface_hub import snapshot_download
        weights = snapshot_download(VOCODER_REPO, revision=VOCODER_REVISION,
                                    allow_patterns=["config.json", "bigvgan_generator.pt"])
    model = BigVGAN.from_pretrained(str(weights), use_cuda_kernel=False)
    if (model.h.num_mels, model.h.sampling_rate, model.h.hop_size,
            model.h.n_fft, model.h.win_size, model.h.fmin, model.h.fmax) != (
            BANDS, SAMPLE_RATE, HOP, 1024, 1024, 0, None):
        raise ValueError("Choose BigVGAN v2 22 kHz, 80 Mel bands and 256× upsampling.")
    model.remove_weight_norm()
    return model.to(device).eval()


def vocode(model, mel, samples=None):
    import torch
    device = next(model.parameters()).device
    with torch.inference_mode():
        waveform = model(torch.as_tensor(mel, device=device)[None]).reshape(-1)
    return waveform[:samples].float().cpu().numpy().clip(-1, 1)
