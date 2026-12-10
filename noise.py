"""Noise generators and SNR mixing for the PhoWhisper noise benchmark.

Signals are plain lists of float samples so the module runs on stdlib only.
"""
from __future__ import annotations

import math
import random
from enum import Enum
from typing import Sequence

SNR_LEVELS_DB: tuple[int, ...] = (20, 10, 5)
# Babble noise mixes this many VIVOS speakers outside the 100 selected sentences.
BABBLE_SPEAKER_COUNT = 4
# Paul Kellet's "economy" pink filter coefficients (b0, b1, b2 poles and gains).
_PINK_POLES: tuple[float, ...] = (0.99765, 0.96300, 0.57000)
_PINK_GAINS: tuple[float, ...] = (0.0990460, 0.2965164, 1.0526913)
_PINK_WHITE_GAIN = 0.1848


class NoiseKind(str, Enum):
    WHITE = "white"
    PINK = "pink"
    BABBLE = "babble"


def signal_power(samples: Sequence[float]) -> float:
    """Mean squared amplitude."""
    if not samples:
        raise ValueError("empty signal")
    return math.fsum(x * x for x in samples) / len(samples)


def white_noise(length: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(length)]


def pink_noise(length: int, seed: int) -> list[float]:
    """Approximate 1/f noise by filtering white noise (Kellet economy filter)."""
    state = [0.0] * len(_PINK_POLES)
    out: list[float] = []
    for white in white_noise(length, seed):
        for i, (pole, gain) in enumerate(zip(_PINK_POLES, _PINK_GAINS)):
            state[i] = pole * state[i] + white * gain
        out.append(sum(state) + white * _PINK_WHITE_GAIN)
    return out


def babble_noise(speakers: Sequence[Sequence[float]], length: int) -> list[float]:
    """Sum speaker signals, each normalised to unit power and looped to `length`."""
    if len(speakers) != BABBLE_SPEAKER_COUNT:
        raise ValueError(f"babble needs {BABBLE_SPEAKER_COUNT} speakers, got {len(speakers)}")
    out = [0.0] * length
    for speech in speakers:
        scale = 1.0 / math.sqrt(signal_power(speech))
        for i in range(length):
            out[i] += speech[i % len(speech)] * scale
    return out


def measure_snr_db(clean: Sequence[float], noise: Sequence[float]) -> float:
    return 10.0 * math.log10(signal_power(clean) / signal_power(noise))


def scale_noise_to_snr(clean: Sequence[float], noise: Sequence[float], snr_db: float) -> list[float]:
    """Scale noise so that 10*log10(P_clean / P_noise) == snr_db."""
    if len(noise) < len(clean):
        raise ValueError("noise shorter than clean signal")
    noise = noise[: len(clean)]
    target_power = signal_power(clean) / (10.0 ** (snr_db / 10.0))
    gain = math.sqrt(target_power / signal_power(noise))
    return [x * gain for x in noise]


def mix_at_snr(clean: Sequence[float], noise: Sequence[float], snr_db: float) -> list[float]:
    scaled = scale_noise_to_snr(clean, noise, snr_db)
    return [c + n for c, n in zip(clean, scaled)]
