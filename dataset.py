"""VIVOS sentence selection by seed and archive checks."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Sequence

SELECTION_SIZE = 100
DEFAULT_SEED = 20261209  # fixed date-like value; any value works, it must just never change.
_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class Utterance:
    utterance_id: str
    speaker: str
    transcript: str


class DatasetError(RuntimeError):
    """Raised to stop early when VIVOS data is missing or corrupted."""


def select_utterances(
    utterances: Sequence[Utterance], size: int = SELECTION_SIZE, seed: int = DEFAULT_SEED,
    excluded_speakers: Sequence[str] = (),
) -> list[Utterance]:
    """Pick `size` utterances spread evenly across speakers (round-robin), deterministic for a seed."""
    rng = random.Random(seed)
    by_speaker: dict[str, list[Utterance]] = {}
    for utt in sorted(utterances, key=lambda u: u.utterance_id):
        if utt.speaker not in excluded_speakers:
            by_speaker.setdefault(utt.speaker, []).append(utt)
    if sum(len(v) for v in by_speaker.values()) < size:
        raise DatasetError(f"only {sum(len(v) for v in by_speaker.values())} utterances, need {size}")
    for pool in by_speaker.values():
        rng.shuffle(pool)
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    chosen: list[Utterance] = []
    for speaker in cycle(speakers):
        if len(chosen) == size:
            break
        if by_speaker[speaker]:
            chosen.append(by_speaker[speaker].pop())
    return sorted(chosen, key=lambda u: u.utterance_id)


def verify_archive(path: Path, expected_sha256: str) -> None:
    """Stop with a clear message if the archive is missing or its SHA256 differs."""
    if not path.is_file():
        raise DatasetError(f"VIVOS archive not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256.lower():
        raise DatasetError(f"SHA256 mismatch for {path}: got {digest.hexdigest()}, expected {expected_sha256}")
