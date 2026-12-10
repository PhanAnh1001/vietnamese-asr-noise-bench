# Vietnamese ASR noise bench: PhoWhisper-small on VIVOS

## Summary

- **Question:** how much does the word error rate (WER) of
  [`vinai/PhoWhisper-small`](https://huggingface.co/vinai/PhoWhisper-small) rise when synthetic white, pink or
  babble noise is mixed into read Vietnamese speech at 20, 10 and 5 dB SNR?
- **Main result (run of 2026-12-09, 100 VIVOS test sentences, 1013 reference words, CPU):** at 10 dB, WER is
  **7.7 % (white), 7.3 % (pink) and 9.1 % (babble)**; the highest upper bound of the 95 % bootstrap interval is
  11.8 %. Babble at 5 dB is the hardest cell at **17.3 %**. Clean speech gives 6.3 %.

  | Noise | SNR | WER | 95 % CI | Errors / words | ASR seconds |
  |---|---|---:|---|---:|---:|
  | clean | - | 6.3 % | 4.5-8.1 % | 64 / 1013 | 141 |
  | white | 20 dB | 6.5 % | 4.6-8.6 % | 66 / 1013 | 141 |
  | white | 10 dB | 7.7 % | 5.7-10.0 % | 78 / 1013 | 141 |
  | white | 5 dB | 9.9 % | 7.7-12.1 % | 100 / 1013 | 142 |
  | pink | 20 dB | 6.8 % | 4.9-8.8 % | 69 / 1013 | 141 |
  | pink | 10 dB | 7.3 % | 5.4-9.4 % | 74 / 1013 | 143 |
  | pink | 5 dB | 8.4 % | 6.2-10.7 % | 85 / 1013 | 142 |
  | babble | 20 dB | 6.2 % | 4.3-8.1 % | 63 / 1013 | 140 |
  | babble | 10 dB | 9.1 % | 6.7-11.8 % | 92 / 1013 | 144 |
  | babble | 5 dB | 17.3 % | 13.8-20.9 % | 175 / 1013 | 148 |

  Aggregate numbers: [`results/2026-12-09-full.json`](results/2026-12-09-full.json).
- **Reproduction check (2026-12-11):** the pink 10 dB cell was rerun with the code in this repository on the
  same machine type and package versions. It gave 74 / 1013 errors, WER 0.07305, CI 0.05400-0.09444, identical
  to the original run to every printed digit. The selection file hash also matched.
- **Limitations:** 100 sentences, one model size, adult read speech, synthetic noise, no children's voices, one
  run on one machine. See [Limitations](#limitations).
- **Reproduce:** `sh scripts/fetch_vivos.sh data`, install `requirements.txt`, then `run_asr.py select` and
  `run_asr.py run`; about 24 min on 10 CPU threads for all 10 cells. Tests: `python -m unittest discover -s tests`.
- **Planned, no numbers yet:** a voice activity detection (VAD) stage in front of the recogniser, measured on the
  same noise cells.

## Method

1. **Sentence selection.** `run_asr.py select` reads `vivos/test/prompts.txt` and picks 100 sentences spread
   round-robin across speakers with seed `20261209` (`dataset.select_utterances`). Four babble sources come from
   `vivos/train/`: per training speaker not in the test set, the longest sentence; then 4 speakers drawn with the
   same seed. The SHA-256 of the selection file for the published run is
   `33b2c1cb3cb59ffda08c6101b9277dec03e44092c3475aba34bb57aa66802d41`.
2. **Noise and mixing** (`noise.py`, standard library only).
   - White: Gaussian samples. Pink: white noise through Paul Kellet's "economy" 1/f filter. Babble: the four
     sources, each normalised to unit power, looped and summed; each sentence gets a random rotation of each source.
   - Each (sentence index, noise kind) has a seed derived from SHA-256 of the base seed, so noise is fixed per
     sentence and the same across SNR levels.
   - Noise is scaled so that `10*log10(P_speech / P_noise)` equals the target SNR over the whole sentence, then
     added. Audio is resampled to 16 kHz by linear interpolation when needed.
3. **Recognition.** Hugging Face `transformers` ASR pipeline, PhoWhisper-small, decoding forced to
   `language="vi", task="transcribe"`; without this, noisy clips can be detected as another language.
4. **Text normalisation and WER** (`wer.py`): Unicode NFC, lowercase, punctuation and symbols to spaces, collapse
   whitespace; tone marks are kept. WER is word-level edit distance over reference words, pooled over the corpus.
   An empty hypothesis counts every reference word as an error. The first 10 clean sentences are cross-checked with
   [`jiwer`](https://github.com/jitsi/jiwer): difference 0.0 in the published run.
5. **Confidence interval:** 1000 bootstrap resamples of sentences with replacement, percentile 2.5-97.5, fixed seed.

## Related work

- **PhoWhisper** (Le, Nguyen and Nguyen, ICLR 2024 Tiny Papers,
  [OpenReview PDF](https://openreview.net/pdf?id=qsif2awK2L);
  [project README](https://github.com/VinAIResearch/PhoWhisper), opened 2026-12-11) reports PhoWhisper-small WER
  of 6.33 on the full VIVOS test set, 11.08 on Common Voice Vietnamese and 15.93 / 32.96 on VLSP 2020 T1 / T2.
  It reports no noise conditions. Our clean cell (6.3 % on 100 sentences) agrees with the VIVOS figure. The model
  card itself lists no WER numbers.
- **wav2vec2 Vietnamese 250h**
  ([`nguyenvulebinh/wav2vec2-base-vietnamese-250h`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h),
  opened 2026-12-11) reports VIVOS WER 10.77 without and 6.15 with a 4-gram LM; also clean speech only.
- We did not find a published noise-vs-SNR table for Vietnamese ASR in these sources; that gap is what this bench
  fills, at small scale.

## Limitations

- **100 sentences, one run, one machine:** intervals are wide (about +/- 2 points); differences between noise
  kinds at 10 dB overlap.
- **One model:** PhoWhisper-small only; no other sizes or models.
- **Adult read speech, quiet recording:** VIVOS is read speech by adults. VIVOS may be in or close to the
  PhoWhisper training distribution, so absolute numbers may be optimistic.
- **Synthetic noise:** white, pink and babble built from four VIVOS speakers; no real TV, kitchen or street
  recordings, no reverberation, no real microphone.
- **No children's voices:** results must not be read as valid for child speech.
- **Normalisation:** digits and loan words are not normalised (for example "3" vs "ba"), which can inflate WER.

## Reproduce

```sh
sh scripts/fetch_vivos.sh data                 # ~1.5 GB, MD5 checked
python -m venv env && env/bin/pip install -r requirements.txt
env/bin/python run_asr.py select --vivos data/vivos --out selection.json
shasum -a 256 selection.json                   # expect 33b2c1cb...2d41
env/bin/python run_asr.py run --vivos data/vivos --selection selection.json --out runs/full --device cpu
# one cell only, e.g.:  ... run ... --out runs/pink10 --cells pink_10db
# smoke test:           ... run ... --out runs/smoke --limit 5
```

- Output: `runs/<id>/result.json` with per-cell WER, CI, error and word counts, ASR seconds, package versions and
  per-sentence hypotheses. Hypotheses contain VIVOS text, so `runs/` is git-ignored; do not republish them.
- Determinism: the 2026-12-11 rerun of one cell on CPU matched exactly. Other hardware, `mps`/`cuda` or other
  package versions may change results slightly; not tested.
- Unit tests use the standard library only and a fake recogniser:
  `python -I -m unittest discover -s tests -v` (10 tests).

## Third-party data and models

| Item | Source | Version | License | In this repo |
|---|---|---|---|---|
| VIVOS corpus | [Zenodo record 7068130](https://zenodo.org/records/7068130), DOI [10.5281/zenodo.7068130](https://doi.org/10.5281/zenodo.7068130) | 1.0, `vivos.tar.gz`, MD5 `72972a8b14050f3f11ea7c3debabd7af` | CC BY-NC-SA 4.0 (Zenodo page and `COPYING` in the archive) | No. Downloaded by `scripts/fetch_vivos.sh`; only aggregate numbers are published |
| PhoWhisper-small | [`vinai/PhoWhisper-small`](https://huggingface.co/vinai/PhoWhisper-small) | revision `a86b604c346caf7148c37512eafe783a16420adb` | BSD-3-Clause (model card) | No. Downloaded by `transformers` at run time |

Because VIVOS is non-commercial, use these measurements for research only, and do not train commercial models on it.

## License

Code: MIT, see [LICENSE](LICENSE). The aggregate result file is released under the same terms; it contains no
VIVOS audio or text. Third-party data and models keep their own licenses above.
