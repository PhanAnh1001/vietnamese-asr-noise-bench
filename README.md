# Vietnamese ASR noise bench: VAD and PhoWhisper-small on VIVOS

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
- **VAD stage (run of 2026-12-10, same 100 sentences, 1 s noise before and 1.5 s after each):** at pink noise 5 dB,
  Silero VAD decides end of speech with p95 latency **0.46 s** and flags **0 %** of a noise-only hour as speech;
  TEN VAD 0.62 s and 0.26 %; WebRTC VAD mode 2 flags **90.5 %**. Under babble every VAD flags 97-99.7 %. Silero
  costs 0.039 CPU-s per audio second, TEN VAD 0.0033. See [VAD under noise](#vad-under-noise).
- **WER after VAD cut (pink 5 dB, PhoWhisper-small):** label cut 10.37 %, Silero 10.37 %, TEN VAD 13.03 %
  (+2.67 points, CI +1.10..+4.39), TEN VAD with 300 ms padding 9.58 %. WER does not punish extra noise kept by a
  VAD that is always on (WebRTC 2: 9.48 %), so VAD quality needs the latency and noise-only numbers too. See
  [WER after VAD cut](#wer-after-vad-cut).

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

## VAD under noise

### Setup

- **Inputs:** the same 100 VIVOS test sentences and seed. Each sentence gets 1.0 s of noise before and 1.5 s
  after; SNR is measured over the true speech span only. Cells: clean, pink and babble at 20/10/5/0 dB.
- **Ground truth span:** 10 ms frames of the clean recording; speech runs from the first to the last frame within
  30 dB of the loudest frame.
- **VADs** (streaming, package defaults): Silero VAD (`VADIterator`, threshold 0.5, 512-sample steps); WebRTC VAD
  modes 2 and 3 (30 ms frames); TEN VAD (256-sample hop, threshold 0.5). WebRTC and TEN VAD have no end rule, so
  speech ends after 300 ms of non-speech.
- **Scoring (`vad/vad_bench.py`, v2):** segments closer than 300 ms are merged, and a merged segment is only
  decided 300 ms after its last piece. A sentence is missed if merged segments cover < 50 % of it.
  **End-of-speech latency** = decision time minus true end; a sentence still open at clip end counts as
  infinite, so p95 is blank when > 5 % are cut. **Noise-only rate** = share of one hour of the cell's noise
  (the 100 noise tracks looped) flagged as speech.
- **Criteria fixed before the run** at pink 5 dB: miss <= 10 % (Wilson upper bound <= 15 %), latency p95 <= 0.8 s,
  noise-only rate <= 5 %. Silero and TEN VAD pass; WebRTC fails.

### Results

| VAD | Cell | Miss | Latency p50 | Latency p95 | Cut at clip end | Noise-only rate |
|---|---|---:|---:|---:|---:|---:|
| Silero | clean | 0 / 100 | 0.37 s | 0.45 s | 0 | - |
| Silero | pink 5 dB | 0 / 100 | 0.37 s | **0.46 s** | 0 | **0 %** |
| Silero | babble 5 dB | 0 / 100 | - | - | 99 | 97.2 % |
| TEN VAD | clean | 0 / 100 | 0.35 s | 0.46 s | 0 | - |
| TEN VAD | pink 5 dB | 0 / 100 | 0.33 s | **0.62 s** | 0 | **0.26 %** |
| TEN VAD | babble 5 dB | 0 / 100 | - | - | 96 | 99.7 % |
| WebRTC 2 | clean | 0 / 100 | 0.41 s | 0.50 s | 0 | - |
| WebRTC 2 | pink 5 dB | 0 / 100 | - | - | 88 | **90.5 %** |
| WebRTC 2 | babble 5 dB | 0 / 100 | - | - | 97 | 99.7 % |

- **Speed** (CPU seconds per audio second, one thread, Docker on Apple M4 with 2 CPUs): Silero 0.039, TEN VAD
  0.0033, WebRTC 0.00009.
- All cells, WebRTC mode 3, false alarms per hour and Wilson bounds:
  [`results/vad/vad_bench.json`](results/vad/vad_bench.json). Plot: [`results/vad/vad_latency.png`](results/vad/vad_latency.png)
  (axis labels in Vietnamese; `run_vad.py plot` redraws it with English labels).

### Limitations

- One run, 100 sentences, adult read speech, synthetic noise.
- **Babble defeats every VAD:** with other voices in the background, all VADs flag 97-99.7 % of the noise-only
  hour as speech and almost no sentence end is decided before the clip ends. A VAD alone cannot separate the
  target speaker from other talkers.
- The 300 ms merge rule is part of the latency: it adds up to 0.3 s on top of what each VAD reports.

## WER after VAD cut

### Setup

- Pink 5 dB audio rebuilt exactly as in the VAD bench; VAD segments are read from the stored `collect` output,
  not recomputed. Cut: merge gaps < 300 ms, keep the part inside the true span +- 1 s, concatenate.
  Variants: `_pad300` widens each segment by 300 ms on both ends; `_nowin` drops the +- 1 s window.
- PhoWhisper-small, same decoding as above. Difference vs the label cut: paired bootstrap over sentences,
  1000 resamples, seed 20261209. All conditions run interleaved per sentence.

### Results (pink 5 dB, 1013 reference words)

| Cut | WER | Errors | Audio sent to ASR | vs label (points) | 95 % CI |
|---|---:|---:|---:|---:|---|
| Label (true span) | 10.37 % | 105 | 276 s | - | - |
| Silero | 10.37 % | 105 | 264 s | 0.00 | -1.36 to +1.41 |
| TEN VAD | 13.03 % | 132 | 257 s | +2.67 | +1.10 to +4.39 |
| TEN VAD, 300 ms padding | 9.58 % | 97 | 330 s | -0.79 | -1.98 to +0.38 |
| WebRTC 2, +- 1 s window | 9.48 % | 96 | 457 s | -0.89 | -2.37 to +0.59 |
| WebRTC 2, no window | 10.17 % | 103 | 570 s | -0.20 | -1.60 to +1.35 |

- No cut was empty. Aggregates of both runs: [`results/vad/vad_asr.json`](results/vad/vad_asr.json).
- TEN VAD keeps the least audio and loses 2.67 points; 300 ms padding removes the loss, which suggests TEN VAD
  clips sentence edges (inferred from the WER change, not checked per sentence).
- The label baseline (10.37 %) differs from the pink 5 dB cell of the main table (8.4 %) because noise is mixed
  differently (noise padding, SNR over the speech span); do not compare them directly.

### Limitations

- One run, 100 sentences, pink noise only. Decoding is greedy, so a rerun should give the same text (not
  hash-checked).
- **WER does not punish extra noise with pink noise:** WebRTC sends up to 2.07x the label audio and WER does not
  rise. VAD quality must also be judged by latency and noise-only rate. With babble, extra audio is speech and
  WER may punish it; not measured.
- **Padding has a cost:** 300 ms of end padding adds directly to end-of-speech latency (TEN VAD p95 0.62 s
  becomes about 0.92 s, above the 0.8 s criterion). Only one padding value was tried.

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
  `python -I -m unittest discover -s tests -v` (18 tests).

VAD stage (about 25 min on 2 CPUs for collect, 20 min per `vad_asr.py` run on 2 threads):

```sh
env/bin/python vad/run_vad.py collect --vivos data/vivos --out runs/vad   # writes runs/vad/segments.json.gz
env/bin/python vad/run_vad.py score --segments runs/vad/segments.json.gz --out runs/vad/vad_bench.json
env/bin/python vad/run_vad.py plot --results runs/vad/vad_bench.json --png runs/vad/vad_latency.png
env/bin/python vad/vad_asr.py --vivos data/vivos --segments runs/vad/segments.json.gz --out runs/vad/vad_asr.json
env/bin/python vad/vad_asr.py ... --conditions label ten_vad_pad300 webrtc_mode2_nowin silero_nowin
```

- `segments.json.gz` holds per-sentence segment times; it is regenerated by `collect` and not published.
- The published VAD run used Docker `python:3.11-slim` on 2 CPUs with Linux aarch64 wheels; `vad_asr.py` ran
  natively on macOS with the ASR versions above.

## Third-party data and models

| Item | Source | Version | License | In this repo |
|---|---|---|---|---|
| VIVOS corpus | [Zenodo record 7068130](https://zenodo.org/records/7068130), DOI [10.5281/zenodo.7068130](https://doi.org/10.5281/zenodo.7068130) | 1.0, `vivos.tar.gz`, MD5 `72972a8b14050f3f11ea7c3debabd7af` | CC BY-NC-SA 4.0 (Zenodo page and `COPYING` in the archive) | No. Downloaded by `scripts/fetch_vivos.sh`; only aggregate numbers are published |
| PhoWhisper-small | [`vinai/PhoWhisper-small`](https://huggingface.co/vinai/PhoWhisper-small) | revision `a86b604c346caf7148c37512eafe783a16420adb` | BSD-3-Clause (model card) | No. Downloaded by `transformers` at run time |
| Silero VAD | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | `silero-vad` 6.3 | MIT | No. Installed by pip |
| TEN VAD | [TEN-framework/ten-vad](https://github.com/TEN-framework/ten-vad) | `ten-vad` 1.0.6.10 | Apache 2.0 with additional conditions (no use that competes with Agora's offerings; use limited to your own applications), see its `LICENSE` | No. Installed by pip; check its terms before any product use |
| py-webrtcvad | [`webrtcvad-wheels`](https://pypi.org/project/webrtcvad-wheels/) | 2.0.14.post1 | MIT | No. Installed by pip |

Because VIVOS is non-commercial, use these measurements for research only, and do not train commercial models on it.

## License

Code: MIT, see [LICENSE](LICENSE). The aggregate result file is released under the same terms; it contains no
VIVOS audio or text. Third-party data, models and VAD packages keep their own licenses above.
