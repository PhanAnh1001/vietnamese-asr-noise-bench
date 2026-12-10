# Vietnamese ASR noise bench: VAD and PhoWhisper-small on VIVOS

## Summary

- **Question:** how much does the word error rate (WER) of
  [`vinai/PhoWhisper-small`](https://huggingface.co/vinai/PhoWhisper-small) rise when synthetic white, pink or
  babble noise is mixed into read Vietnamese speech at 20, 10 and 5 dB SNR?
- **Main result (run of 2026-12-11, full VIVOS test set: 760 sentences, 19 speakers, 7722 reference words, CPU):**
  PhoWhisper-small WER is **6.25 % clean, 7.16 % at pink 10 dB and 15.89 % at babble 5 dB**. The 95 % interval
  is a speaker-level (cluster) bootstrap, because sentences of one speaker are correlated; it is 2-3 times wider
  than a sentence-level one. The clean cell agrees with the 6.33 reported by the PhoWhisper authors.

  | Model | Cell | WER | 95 % CI by speaker | 95 % CI by sentence | Errors / words |
  |---|---|---:|---|---|---:|
  | PhoWhisper-small | clean | 6.25 % | 4.49-8.76 % | 5.53-6.96 % | 483 / 7722 |
  | PhoWhisper-small | pink 10 dB | 7.16 % | 5.27-9.58 % | 6.39-7.92 % | 553 / 7722 |
  | PhoWhisper-small | babble 5 dB | 15.89 % | 13.12-19.53 % | 14.68-17.15 % | 1227 / 7722 |
  | wav2vec2-base-vi-250h (check only) | clean | 10.77 % | 8.57-13.72 % | 9.89-11.57 % | 832 / 7722 |
  | wav2vec2-base-vi-250h (check only) | pink 10 dB | 12.47 % | 10.39-15.23 % | 11.55-13.38 % | 963 / 7722 |
  | wav2vec2-base-vi-250h (check only) | babble 5 dB | 25.24 % | 22.29-28.84 % | 23.91-26.61 % | 1949 / 7722 |

  Aggregate numbers: [`results/2026-12-11-fulltest.json`](results/2026-12-11-fulltest.json).
- **wav2vec2 is a scoring check, not a competitor:**
  [`nguyenvulebinh/wav2vec2-base-vietnamese-250h`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h)
  is CC BY-NC 4.0 and was trained with VIVOS, so its VIVOS numbers are in-domain. Its clean 10.77 % equals the
  10.77 "without LM" on its model card (opened 2026-12-11), which shows our text normalisation and WER match the
  published scoring. Both models keep the order clean < pink 10 dB < babble 5 dB.
- **Stable against the 100-sentence run:** all three PhoWhisper-small cells of the full set fall inside the
  intervals of the earlier 100-sentence run below, and the 100-sentence values (6.3 / 7.3 / 17.3 %) fall inside
  the full-set speaker intervals. The babble 5 dB interval (13.1-19.5 %) spans 15 %.
- **Earlier run, 10 cells (2026-12-09, 100 VIVOS test sentences, 1013 reference words, CPU; secondary numbers,
  sentence-level CI):** at 10 dB, WER is **7.7 % (white), 7.3 % (pink) and 9.1 % (babble)**; babble at 5 dB is the
  hardest cell at 17.3 %. Clean speech gives 6.3 %.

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
- **Limitations:** 19 speakers (full set) or 100 sentences (10-cell run), one PhoWhisper size, adult read speech, synthetic noise, no children's voices, one
  run on one machine. See [Limitations](#limitations).
- **Reproduce:** `sh scripts/fetch_vivos.sh data`, install `requirements.txt`, `run_asr.py select`, then
  `run_fulltest.py` for the full set (about 56 min for PhoWhisper-small and 4.5 min for wav2vec2 on 3 CPU threads)
  or `run_asr.py run` for the 10-cell run (about 24 min on 10 CPU threads). Tests: `python -m unittest discover -s tests`.
- **VAD stage (run of 2026-12-10, same 100 sentences, 1 s noise before and 1.5 s after each):** at pink noise 5 dB,
  Silero VAD decides end of speech with p95 latency **0.46 s** and flags **0 %** of a noise-only hour as speech;
  TEN VAD 0.62 s and 0.26 %; WebRTC VAD mode 2 flags **90.5 %**. Under babble every VAD flags 97-99.7 %. Silero
  costs 0.039 CPU-s per audio second, TEN VAD 0.0033. See [VAD under noise](#vad-under-noise).
- **WER after VAD cut (pink 5 dB, PhoWhisper-small):** label cut 10.37 %, Silero 10.37 %, TEN VAD 13.03 %
  (+2.67 points, speaker-level CI +1.17..+4.09), TEN VAD with 300 ms padding 9.58 %. WER does not punish extra noise kept by a
  VAD that is always on (WebRTC 2: 9.48 %), so VAD quality needs the latency and noise-only numbers too. See
  [WER after VAD cut](#wer-after-vad-cut).
- **Intent stage (run of 2026-12-11, Speech-MASSIVE vi-VN validation, 543 sentences, 59 intents, pink noise):**
  intent accuracy after PhoWhisper-small falls from **74.2 % (clean) to 63.9 % (pink 5 dB)** with a fine-tuned
  XLM-R base classifier (drop 10.3 points, speaker-level CI 7.3-13.9) and from 71.8 % to 63.4 % with TF-IDF (8.5
  points, CI 5.1-12.3); ASR alone already costs 12-13 points against gold text. A stronger classifier (XLM-R, +3.3
  points on gold text) does not visibly absorb ASR errors (ASR cost 12.9 vs 12.0 points), but speaker-level
  intervals are about ±6 points wide, so a moderate difference cannot be ruled out. See
  [Intent accuracy under noise](#intent-accuracy-under-noise).
- **Dialect x noise (run of 2026-12-11, ViMD test, 100 speakers per region, one recording each, pink noise):**
  PhoWhisper-small WER North / Central / South is **11.6 / 17.0 / 14.0 %** clean and **23.2 / 28.9 / 23.6 %** at
  pink 5 dB. Noise adds roughly 10–12 WER points to every region; the Central–North gap (~5–6 points) persists under
  noise. We see no widening of the gap, but with 100 speakers per region we cannot rule out widening of up to ~3.6
  points. See [Dialect × noise (ViMD)](#dialect--noise-vimd).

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
5. **Confidence interval:** percentile 2.5-97.5 of corpus WER (total errors / total words) over bootstrap resamples.
   - **By speaker** (`run_asr.bootstrap_ci_by_speaker`, main number of the full set): the 19 test speakers are
     resampled with replacement, 2000 times, seed `20261211`.
   - **By sentence** (`run_asr.bootstrap_ci`): 1000 resamples of sentences, seed `20261209`. It ignores that errors
     of one speaker are correlated, so it is too narrow; the 100-sentence tables use it.
6. **Full set** (`run_fulltest.py`): all 760 test sentences, cells clean, pink 10 dB and babble 5 dB built exactly as
   in `run_asr.py` (same selection file for babble sources, same seeds); both models hear the same audio. Progress
   is checkpointed every 50 sentences and `--resume` continues an interrupted run.

## Related work

- **PhoWhisper** (Le, Nguyen and Nguyen, ICLR 2024 Tiny Papers,
  [OpenReview PDF](https://openreview.net/pdf?id=qsif2awK2L);
  [project README](https://github.com/VinAIResearch/PhoWhisper), opened 2026-12-11) reports PhoWhisper-small WER
  of 6.33 on the full VIVOS test set, 11.08 on Common Voice Vietnamese and 15.93 / 32.96 on VLSP 2020 T1 / T2.
  It reports no noise conditions. Our clean cell (6.25 % on the full test set) agrees with the VIVOS figure. The model
  card itself lists no WER numbers.
- **wav2vec2 Vietnamese 250h**
  ([`nguyenvulebinh/wav2vec2-base-vietnamese-250h`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h),
  opened 2026-12-11) reports VIVOS WER 10.77 without and 6.15 with a 4-gram LM; also clean speech only. Our clean
  cell without LM gives 10.77 % too. The model was trained with VIVOS, so this is an in-domain check.
- We did not find a published noise-vs-SNR table for Vietnamese ASR in these sources; that gap is what this bench
  fills, at small scale.

## Limitations

- **19 speakers, one run per model, one machine:** the full-set speaker intervals are about +/- 2-4 points; the
  10-cell run has only 100 sentences, and differences between noise kinds at 10 dB overlap there.
- **One usable model:** PhoWhisper-small only; wav2vec2-base-vi-250h is a non-commercial, in-domain check.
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
  1000 resamples, seed 20261209, and paired cluster bootstrap over the 19 speakers (whole speakers resampled,
  2000 resamples, seed 20261211; `vad/speaker_ci.py`). The speaker-level interval is the primary one because
  sentences of one speaker share voice and recording. All conditions run interleaved per sentence.

### Results (pink 5 dB, 1013 reference words)

| Cut | WER | Errors | Audio sent to ASR | vs label (points) | 95 % CI, speaker-level (sentence-level) |
|---|---:|---:|---:|---:|---|
| Label (true span) | 10.37 % | 105 | 276 s | - | - |
| Silero | 10.37 % | 105 | 264 s | 0.00 | -1.50 to +1.58 (-1.36 to +1.41) |
| TEN VAD | 13.03 % | 132 | 257 s | +2.67 | +1.17 to +4.09 (+1.10 to +4.39) |
| TEN VAD, 300 ms padding | 9.58 % | 97 | 330 s | -0.79 | -2.14 to +0.46 (-1.98 to +0.38) |
| WebRTC 2, +- 1 s window | 9.48 % | 96 | 457 s | -0.89 | -2.74 to +0.86 (-2.37 to +0.59) |
| WebRTC 2, no window | 10.17 % | 103 | 570 s | -0.20 | -1.82 to +1.32 (-1.60 to +1.35) |

- No cut was empty. Aggregates of both runs: [`results/vad/vad_asr.json`](results/vad/vad_asr.json); speaker-level
  intervals: [`results/vad/vad_asr_speaker_ci.json`](results/vad/vad_asr_speaker_ci.json).
- Speaker-level intervals (19 speakers) are at most 22 % wider than sentence-level ones (TEN's interval is 11 % narrower) and no verdict changes.
  A permutation test suggests why: absolute WER varies strongly between speakers (between-speaker SD 1.66x the
  shuffled baseline), while the paired VAD-minus-label differences do not (0.92-1.18x).

  | Quantity (500 shuffles of sentences across speakers) | Between-speaker SD (points) | Shuffled median | Ratio | p |
  |---|---:|---:|---:|---:|
  | Label-cut WER level | 9.51 | 5.74 | 1.66 | < 0.002 |
  | Silero - label | 3.40 | 2.98 | 1.14 | 0.17 |
  | TEN VAD - label | 3.18 | 3.47 | 0.92 | 0.72 |
  | WebRTC 2 - label | 3.86 | 3.28 | 1.18 | 0.11 |
  | TEN VAD 300 ms - label | 2.95 | 2.50 | 1.18 | 0.09 |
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

## Intent accuracy under noise

### Setup

- **Chain:** spoken command -> pink noise -> PhoWhisper-small -> text intent classifier. Speech:
  [`FBK-MT/Speech-MASSIVE`](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) vi-VN **validation** (the test
  split is gated); up to 10 sentences per intent, seed 20261211, giving 543 sentences over 59 intents. The sample
  is identified only by the SHA-256 of its ID list (`ids_sha256` in the result files).
- **Cells:** gold text (no ASR), clean audio, pink noise at 10 and 5 dB (`noise.pink_noise`, SNR over the whole
  sentence, one seed per sentence). Decoding as in the main bench. WER per cell uses `wer.py`.
- **Classifiers,** both trained on [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) vi-VN train
  (11 514 sentences) and applied to text normalised by `wer.normalize_text`:
  - **TF-IDF:** character 2-5 grams + word 1-2 grams, logistic regression (C = 10).
  - **XLM-R base fine-tuned** (`intent/train_strong.py`): 8 epochs max on Apple MPS, lr 3e-5, batch 32, max length
    64, warm-up 6 %, seed 20261211; the epoch is chosen on a 10 % intent-stratified split held out from train
    (MASSIVE validation is not used because Speech-MASSIVE validation is built from the same sentences). Dev
    accuracy peaked at epoch 6 (87.9 %); training took 2877 s.
- **Statistics:** drops are paired bootstrap differences, 95 % percentile CI. The primary CI resamples whole
  speakers (28 speakers, 2-45 sentences each, 2000 resamples, `paired_bootstrap_diff_by_speaker`); the sentence
  CI (1000 resamples) is kept for comparison only. Sentence-level intervals were too narrow because the 543
  utterances come from only 28 speakers, whose errors correlate within a speaker.
  Criteria fixed before the run: gold-text accuracy >= 80 %; a noise drop "holds" if clean -> pink 5 dB is
  >= 5 points with CI excluding 0; a classifier counts as stronger if it beats TF-IDF on gold text by >= 2 points.
- Both classifiers score the **same ASR transcripts** (the per-cell `transcripts_sha256` values are identical in
  both result files), so differences come from the classifier only.

### Results (543 sentences)

| Classifier | Gold text | Clean | Pink 10 dB | Pink 5 dB | Drop clean -> 5 dB, speaker CI (sentence CI) | ASR cost gold - clean, speaker CI (sentence CI) |
|---|---:|---:|---:|---:|---|---|
| TF-IDF + logistic regression | 83.8 % | 71.8 % | 68.7 % | 63.4 % | 8.5 pt (5.1-12.3) (5.5-11.4) | 12.0 pt (7.2-17.9) (9.2-14.9) |
| XLM-R base fine-tuned | 87.1 % | 74.2 % | 69.6 % | 63.9 % | 10.3 pt (7.3-13.9) (7.4-13.1) | 12.9 pt (7.8-20.0) (9.9-15.7) |

| Cell | ASR WER | Drop clean -> 10 dB, TF-IDF, speaker CI (sentence CI) | Drop clean -> 10 dB, XLM-R, speaker CI (sentence CI) |
|---|---:|---|---|
| clean | 14.9 % | - | - |
| pink 10 dB | 18.6 % | 3.1 pt (0.4-6.2) (0.9-5.3) | 4.6 pt (2.0-7.6) (2.2-7.0) |
| pink 5 dB | 23.5 % | - | - |

- **Conclusion:** at pink 5 dB the two classifiers are within 0.6 points. A stronger classifier (XLM-R, +3.3
  points on gold text) does not visibly absorb ASR errors (ASR cost 12.9 vs 12.0 points), but speaker-level
  intervals are about ±6 points wide, so a moderate difference cannot be ruled out. The noise drop passes the fixed
  criterion with both classifiers under the speaker CI too (verdict `pass_drop_ge_5pt_ci_excludes_0`). Most of the
  loss is already present on clean audio (ASR cost 12-13 points).
- **Reference:** the MASSIVE paper (FitzGerald et al., [arXiv 2204.08582](https://arxiv.org/abs/2204.08582), 04/2022)
  reports XLM-R Full intent accuracy **86.3 +/- 1.2** for vi-VN. It is not directly comparable: that number is on
  the MASSIVE test split with multilingual joint training; ours is one monolingual vi-VN run on 543 Speech-MASSIVE
  validation sentences. It only shows our gold-text baseline is in the expected range.
- Aggregates (accuracy per scenario, all CIs, training log per epoch, package versions):
  [`results/intent/results_tfidf.json`](results/intent/results_tfidf.json) (TF-IDF run, ASR included) and
  [`results/intent/results_xlmr.json`](results/intent/results_xlmr.json) (both classifiers on cached
  transcripts; keys named `week2_*` hold the stronger-classifier rule and verdict);
  [`results/intent/results_speaker_ci.json`](results/intent/results_speaker_ci.json) (speaker and sentence CIs,
  sentences per speaker, verdict under each CI).

### Limitations

- One seed, one training run and one ASR run per cell; seed-to-seed spread is not measured.
- Validation subset (the test split is gated), 543 sentences; scenario-level numbers rest on few sentences.
- Read speech by adults, pink noise only (no babble, no real rooms), no children's voices.
- Clean-audio WER (14.9 %) is much higher than on VIVOS (6.3 %); the reason is not established.

## Dialect × noise (ViMD)

### Setup

- **Question:** does noise widen the WER gap between Vietnamese dialect regions? Speech:
  [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) test split (CC BY-NC-ND 4.0; paper
  [arXiv 2410.03458](https://arxiv.org/abs/2410.03458)), broadcast speech by adults, no children.
- **Sample:** per region (North, Central, South) 100 recordings, each from a different speaker, round-robin over
  provinces, seed 0; clips over 30 s (Whisper's window) excluded. 300 recordings, 1.55 h of clean audio.
- **Cells:** clean, pink noise at 10 and 5 dB (`noise.pink_noise`, one seed per recording, both SNRs share the noise
  waveform). Decoding and scoring as in the main bench.
- **Statistics:** speaker bootstrap within each region, 2000 resamples, paired across cells. The test statistic is
  the difference-in-differences: (Central − North gap in noise) − (same gap when clean). Rules fixed before the run:
  checkpoint = clean Central − North gap >= 3 points; "widens" = delta >= 2 points with CI excluding 0; "equal" =
  |delta| < 1 point; otherwise "unclear".
- Determinism: the first 10 recordings rerun on clean audio gave 10 / 10 identical hypothesis hashes.

### Results (300 recordings, 100 speakers per region)

| Region | Clean | Pink 10 dB | Pink 5 dB | Words |
|---|---:|---:|---:|---:|
| North | 11.6 % (10.3-13.1) | 16.3 % (14.3-18.4) | 23.2 % (20.5-26.0) | 6340 |
| Central | 17.0 % (14.7-19.5) | 22.5 % (19.8-25.6) | 28.9 % (25.7-32.6) | 6224 |
| South | 14.0 % (12.4-15.7) | 17.4 % (15.7-19.3) | 23.6 % (21.4-26.1) | 6444 |

| Gap vs North | Clean gap (95 % CI) | Delta vs clean at 10 dB | Delta vs clean at 5 dB | Verdict 10 / 5 dB |
|---|---|---|---|---|
| Central − North | +5.4 (2.8-8.1) | +0.9 (−1.2…2.9) | +0.4 (−2.9…3.6) | equal / equal |
| South − North | +2.4 (0.3-4.6) | −1.3 (−3.0…0.4) | −2.0 (−4.8…0.8) | unclear / unclear |

- **Conclusion:** Noise adds roughly 10–12 WER points to every region; the Central–North gap (~5–6 points) persists
  under noise. We see no widening of the gap, but with 100 speakers per region we cannot rule out widening of up to
  ~3.6 points. The "equal" rule looks only at the point estimate, not at the CI width; an equivalence-style rule
  (CI inside ±1 point) would need about 4 times as many speakers.
- **Scale:** on the additive scale used by the pre-registered question, pink 5 dB adds 11.6 (North), 11.9 (Central)
  and 9.6 (South) points. On a multiplicative scale WER grows ×2.0 (North), ×1.7 (Central) and ×1.7 (South), so
  "equal" depends on the scale.
- Checkpoint passed (+5.4 ≥ 3). The ViMD paper (Table 7) reports a Central − North gap for PhoWhisper-base of
  9.2 points without fine-tuning (24.15 vs 14.96) and 5.1 points after fine-tuning on ViMD (18.26 vs 13.20), so the
  gap shrinks but does not close with in-domain data; model size and setup differ from this run.
- Aggregates (region × cell WER, CIs, gaps, deltas, verdicts, run info): [`results/dialect/results.json`](results/dialect/results.json).

### Limitations

- Broadcast speech by adults, no children's voices; pink noise only, one seed, one run.
- ViMD clean WER (North 11.6 %) is about twice the VIVOS level (6.25 %); the reason (longer clips, more proper
  names?) is not established, so do not compare levels across the two datasets directly.
- 100 speakers per region: CIs of the deltas are about ±3 points.

## Reproduce

Full test set (main table):

```sh
sh scripts/fetch_vivos.sh data
python -m venv env && env/bin/pip install -r requirements.txt
env/bin/python run_asr.py select --vivos data/vivos --out selection.json   # expect 33b2c1cb...2d41
env/bin/python run_fulltest.py --vivos data/vivos --selection selection.json --out runs/fulltest-pho \
  --models phowhisper-small --threads 3
env/bin/python run_fulltest.py --vivos data/vivos --selection selection.json --out runs/fulltest-w2v \
  --models wav2vec2-base-vi-250h --threads 3
# interrupted? rerun the same command with --resume
```

- Output: `runs/<id>/result.json` with WER, both CIs, error and word counts per model and cell; `progress.jsonl`
  holds per-sentence counts for `--resume`. Keep both under the git-ignored `runs/`.
- The published file merges the two runs and was produced by the lab version of `run_fulltest.py`; the speaker CI
  was computed afterwards from the same per-sentence counts with the same function.

10-cell run on 100 sentences:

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
  `python -I -m unittest discover -s tests -v`.

VAD stage (about 25 min on 2 CPUs for collect, 20 min per `vad_asr.py` run on 2 threads):

```sh
env/bin/python vad/run_vad.py collect --vivos data/vivos --out runs/vad   # writes runs/vad/segments.json.gz
env/bin/python vad/run_vad.py score --segments runs/vad/segments.json.gz --out runs/vad/vad_bench.json
env/bin/python vad/run_vad.py plot --results runs/vad/vad_bench.json --png runs/vad/vad_latency.png
env/bin/python vad/vad_asr.py --vivos data/vivos --segments runs/vad/segments.json.gz --out runs/vad/vad_asr.json
env/bin/python vad/vad_asr.py ... --conditions label ten_vad_pad300 webrtc_mode2_nowin silero_nowin
# speaker-level CI: add --per-sentence runs/vad/per_sentence_<run>.json.gz to both runs above, then
env/bin/python vad/speaker_ci.py --per-sentence runs/vad/per_sentence_*.json.gz --out runs/vad/vad_asr_speaker_ci.json
```

- `segments.json.gz` holds per-sentence segment times; it is regenerated by `collect` and not published.
- The published VAD run used Docker `python:3.11-slim` on 2 CPUs with Linux aarch64 wheels; `vad_asr.py` ran
  natively on macOS with the ASR versions above.

Intent stage (Speech-MASSIVE and MASSIVE parquet files from Hugging Face, no token needed; the published run took
about 36 min for ASR on 3 threads and 48 min for XLM-R fine-tuning on MPS):

```sh
mkdir -p data/intent && cd data/intent
HF=https://huggingface.co/datasets
for i in 0 1; do curl -fL -o sm-val-$i.parquet $HF/FBK-MT/Speech-MASSIVE/resolve/main/vi-VN/validation-0000$i-of-00002.parquet; done
curl -fL -o massive-train.parquet "$HF/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/vi-VN/train/0000.parquet"
cd ../..
env/bin/python intent/intent_bench.py --data data/intent --out runs/intent/results_tfidf.json \
  --transcripts runs/intent/transcripts.json                     # ASR + TF-IDF
env/bin/python intent/train_strong.py --train data/intent/massive-train.parquet --out runs/intent/xlmr
env/bin/python intent/intent_bench.py --data data/intent --out runs/intent/results_xlmr.json \
  --transcripts runs/intent/transcripts.json --classifiers tfidf,xlmr --xlmr-dir runs/intent/xlmr
env/bin/python intent/speaker_ci.py --data data/intent --transcripts runs/intent/transcripts.json \
  --xlmr-dir runs/intent/xlmr --out runs/intent/results_speaker_ci.json \
  --flags-out runs/intent/flags.json                             # speaker-level CI, no new ASR
```

- `transcripts.json` holds per-sentence ASR text of Speech-MASSIVE (CC BY-NC-SA 4.0); keep it under the
  git-ignored `runs/` and do not republish it. The result files hold aggregates and hashes only; `intent_bench.py`
  and `speaker_ci.py` refuse to write a result that contains any sentence text.

Dialect × noise stage (ViMD test parquet files from Hugging Face, no token needed; the published run took about
90 min on 3 CPU threads):

```sh
mkdir -p runs/dialect/data   # put the 14 ViMD `test-*.parquet` files here
sh dialect/run.sh runs/dialect   # select, run (resumable), determinism recheck, aggregate -> runs/dialect/results.json
```

- `selection.json` and `scores.jsonl` hold per-recording IDs and hypotheses of ViMD (CC BY-NC-ND 4.0); keep them
  under the git-ignored `runs/` and do not republish them. Only `results.json` (aggregates) is published.

## Third-party data and models

| Item | Source | Version | License | In this repo |
|---|---|---|---|---|
| VIVOS corpus | [Zenodo record 7068130](https://zenodo.org/records/7068130), DOI [10.5281/zenodo.7068130](https://doi.org/10.5281/zenodo.7068130) | 1.0, `vivos.tar.gz`, MD5 `72972a8b14050f3f11ea7c3debabd7af` | CC BY-NC-SA 4.0 (Zenodo page and `COPYING` in the archive) | No. Downloaded by `scripts/fetch_vivos.sh`; only aggregate numbers are published |
| PhoWhisper-small | [`vinai/PhoWhisper-small`](https://huggingface.co/vinai/PhoWhisper-small) | revision `a86b604c346caf7148c37512eafe783a16420adb` | BSD-3-Clause (model card) | No. Downloaded by `transformers` at run time |
| wav2vec2-base-vi-250h | [`nguyenvulebinh/wav2vec2-base-vietnamese-250h`](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h) | revision not recorded | CC BY-NC 4.0 (model card); trained with VIVOS | No. Downloaded by `transformers`; used only as a scoring check |
| Silero VAD | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | `silero-vad` 6.3 | MIT | No. Installed by pip |
| TEN VAD | [TEN-framework/ten-vad](https://github.com/TEN-framework/ten-vad) | `ten-vad` 1.0.6.10 | Apache 2.0 with additional conditions (no use that competes with Agora's offerings; use limited to your own applications), see its `LICENSE` | No. Installed by pip; check its terms before any product use |
| Speech-MASSIVE vi-VN | [`FBK-MT/Speech-MASSIVE`](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) | validation split | CC BY-NC-SA 4.0 (dataset card) | No. Downloaded at run time; only aggregates and an ID-list hash are published |
| MASSIVE 1.1 vi-VN | [`AmazonScience/massive`](https://huggingface.co/datasets/AmazonScience/massive) | train split | CC BY 4.0 | No. Downloaded at run time |
| XLM-R base | [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) | as downloaded 2026-12-11 | MIT (model card) | No. Downloaded by `transformers`; the fine-tuned checkpoint is not published |
| py-webrtcvad | [`webrtcvad-wheels`](https://pypi.org/project/webrtcvad-wheels/) | 2.0.14.post1 | MIT | No. Installed by pip |
| ViMD | [`nguyendv02/ViMD_Dataset`](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset), [arXiv 2410.03458](https://arxiv.org/abs/2410.03458) | test split | CC BY-NC-ND 4.0 (dataset card) | No. Downloaded by the user; only region × cell aggregates are published |

Because VIVOS, Speech-MASSIVE and ViMD are non-commercial, use these measurements for research only, and do not train commercial models on it.

## License

Code: MIT, see [LICENSE](LICENSE). The aggregate result files are released under the same terms; it contains no
VIVOS, Speech-MASSIVE or ViMD audio or text. Third-party data, models and VAD packages keep their own licenses above.
