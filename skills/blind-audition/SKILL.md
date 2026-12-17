---
name: blind-audition
description: Use when comparing generated audio takes or models fairly.
version: 1.0.0
author: Argus
license: MIT
metadata:
  hermes:
    tags: [audio, evaluation, media-qa, music]
    related_skills: [media-qa, colab-wsl, songsee]
---
## When to Use
- The owner wants to judge several generated audio takes (different models, seeds or prompts) for a game or video.
- A comparison would be biased if the owner knew which engine produced which take.
- A model-A-vs-model-B soundtrack decision needs a fair, level-matched, repeatable listening set.

Not for: mastering/loudness targets on a single finished track, or A/B of two mixed source recordings that already exist.

# Blind audition for model comparison
Purpose: let the owner judge N generated takes (or N models) without knowing which is which, so the verdict is about the sound, not the label.

1. **Fix the comparison set before rendering.** One brief per music segment. Write the mapping (model, prompt, seed, take) into a manifest file (e.g. Audition.json) next to the audio. Re-renders weeks later must match.
2. **Level-match, keep lossless.** Measure loudness (ffmpeg `ebur128` / `loudnorm print_format=json`) and normalize every take to the same target LUFS as 24-bit/48 kHz stereo FLAC. Loudness differences masquerade as quality differences.
3. **Randomize and rename with a recorded permutation.** Blind names `01..NN`; the mapping lives only in the manifest — not in filenames, not in the HTML, not in the DOM before the reveal gate.
4. **Verify the audio itself, not the pipeline's word.** Decode every file and hash the PCM: all distinct takes unique except intentionally hidden repeat controls, loudness deltas ~0 dB, peak below clipping (≤ −1 dBTP), durations inside the expected window.
5. **Ship a self-contained listening room.** One HTML file with the audio beside it and no network (`default-src 'none'; media-src 'self' file:`). Scoring state persists in localStorage; export scores as JSON.
6. **Reveal only after every take is scored.** The reveal control stays disabled until scoring is complete, then shows which model produced each take.
7. **Verify headlessly, then look at it.** Drive Chrome over CDP (`Runtime.evaluate`): page loads, take count, rating buttons = criteria × 10, reveal disabled, one playback per take (plays counter increments), scored values and reveal mapping correct. Then screenshot desktop + mobile in both themes and check broken controls, overlap, leaked identity, clipping. Probes catch behaviour, screenshots catch layout — run both.
8. **Deliver a verifiable package.** ZIP the player + audio (stored compression; FLAC is already compressed), reopen it and byte-compare every entry plus CRC, then write a run-receipt.json with checks, stand-ins and what stayed unverified.
9. **Release the compute.** Verify artifacts locally *before* stopping the named session; then release the lease and report the balance before/after. Never leave a GPU session running.

## When a model listens instead of the owner

Never infer permission for a paid call, a provider change or audio leaving the approved environment.
- **Say who heard it.** When the owner asks whether you listened yourself, name in one line what received the audio — this conversation, a separate instance, which model. A report never reads as direct listening. If the path supports native audio input, use it; spectra and metrics are not ears.
- **Calibrate before concluding.** A listening model that rates a take poorly has reported its opinion of a prompt, not a fact about the take. Run the same model over a take the owner already approved, in the same session and with the same question, and compare bands; only a difference beyond the control's band is a finding.
- **Ask for reasons you can check.** "Sounds flat" is a lead; a line that overruns its window, a clipped edge, a misheard word and a missing pause are findings.
- **The owner's ear ends the decision.** A score band, however well controlled, ranks takes; it does not pick one.
- **A verdict against the intent is a defect, not a preference.** If a listener reports the new take as bigger, brighter, thinner or more synthetic than the target while the request was the opposite, that is the change failing — report it plainly and do not average it away or crown the closest option.

### Optional independent audio feedback
Only with an approved route, provider, cost and data-transfer scope, use `instrumental-cue/references/audio-model-listen.md`. Confirm actual audio input using a hidden calibration control. Label listener and limitations. A model is not the artist. Do not upload songs as a side effect of comparison.

## If the owner plans to develop the winners
Before releasing compute, preserve model-specific continuation state alongside each lossless master and validate it locally. A seed and a score alone do not ensure recovery of the same performance. For ACE, inspect the saved song state required by retake; for YuE2 retain synthesis replay JSON with semantic tokens and both seeds. Distinguish arrangements made from the actual rendered audio from native model continuations. Audition transitions in context, especially when a rendered ensemble drops out and synthesized parts take over. A matching beat grid and clean waveform do not establish that the instruments or room sound continuous. Measure tempo and downbeat per performance before adding parts; a score tempo is not proof of the recorded timing.

Cross-references: run the GPU-side work under `colab-wsl` (lease, spend ledger, release signal).

## Results after scoring
Use the exported JSON matching the session, or read only that listening room's exact localStorage key read-only when the owner asks for the results. Firefox file origins can have a dedicated `ls/data.sqlite`; inspect its schema first, check compression and string encoding, validate the decoded UTF-16 length. Never use a headless QA profile's scores. Reject incomplete ratings, cross-check the saved permutation against provenance and the actual reveal, and recompute from the frozen weights. Compare paired seeds, brief averages and individual takes separately. Keep the listener's notes with the ranking: an excellent transition can come from a low-ranked full take.

Pitfalls:
- `document.getElementById('x')` returning null in a headless probe usually means the page has not loaded yet, not that the control is missing — await DOMContentLoaded and assert `document.readyState` before probing.
- A desktop preview pane that is not attached to the turn cannot be opened: deliver the file path plus a packaged copy and say the preview was unavailable.
- The owner may be listening on a phone, where a desktop preview pane is useless. Attach the actual audio inline in the chat as `MEDIA:<absolute path>` (lossless FLAC, plus the isolated lead stems) alongside the HTML player, and say which moments to listen for. Do not deliver only a preview-pane link.
- Grading criteria × 10 buttons is the cheapest sanity check that the rating grid rendered whole.
