# Comparing candidate variants against an owner's recording

Use when the owner rejects a rebuild as flat, asks for two or three variants of one section, or asks which of two takes to keep. The work is measurement, not taste: build the variants from what the owner actually hears, then ship a packet they can audition without reading anything.

For the articulation rules (held vs rearticulated center, upper-band attacks per subdivision, odd/even left-minus-right) see `references/stereo-reconstruction.md`; for the guitar printing itself see the `pawmusic-guitar` skill.

## Build variants from one approved base

- Keep the approved mix and every unchanged print hash-identical; only the layer under discussion may differ. Record the hashes before and after.
- Keep the variants' shared material identical, and verify it on decoded samples per layer. Do not infer that the summed mix inherits equality from its parts: compare each layer's PCM and, when the summed mix differs, locate the layer that differs before you describe the variants as "the same except for X".
- Keep variants loudness-matched (same target LUFS, same true-peak ceiling) so the owner compares arrangement, not gain.

## Vary a repeating section without clicks

- Repeat the approved loop with different accent patterns, keeping the wrap continuous: use identical complex waveforms at the wrap and carry the difference into one sustaining layer, so the seam is a musical difference and not a discontinuity.
- Verify each wrap by the maximum sample jump across the boundary (under ~0.016 full scale is a clean seam for a dense mix) and by each pass's level against the first pass (within a few dB). A wrap that only looks fine in a spectrogram can still click.

## Ship an audition packet, not a file

Deliver, for each variant: the full-length master, the changed section alone, the changed instrument alone in mono (so balance and articulation errors cannot hide behind stereo effects), and a before/after file with the owner's original first and the variants in order. Add a spectrogram image of each and the checks receipt.

## Verification details that decide the verdict

- Tail: the final frames of a bounce can be zeroed when the clip ends on the project boundary, and the tail also holds a few LSB of flush-to-zero noise. Assert the last 256 frames are exactly zero and the last 10 ms sits below about -120 dBFS; an exact-zero assertion over a 10 ms window will fail on denormal noise and waste a run.
- Loudness and true peak of the delivered FLAC stream, sample count and bit depth: measure the file you hand over, not the session you think you rendered.
- Loudness range and per-bar levels across the changed section: a variant that trades an attack for a level drift is a different sound.
- Transient alignment: compare the kick's peak position against the synth's high band and the velocity correlation of the two, so a rebuild does not drift from the grid.
- Stereo balance of the rebuilt layer: measure the odd/even left-minus-right difference of the printed take, not of the full mix, and keep it near zero; a 3 dB swing between alternate strokes is audible on speakers even when the master loudness is identical.
- Store the checks receipt (hashes, counts, residuals, settings actually used) next to the delivered files and the render scripts, in the music project, not in the studio repo.
