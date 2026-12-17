---
name: instrumental-cue
description: Use when producing a full instrumental cue locally.
version: 1.2.0
author: Argus
metadata:
  hermes:
    tags: [music, composition, audio]
    related_skills: [media-qa, blind-audition, songsee]
---
# Local instrumental production
## When to Use
Produce an owner's selected instrumental idea end to end using local synthesis and mixing, without calling a generation API.

## Local Windows rack
Start in the active PawMusic checkout with `pawmusic-studio` and `pawmusic-producer`. Work outside Git on read-only sources. Read `producer-desk` and the session ledger before choosing a treatment.

## Electric leads
- If the SG attack reads as plucky, test the duration and release, then a different stroke. Preserve a clear entrance before turning up sustain.
- If Copper reads as synthetic strings, do not automatically carry over its voicing, smooth level or frequent slides to a replacement.
- DPF VST3 can map full-up pitch wheel to a high byte of 128. Clamp the combined raw value to 16383 before centering, not each byte with `&127` (which turns full up to full down). Verify at both endpoints. In Karoryfer Emilyguitar basic SFZ omitted pitch_keycenter on C4 means 60; check the sample name.
- Check the current plugin source, probe and `Tools/perform.py`. Keep a clean DI performance for matched bypass.
- Copper uses host parameters and note overlap for legato. Load the inner .vst3 in Pedalboard. DPF exposes thousands of MIDI controls: filter names before printing, allow enough time for multiple cold loads and check rendered audio separately from lifecycle warnings. Do not treat successful offline rendering as live DAW validation.

## Parallel lead reverb
- Take the wet feed from one deliberate point, pre- or post-amp. Keep the direct lead out of the return. Check isolation, delay and the full tail. Account for the attached plug-in licence and host availability.
- To test an approved audition section inside a full arrangement, compare corresponding decoded frames away from audition fades. Fit one scalar gain to the stereo pair and report the residual relative to the full mix. This detects timing or balance changes that a loudness match misses. Check unaltered openings separately by exact PCM equality.
- Include silent padding after ringing tails in both LMMS source prints and session length. A bounce can zero the last 256 frames when the clip ends on the project boundary. Do not waive the reconstruction check.

## Hybrid production
- For an overlapping transition, start the arriving countertheme while the outgoing lead is still playing. Carry a shared tone through the release with bowed strings, then let the answering phrase take over. Don't route accompaniment through a lead-only effect. A continuous waveform can still sound like silence: inspect 250 ms levels on the master and individual tracks around each handoff, not only a whole-song silence detector. Print pickups separately and check decoded PCM outside the edit windows. Compare equal-length excerpts on the same gain.
- When the reference is deliberately electronic, preserve its rhythmic accents and digital timbres as composition choices. Compare the same refrain at equal loudness with different leads; use a transformed fragment of the piano itself as a rhythmic synth layer rather than swapping complete arrangements.
- The local PawMusic Electric bank has FreePats FSBS direct bridge samples (CC0). For independent double tracks, choose separate round robins and vary pick timing before distortion. Read SFZ groups with either pitch_keycenter or key. Check Pedalboard parameter ranges before rendering: Dragonfly Hall low_cut_hz tops out at 200 Hz in this rack.

- For a subtle handoff from an approved piano print, isolate the upper line by rendering the original MIDI with and without that line through the original sampler and preprocessing. Fit the original gain envelope and check residual before subtracting. Keep left hand and printed effects. First trade the sustained energy, then the attacks. When revoicing an owner's separated guitar, check harmonic leakage and pitch drift across the held notes; keep unrelated phrases out. Compare the rising lead against the sum of rhythm guitars, not just master loudness. Verify untouched passages by decoded sample equality.

## Workflow
- Read the owner’s musical brief and last audition notes. When the owner picks an original passage, recover its actual note rows and articulations; identify the part they mean before extending it. Keep the prior mix intact and work in a new version folder.
- Treat separator labels as clues, not an instrument roster. Only use an authorized, proven audio route for an additional opinion. See `references/audio-model-listen.md`; report uncertainty rather than inventing a listener.
- Before sourcing an instrument, check the local banks and their licences in `references/sample-banks.md`. Most are CC0, but the Ixox Flute is CC BY 4.0 and needs attribution in any delivery that uses it.
- Check aligned dry and wet prints against a fresh bounce using `scripts/session_reload_check.py`. Edges are included by default. Allow an edge exception only when explained and inspected; check any extra tail.
- When the owner says a rebuild "just holds the notes", treat it as an articulation-density problem: count the reference's strokes per subdivision and measure its sustain into each next strike. Re-pick the center without forced gaps when the string keeps ringing. Use note-offs at actual releases, not automatically between strikes. Check rendered onsets, mono sustain and odd/even stereo balance; see pawmusic-guitar. See `references/variant-comparison.md` for how to build and ship competing variants.
- Treat a shared beat grid as timing, not sonic continuity. An exposed handoff between a full stereo recording and a synthesized passage can sound like a different record even when the keys and chords match. Keep a recurring foreground instrument and space through the change, and develop counterlines or revoice the theme instead of splicing different ensembles together.
- For a local synth session, use seeded note variations, natural decays, dynamics and small timing offsets. Automate front, middle and distant parts separately. Print the room return alone: compare its level against the featured part, not just against the entire mix, to catch a washed-out lead. Keep low bass mostly out of the return. Check on a mono sum too.
- For perfectly reconstructable parts print nonlinear processing on individual buses, then apply the same linked master gain envelope to all of them. Sum the exported lossless parts and compare against decoded master PCM. Keep original render source, performance events, tempo/cue map, versioned output and technical receipt.
- Measure actual final FLAC stream, sample count, loudness, true peak, edge, section level changes and internal gaps; inspect a whole-track spectrogram and re-run after each change. These do not replace listening. Clearly distinguish synthetic instruments from recordings, and technical verification from owner approval.
- For a faithful rebuild of an existing recording, follow `references/reconstruction-measurement.md`: calibrate every measure first, read each player where it is alone, and know which differences cannot be matched.
- Run a print→measure→package pass all the way to the audition packet. The owner's ear on the audition is the only gate; a long render is not a reason to stop and ask whether to continue, and "here is where it got to" is not a result. Before calling a check missing, read the job's exit code and final log: a pass that is still running has not failed.
- Change one thing per pass and re-measure against the same reference and the same bars: an instrument rebuild changes every note it plays, so two passes with different voicings are two candidates, not a before/after. Re-level a song after a rebuild before judging its print.
- Measure a print against the record on the record's clock and then read what each file holds that the other lets go, in both directions. Numbers rank candidates; the held list and the attacks decide the voicing. See `references/variant-comparison.md`.
