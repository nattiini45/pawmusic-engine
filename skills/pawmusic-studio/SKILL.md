---
name: pawmusic-studio
description: Use when restoring PawMusic or working in its DAW.
version: 1.3.0
author: Argus
license: LicenseRef-Private
metadata:
  hermes:
    tags: [studio, lmms, restore]
    related_skills: [pawmusic-guitar, pawmusic-mix-check]
---
# Restore and operate the Windows rack

## When to Use
For restoring a checkout, checking assets or bouncing an editable session.

Start in the PawMusic checkout. Read README.md and THIRD_PARTY.md. Keep productions, scores, recordings and sample libraries outside version control. The local recovery ZIP normally sits in the sibling `PawMusic-Recovery` directory. Do not copy the installed studio.xml: it records recent projects. The CLI generates an isolated config.

## Bring up a checkout

**Default: portable Windows studio.** Read `STUDIO.md`. On a fresh checkout, confirm private release access and prerequisites, unset `PAWMUSIC_HOME`, run `setup.cmd` from cmd.exe. For the subsequent commands set `P=.venv/Scripts/python.exe` in Git Bash. `"$P" -B Tools/paw.py studio check` checks files; `studio prove` also plays voices, reopens the LMMS bounce against the stem sum and reads the FLAC. Look at `work/studio-proof-*/proof.json`. Do not run legacy archive checks on this profile. Use Amber or Copper with Hearth or Longhall for the portable path, not an implicit Flint or Supermassive substitution. An installed VST3 wins over `.latest`.

### Historical archive route only

1. In Git Bash verify `git status -sb`, the checked-out revision and whether another render is running. Use one heavy job at a time. Set `export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
2. In a fresh checkout use `uv venv --python 3.12.13 .venv` and `uv pip sync --python .venv/Scripts/python.exe requirements.txt`. Set `P=.venv/Scripts/python.exe`. Do not sync the operator's existing environment.
3. Run `"$P" -B Tools/restore.py restore ../PawMusic-Recovery/rack-win64-v1.zip` into an absent `.runtime`. The lock pins the archive, members and file digests. Never delete or overwrite a working rack. `PAWMUSIC_HOME` selects an existing runtime instead. Supermassive is installed separately; `PAWMUSIC_SUPERMASSIVE` selects the exact VST3 file. Never accept terms for the owner.
4. Run `"$P" -B Tools/restore.py check` and `"$P" -B tests/accept.py`. A hash mismatch, missing plugin or failed bounce is a blocker; report the component rather than substituting another instrument. DPF shutdown messages are not proof of signal or live-host compatibility.

## Verify an upgrade before updating the working rack

- Compare both hosts’ PR heads and titles with the checked-out SHA. A matching PR number does not prove that the branch tips or features match. Test the exact commit in a detached worktree with `PAWMUSIC_HOME` pointed at the existing verified runtime. For instruments resolved via `perform.where`, copy each `.latest` pointer and the referenced VST3 bundle to the isolated build directory. Check for skipped live plugin tests and exercise those through the actual CLI.
- Check the workflow's internal sums and the upstream assets independently. A release URL can change bytes without changing the tag. Compare the downloaded SHA-256, release metadata and publisher checksum with the pin; stop on mismatch without extracting or running the asset. Replaying archived audio through FFmpeg tests packaging, not synthesis.
- For a headless DAW export, bounce a linear mix in LMMS, mute one track, render again under the same tag and reopen both exports. Compare active stems and interior waveform against each corresponding render, not just the ZIP member count.

## Build the backing

Run `"$P" -B tests/colours.py` for a short working example of `Tools/palette.py`. Write the event lists in the music project. Use seconds for onset and duration, MIDI numbers for pitch and a positive tempo. Leave headroom for the early hand on doubled chugs and tail space for pads and room decay. Print the dry rhythm section first. Keep `tape` (reverse pickup, repeats and stereo delays) and `bloom` (wet hall) on independent faders. Supply a kick bus to `dynamics` and compare at matched level; don't pump the piano to disguise a gap. Pad every part to the same stereo frame count before combining it with the guitar.

## Reconstruct an existing recording

Separate measurement from rendering. Map the reference on its original clock, including pickups, the partial final bar and each instrument’s entrances. Compare attacks, release gaps, harmonics, stereo position and register by instrument, not just overall energy and key. Confirm an ambiguous sound by finding the first instant the owner names and soloing the active faders. Derive backing harmony independently. When source audio is analysis-only, keep it out of the rendering inputs and the DAW. Preserve the synthesis sources and the selected new prints separately.

Only use a listening model when the specific route, data transfer and any cost are authorized and independently verified. Otherwise rely on listener feedback and label measurement-only inferences.

Separator stems are a measurement aid, not the instrument roster. A stem labelled guitar can carry a flute lead and a stem labelled vocals can carry the bowed strings, because separation assigns by timbre and leaks badly on quiet acoustic mixes. Before writing any part, confirm the roster by listening to the reference directly through an audio-capable model and asking it which instruments it hears, where each enters and which side each sits on; treat that answer as the primary evidence and the stem labels as support. Keep the roster coarse — one line per audible instrument, never one line per separator stem. Maximum granularity hides the obvious part instead of revealing it, and the owner spots a missing instrument instantly. When the direct listen and the stems disagree, the direct listen wins.

A listening model that cannot hear answers from the question. Before asking about the music, send it a probe (three low beeps, a pause, two high beeps, a rising sweep) and count its answer only if it reports that. Ask without naming instruments: a prompt that lists what you expect gets a string pad back. If no audio model can be reached, say so in the report and settle the roster by measurement: every sustained line of the reference must belong to a transcribed note (`compare.py` held list, a pitch followed through time), with what stays unexplained stated in dB.

For a kick that should melt into a pulsing synth, derive the low body from the same contacts and velocities instead of writing another drum groove. Let the synth carry the attack. Vary accents, decay and overtones across phrases without shifting the common clock. Keep room and hall separate and measure rendered onset offsets and relative strengths.

## Make an editable mix

Use `Tools/studio.py play OUTPUT.wav BANK.sfz INPUT.mid` with the pinned interpreter. Use absolute paths. sfizz honors note events; leave time after the last note for decays. Print stereo 48 kHz float layers with the same start, frame count and end padding. `Tools/studio.py project SESSION.mmp TRACKS --bpm BPM` creates an LMMS mixer referencing those WAVs by absolute path. Keep each session and its prints together; regenerate references if moved. `open SESSION.mmp` launches the editor. `bounce SESSION.mmp NEW.wav` must target a new file. LMMS is mixing printed tracks, not hosting the VST3 instruments. Compare the reloaded bounce against the layer sum using pawmusic-mix-check. Use pawmusic-guitar for lead production.

Verify reload by summing aligned prints and comparing to a new session bounce. Use `skills/instrumental-cue/scripts/session_reload_check.py`. Inspect edges even when an explicit edge allowance is justified. Reject a short bounce, unexpected audio after the prints, or a substantial interior residual. A small residual is evidence over the measured interval, not exact equality or validation of the instrument tone.

## Play and build the sample instruments

Cedar (nylon guitar), Willow (flute with three bodies), Walnut (held finger bass) and Maple (bowed sections) are VST3 instruments built in the checkout from recorded notes. `Tools/perform.py list` prints them with parameters and presets; `play NAME INPUT.mid OUTPUT.wav --preset P` prints one; `chain NAME INPUT.wav OUTPUT.wav` runs a print through a chain from `presets/chains` (Hearth, a small room; Longhall, a long hall; both all wet, for returns). From Python use `perform.play(name, messages, seconds, params)` and `perform.chain(name, audio)`.

- The performance lives in the MIDI: channel is the string on Cedar (2-7, channel 10 lands the hand on the body, controller 74 sets the nail per stroke, a note-off is the left hand letting go and stills the ring of the instrument), overlapping notes slur on Willow, controller 11 is the breath or the hand on Willow and Walnut, the wheel bends two semitones. Parameters hold for a whole print.
- `perform.play` renders in blocks of 64 frames because controllers and the wheel reach an instrument once per block. Call an instrument directly only for single notes.
- `Tools/instruments.py build NAME` writes the next free `build/NAME-N`, builds the bank from `plugins/NAME/bank.py` only when that recipe changed, and counts only after `plugins/NAME/probe.py` passes. `perform.where(NAME)` finds the installed instrument or else the last probed build, so a song under work follows the newest voicing. Run `install NAME` only when the voicing is settled: an installed binary wins over later builds.
- For Cedar, Willow, Lark and the other acoustic-set players use `acoustic-v1`: `Tools/samples.py list | pack NAME DEST.zip | restore NAME SRC.zip | check NAME`, with the lock under `locks/`. Record every new source in sources.json and THIRD_PARTY.md with licence, origin and a digest before building on it.
- After any change to an instrument run `tests/instruments.py` (each instrument plays a piece of its own, every note is checked, and the checks are shown to fail on a note that was not played) and `tests/chains.py`. A song keeps its own level tables: recalibrate it after a rebuild before judging a print.
- Before a commit run every `tests/*.py` script, including `accept`, `colours`, `instruments`, `chains` and the producer and workflow suites, and read the diff of every modified file. Use `pawmusic-producer` for the headless DAW. Edits left by another session sit in the tree and look like your own; a half-finished one broke every print through a sample bank and would have been committed as studio work.
- Name the bank a tool means. The sample sets of the built instruments lie beside the rack's own banks (`Guitar/` holds both), so "the first .sfz in the folder" picks another bank as soon as a set is restored.
- For Breaker and Axle use `paw.py sources stage NAME DIR` with an approved local checkout, then `sources check NAME`. Pipit generates tables. Ixox is an optional SFZ, not a VST3. See `workflows/producer-upgrade/README.md` in PawMusic.