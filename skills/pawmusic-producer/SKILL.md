---
name: pawmusic-producer
description: Use when directing a song end-to-end with PawMusic's headless DAW, surgical MIDI tools, track locks, and persistent Colab GPU worker.
version: 1.0.0
author: Argus
license: LicenseRef-Private
metadata:
  hermes:
    tags: [producer, midi, daw, colab, stems]
    related_skills: [pawmusic-studio, pawmusic-guitar, pawmusic-mix-check]
---
# Headless Producer DAW & Colab GPU Workflow

## When to Use
When turning unstructured human intent (a feeling, prompt, or hummed audio) into a Git-versioned game-music cue using PawMusic's headless DAW (`Tools/daw.py`), surgical MIDI tools (`Tools/midi_ops.py`), and persistent Colab GPU worker (`colab/pawmusic_worker.ipynb`).

Always invoke tools via `.venv/Scripts/python.exe -B Tools/paw.py <group> <cmd> ...`.

## Core Rules

Remote work is optional. Only start a worker with explicit approval for that engine, licence, account, transfer and spend cap. Never send songs or credentials by default. Check the actual engine runtime; adapter registration is not a working engine. Verify shutdown independently and treat a failed stop as unresolved.

1. **Songs live outside the studio checkout:** `paw project init` refuses any path inside the PawMusic repository. Keep all `.mid`, `.wav`, `.flac`, `song.json`, and `memory.md` files in the external song directory.
2. **Respect track locks:** Before editing a `.mid` or re-running `remote lego` / `repaint` on an existing track, check `paw project status SONG_DIR`. Locked tracks carry a cryptographic SHA-256 over both track settings and source bytes; never modify or bypass a lock without owner approval.
3. **Commercial license discipline (game music):** The Colab worker enforces `--policy commercial` by default, allowing MIT / Apache-2.0 models (`acestep-1.5-xl-base`, `acestep-1.5-base`, `basic-pitch`, `moonbeam`, `notagen`) and rejecting conditional (`ace-music-v1-flash`, `stable-audio-open`) or non-commercial (`yue2-3b`, CC BY-NC 4.0) models unless explicitly opted in.
4. **Never waste Colab credits — hold & stop explicitly:** Boot the GPU headlessly via `paw remote start --session pawmusic --gpu auto` (uses `google-colab-cli`, no browser UI needed after one-time `colab` OAuth). The worker holds the GPU warm across iterations until you run `paw remote stop --session pawmusic` (which flushes weights, stops the worker, and runs `colab stop`). Tell the owner whenever a remote session is still running.

## End-to-End Loop
1. **Initialize & capture intent:**
   - `paw project init ../Songs/BossTheme --name "Boss Theme" --bpm 132 --key Dm --bars 16`
   - Record or import a hummed idea: `paw ingest import-audio SONG_DIR hum.mp3 --name hum1 --mono`
   - Convert hum to editable MIDI locally (`paw ingest hum-to-midi SONG_DIR/takes/hum1.wav SONG_DIR/midi/lead.mid --bpm 132 --quantize 0.25`) or via Colab Basic Pitch (`paw remote transcribe SONG_DIR SONG_DIR/takes/hum1.wav --track lead`).
2. **Compose & edit MIDIs directly:**
   - Draft or edit structured notes (`paw midi from-json`, `abc-to-midi`, `transpose`, `slice`, `rearrange`, `split`, `merge`, `quantize`, `humanize`).
   - Always run `paw midi inspect` and `paw midi validate --instrument ...` before rendering.
   - Register tracks with `paw project add-track` using built-in DSP synths (`pluck`, `pad`, `sub_bass`, `kit`, `saw`, `triangle`, `square`, `sine`), PawMusic VST3s (`--paw Cedar --preset Fireside`), SFZs (`--sfz`), or custom VST3s (`--vst3`).
3. **Bounce & branch:**
   - `paw daw render SONG_DIR --tag v1` renders stems + parallel returns + 24-bit FLAC master + `render_receipt.json` (with content-addressed `.paw_cache/` reuse).
   - Snapshot approved milestones (`paw project snapshot SONG_DIR -m "..."`), lock tracks you want frozen (`paw project lock SONG_DIR lead`), and create branches (`paw project branch SONG_DIR alt-bridge`) to audition arrangement ideas safely.
4. **Layer direct isolated stems (`ACE-Step 1.5` `lego` + `repaint`):**
   - Start or check remote worker: `paw remote start --session pawmusic --gpu auto` (or `paw remote status`, reading `work/worker_state.json`).
   - Add an isolated instrument stem directly locked to the mix (no Demucs needed):
     `paw remote lego SONG_DIR --track live_drums --instrument drums --prompt "tight acoustic rock drums, dry room" --engine acestep-1.5-xl-base`
   - Fix a short span cleanly:
     `paw remote repaint SONG_DIR --track live_drums --start-s 12.0 --end-s 18.0 --prompt "energetic tom fill into crash"`
5. **Verify & close:**
   - Re-render `paw daw render SONG_DIR --tag final` and inspect `render_receipt.json` (loudness LUFS, true peak, null residual, end-pad 256 frames, loop seam if `loop.enabled`).
   - Use `paw compare` against references when matching a cue.
   - Stop Colab billing when done: `paw remote stop --session pawmusic`.

## Direct the players before editing

Start with `producer-desk` and `audio-lifecycle`. `paw desk` records evidence, not permission.

- For legacy Cedar performances, inspect `hanging_notes` before importing. A player may intentionally re-strike the same channel and pitch several times before lifting once. `midi_ops.read_midi` pairs offs FIFO and gives unmatched strokes a quarter-beat duration, which can mute the whole key early. In a separate unlocked copy, give every such re-strike a matching off at the *same original lift tick*, not at the next attack. Only do this for a verified shared lift; investigate keys with no lift separately. Preserve CC74, channels and attack ticks. Validate and measure the ringing notes across the change. Leave the source untouched.
- When a lead has different placement by frequency, render the MIDI in a dedicated player session, split the fresh print into complementary bands and pan those before sending it to the mix as a stereo stem. Keep the player MIDI and settings alongside the main session; a DAWproject stem alone does not include that player’s MIDI. Check both sessions’ track locks.
- On a continuation such as “one more go,” recover the owner's intended audible change and the conclusion immediately preceding the go-ahead. Do this before selecting tools or copying the last session. Carry forward the diagnosis, not the last technique. Separate what the owner said, what you concluded and any remaining uncertainty.
- Before rendering, complete this check in the work notes: “We attributed ___ to ___. This pass changes ___, keeps ___ fixed, and will fail if ___ still sounds ___.” Name the actual signal path or performance change. If the suspected cause stays fixed, reject the plan. A measurable symptom is not a replacement goal. If new evidence conflicts with the diagnosis, name it rather than silently changing direction.
- Match the intervention to the diagnosis. For source identity, compare genuinely different recordings or sound generation on the same dry phrase, then in context. For ambience, compare identical dry prints with different sends. For phrasing, test the performance. For a production-wide rejection, reassess the arrangement, instruments, level and post together before offering alternatives. A different preset or louder bounce cannot establish that the production changed.
- For intimate piano/electronic scores, make the expressive piano and the digital part carry the music together. Map each generated take’s own tempo, voicings, rests, bass rhythm, largest entrance and answering phrase before scoring. Preserve what distinguishes the songs; do not impose one backing on every take just because the theme is shared. Keep reference recordings out of the players.
- Choose an approved production for the acoustic phrasing and another for the electronic pulse if needed. Write the digital voice as a pitched response to the piano, with intentional accents, releases and movement rather than a click under the keys. For contrasting voices, try a layered ringing synth versus slices of the **new** keyboard performance retriggered through a phase-modulated tone. Keep the notes and accent clock constant within that pair; neither recipe is an owner-approved preset.
- Audition a phrase that crosses the actual entrance, handoff and answer, with the intended bass, drums, spatial returns, automation and mastering in place. Do not send an isolated intro as evidence of the full production. Check the mix against approved passages with `pawmusic-mix-check`. Lead with playable music and cue the decisive moment; make stems and scoring optional for the listener. If the pitch or voicing still diverges, say where instead of describing the rebuild as faithful.
- When the diagnosis says the recorded body itself is wrong, the fix is a different body, not a filter on the old bank: build a new sample bank in a new plugin body, disjoint from the prior bank by content hash, with its own preset. Hold the performance, the backing and the sends fixed so the lead is the only variable, and let the owner judge it by ear in a room that offers the reference, the replaced version, each new body mixed and their isolated dry leads, all level-matched. A listener who calls the new body bigger, emptier or more synthetic than the one it replaced has found a defect in the change: report it as such and do not name a winner. See `references/instrument-bodies.md`.
- A new plugin body is proven only where it was exercised: reopen the session offline, compare the render with the expected linear mix and check that the body parameters survived the reload. Shipping the standalone package next to the audition does not prove playback in an external host — say that is unverified until the owner runs it.
- For sample-backed source comparisons, verify the selected zones against the previous bank by raw recording hash. Directory, preset and plugin names do not prove a source change. Test the actual slur entry offset, a bend after the join and a long sustain on both bodies: a pitch estimate over the whole note can hide a register break. Match levels with a single trim per player before the blind comparison; check the dry lead and the unchanged backing separately.
- Report who heard what. Separate same-model audio calls are listening reports, not direct listening in this conversation. Distinguish old versus new from A versus B. If the listener cannot distinguish the options, say so; better measurements do not justify recommending a winner or claiming the requested audible change.
- When an updated Hermes shell injects an incompatible NumPy into the studio venv, clear PYTHONPATH for the production process and its children; isolated mode alone can suppress sibling imports.
