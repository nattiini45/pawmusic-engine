# Producer upgrade

**Start with the song.** Before spending time on a full arrangement, write one sentence: *At this moment the listener should notice ___; keep ___ fixed; remove ___; if ___ still happens, stop and investigate ___.* The [session card](../../skills/producer-desk/references/Session-Card.md) fits on a desk. The [field guide](../../skills/producer-desk/references/Producer-Field-Guide.md) gives the cases, sources and counterexamples.

## Pick the right question

| Problem | First comparison | What would change the decision? |
| --- | --- | --- |
| The part sounds typed | One attack, a connection and a release. Same tempo and notes. | If only the processed version fails, keep the player and inspect the path. |
| The solo works, the mix fails | Fixed DI → amp/cab → rhythm → rest of band → returns → master. Match listening level. | Bypass dynamics before accusing another player. With identical pre-roll, cut new send in one pass and mute the existing return in another. |
| The pulse is vivid but masks the tune | Map the motif's owner and the last accent before the change. Remove the competing answer, not the entire scene. | If an isolated diagnostic is convincing, it still has to work with the setup and return. |
| The ending is bigger but the song feels smaller | Compare all arrivals and the quiet bar after each. Preserve local contrast with one gain per comparison. | Undo limiting if attacks or the shape of the return disappear. A platform loudness setting is not a musical goal. |

Case notes in the guide are **not production approvals**. In particular, changing both pickups and removing identical pitches did not resolve the complaint in the worked example. The voice, the hand playing it and the arrangement are different variables. Do not copy a failed fix into another piece just because it passed its probe.

## Portable studio desk

For the audio runtime on a new Windows machine, follow [Studio setup](../../STUDIO.md) first. It supplies the prebuilt players, acoustic samples and already staged Breaker, Axle and Ixox inputs. Skip manual source staging in that checkout. The text desk works on its own.

For an agent, review the complete `skills/<name>/` trees, including their `references/`, `templates/` and `scripts/`, before copying to an intended profile. Preserve any different local work. No installer, background job, profile override or network access is required. The Markdown works independently of an agent. `paw` below means `python -B Tools/paw.py` with the checkout interpreter, from the repository root.

| Stage | Skill and companions |
| --- | --- |
| Brief and continuity | [Producer desk](../../skills/producer-desk/SKILL.md) · [Audio lifecycle](../../skills/audio-lifecycle/SKILL.md) · [Take](../../skills/audio-lifecycle/templates/take.json) · [Listener feedback](../../skills/audio-lifecycle/templates/feedback.json) |
| Casting | [Rack](../../skills/pawmusic-studio/SKILL.md) · [Studio producer](../../skills/pawmusic-producer/SKILL.md) · [Adding a body](../../skills/pawmusic-producer/references/instrument-bodies.md) · [Available vs optional sources](../../skills/instrumental-cue/references/sample-banks.md) |
| Rebuild | [Cue](../../skills/instrumental-cue/SKILL.md) · [Measure the reference](../../skills/instrumental-cue/references/reconstruction-measurement.md) · [Stereo placement](../../skills/instrumental-cue/references/stereo-reconstruction.md) · [Optional listening limits](../../skills/instrumental-cue/references/audio-model-listen.md) |
| Performance | [Guitar](../../skills/pawmusic-guitar/SKILL.md) · [Electric bass](../../skills/pawmusic-guitar/references/electric-bass.md) · [SFX timing](../../skills/sfx-kit/SKILL.md) |
| Decision | [Variant comparison](../../skills/instrumental-cue/references/variant-comparison.md) · [Blind audition](../../skills/blind-audition/SKILL.md) · [Delivery packet](../../skills/instrumental-cue/references/audition-packet.md) |
| Delivery | [Mix checks](../../skills/pawmusic-mix-check/SKILL.md) · [Recoverable printed dynamics](../../skills/pawmusic-mix-check/references/printed-dynamics.md) · [Session check](../../skills/instrumental-cue/scripts/session_reload_check.py) |

Keep private work in a sibling project. Copy each example JSON there, replace the example values and use unique dated IDs. These commands illustrate two separate events; do not generate feedback in advance:

```bash
P=.venv/Scripts/python.exe
"$P" -B Tools/paw.py desk record ../Song/ledger ../Song/take.json
# After the actual reply, with the original take ID as parent:
"$P" -B Tools/paw.py desk record ../Song/ledger ../Song/feedback.json
"$P" -B Tools/paw.py desk brief ../Song/ledger --song 'Song title'
```

This ledger is optional, local and strict. Use a new directory, **not an existing profile database**. It checks structure, dates and links, refuses duplicate IDs and keeps every verdict. It cannot verify speech or a proof pointer. Empty feedback means no decision. Neither a template nor a selected variant is permission to publish, upload music, change provider, buy tools or run a remote worker.

## Recover the instruments without redistributing audio

Start with the [Windows rack restore](../../README.md) and its pinned Python environment. For these VST3 builds the local DPF SDK comes from that verified runtime. Put UCRT64 `g++` and `objcopy` on PATH. Set `PYTHONPATH` empty if a parent shell injects unrelated libraries. A source checkout alone is not the rack. Source rights and revisions are in [THIRD_PARTY](../../THIRD_PARTY.md) and [sources.json](../../sources.json). Verify those before obtaining anything.

| Instrument | MIDI range | Presets | What to provide |
| --- | --- | --- | --- |
| [Pipit](../../plugins/Pipit/README.md) | 60–96 | Finch, SplitCane | Generated tables; no new sample pack. |
| [Lark](../../plugins/Lark/README.md) | 60–96 | Skylark, Linnet, Wren | VSCO expressive flute and VCSL recorder from `acoustic-v1`; not the Willow sustain takes. |
| [Breaker](../../plugins/Breaker/README.md) | 37–84 | BreakerDI | Karoryfer Shinyguitar, magnetic pickup. 272 WAVs and LICENSE. |
| [Axle](../../plugins/Axle/README.md) | 21–69 | AxleDI | Karoryfer Swagbass, neck pickup. 204 WAVs and LICENSE. |
| Existing Cedar | See Cedar mapping | CedarStudy1A/B and CedarStudy2A/B | Two paired tone/damping studies for the existing Cedar build. No new recordings. |

Use the **root** of each separately approved source checkout at its pinned revision. For the two pickups a previously staged flat folder with the same files also works. No executable is fetched or run by `sources`. `check` checks the named files, not unrelated contents; `stage` copies only locked members through a fresh temporary directory. Text is normalized to LF; WAV/FLAC bytes are not converted. Pickup inputs flatten to basenames. Ixox retains its SFZ hierarchy. Existing destinations are refused. `build/` is local and ignored. Back up these approved inputs independently, never rely on temporary download caches.

```bash
# Once, only if not already restored:
"$P" -B Tools/paw.py samples restore acoustic-v1 ../PawMusic-Recovery/acoustic-v1.zip
"$P" -B Tools/paw.py samples check acoustic-v1
"$P" -B Tools/paw.py sources stage Breaker ../karoryfer.shinyguitar
"$P" -B Tools/paw.py sources stage Axle ../karoryfer.swagbass
"$P" -B Tools/paw.py sources check Breaker
"$P" -B Tools/paw.py sources check Axle
for name in Pipit Lark Breaker Axle; do
  "$P" -B Tools/paw.py instruments build "$name" || break
done
"$P" -B Tools/paw.py perform list
```

The new pickup recipes depend on the helper and sample lock, not only the wrapper. Keep LF and review digest pins before changing either. An installed binary takes precedence over `build/NAME.latest`. A build probes a fresh bundle and updates that pointer on success; `instruments test NAME` instead targets the **installed** version. Record the actual binary, preset and source hashes. No install or machine-wide registration is needed. To roll back, return to the prior checkout and verified local build pointers. Do not overwrite an installed voice or delete inputs to make a check green.

**Optional SFZ:** `paw sources stage Ixox ../Ixox.Flute` then `paw sources check Ixox`. Use `Tools/studio.py play OUTPUT.wav "build/Sources/Ixox/Ixox Flute.sfz" INPUT.mid` with absolute paths. Xavier Hosxe; conversion by kinwie, CC BY 4.0. Preserve credit, source, licence and any change notice. It uses ARIA extensions: verify actual host response including CC64 legato rather than piano sustain. A successful note does not prove all extensions or a single audible voice.

**Optional sound design:** Set `SFX_KIT_HOME` to an approved Wyzowl checkout at the pinned revision and run `python -B skills/sfx-kit/scripts/sfx.py verify --hashes`. Use `search`, `show`, `fit`, `place` and `path` for timing, not as evidence a layer belongs in the arrangement. The catalogue is locked separately from the WAVs. No kit audio, model weights, installations or quarantined packages are included.

## Print an explicit path

These are offline **studies**, not replacements for artist direction. Use fresh output names. Preserve a dry diagnostic and keep it out of the mix if the wet path is the whole voice. The two pickups are monophonic with note replacement, not recorded hammer-ons. Draw strokes, CC11, CC74, pitch wheel and release time deliberately. Validate the sounding range and leave a MIDI tail. Timing is in the MIDI, not a random humanize slider.

```bash
"$P" -B Tools/paw.py midi validate ../Song/lead.mid --instrument Breaker
"$P" -B Tools/paw.py perform play Breaker ../Song/lead.mid ../Song/di.wav --preset BreakerDI
"$P" -B Tools/paw.py machines Amber ../Song/di.wav ../Song/amp.wav
"$P" -B Tools/paw.py machines Splice ../Song/keys.wav ../Song/return.wav --contacts ../Song/contacts.mid
```

- **Amber / Heat:** alternate serial EQ, level-dependent drive, oversampling and cabinet paths. Choose one, do not stack both. **Speaker:** bass articulation through one serial path with no clean split. These accept mono or exactly dual-mono 48 kHz input. Source rides are deliberately not baked in.
- **Splice:** supply a clean, authored, aligned keyboard print, never a reference extraction. Each note-on reads a short strike at that time; pitch controls the ringing course, velocity its weight, CC74 the colour. Offset tape speeds and phase motion produce a wet-only stereo reply. Allow 307 ms after the final onset. The engine is percussive, not a sustain instrument. Skip contacts where a pitched shadow is forbidden. If only an unpitched gesture belongs, do not use this pitched return.
- `--trim-db` is a static output trim (default −12), not a limiter or loudness target. Check levels and provide tail padding. Float WAV can exceed full scale. Keep prints synchronous and compare at matched gain. The field guide’s four larger machine designs are **design exercises**, not four more presets.

## Verify the signal, then ask a listener

`python -B tests/producer_upgrade.py` runs deterministic local tests with the Python requirements, no VST host or media packs. With all four voices built, `python -B workflows/producer-upgrade/verify_rack.py` prints short test notes, exercises the four paths and bounces a real three-fader LMMS project in a private temporary directory. Add `--cedar` when Cedar is available and `--ixox` for the staged SFZ. This is a technical test, not an audition or song build. Check the other `tests/*.py` suites with the full existing rack.

For a real session, print aligned stereo faders after pan and gain, including returns, and compare the **linear** sum to a new bounce (not to an independently limited master):

```bash
"$P" -B skills/instrumental-cue/scripts/session_reload_check.py --tracks ../Song/stems --bounce ../Song/bounce.wav --out ../Song/receipt.json
```

Default absolute tolerance is 5e-5, with no excluded frames. Use `--edge 256` only for explained host boundary behavior; inspect the reported edge deltas. Non-silent extra tails, truncated bounces, rate/layout mismatches and silent controls fail. Also mute a real contributor and prove the check notices. Small residuals do not certify phrasing or realism. DPF may log active-component assertions on teardown; report separately. Offline tests do not verify a live host or a phone playback chain.
