# Adding a new instrument body to PawMusic

Recipe for the case where the diagnosis says the recorded body itself is wrong, so the fix is a **different body** (new sample bank, new plugin), not a filter on the old bank.

## Layout

- `plugins/<Name>/` — `<Name>.cpp` (Distrho VST3), `DistrhoPluginInfo.h`, `bank.py` (bank construction), `probe.py`, `README.md`.
- `presets/instruments/<Preset>.json` — parameter set for one body (e.g. `Skylark.json`, `Wren.json`). These are not host preset files; a DAW outside PawMusic needs the values set in its own controls.
- `build/<Name>.latest` — pointer to `build/<Name>.bank-<hash>/` (`<name>.bin` bank, `<name>.h`, `sources.json` zones, `NOTICE.txt` licence notice). The bank is embedded in the binary.

## Build and play

    python -B Tools/instruments.py build <Name>          # build checks melody, overlap, bends, expression, long notes, repeatability
    python -B Tools/perform.py play <Name> phrase.mid out.wav --preset <Preset>

A build does not replace any installed player.

## Bank discipline

- The new bank must be **disjoint from the previous bank by content hash**, not by directory, preset or plugin name: assert the new file's sha256 is not in the prior bank's file hashes. Same library, different zone set = a genuinely different recording.
- Record the zones in `sources.json` (source path, key, layer, group, frames, loop, cents, gain). This is the credit list and the reviewable description of what the body actually contains.
- One plugin can hold several bodies behind a parameter (e.g. `body` 0 = transverse flute, 1 = recorder). A lift that shifts sample selection down by a few semitones before transposition changes the apparent size while the played pitch stays fixed — a size change without a pitch change.
- Keep breath, transients and dynamic partials; remove slow intonation drift and most recorded vibrato so the player controls pitch. Compensation of slow drift must not flatten the individual attacks.

## Session wiring

- Change only the engine and the body parameter. Keep the performance MIDI, the backing tracks and the sends fixed, so the lead is the only variable the owner hears. Verify the untouched stems are still sample-identical to the previous version (compare rendered stems, not just MIDI).
- Verify the plugin inside the DAW offline: reopen the session, compare the render against the expected linear mix (stem sum null), check the reload error against the expected mix and the parameters that must survive the reload.
- Export the `.dawproject` and verify `Audio/File` paths, returns and timing — archive membership alone is not proof.

## Shipping it for an ear test

Audition folder (`Audition/Audition N/` in the song directory) holds:

- `Listen.html` — one page, all takes level-matched: reference, the replaced version, each new body mixed, and the isolated dry leads. Keys to switch, space for play/pause, a save link for the selected FLAC. Verify the page in both themes at desktop and mobile width before delivery.
- `run-receipt.json` — output hashes, loudness, peak, frames, LMMS reload checks.
- `listening.json` — the listener's answers plus the permutation key that maps blind clips to files.
- `Notes.md` — which body each session used, where the plugin and preset live, what was verified offline and what was not (e.g. playback in an external host).
- The standalone plugin package (`.vst3` zip) beside the audition, so the owner can install it.

## Pitfalls

- Same sample library ≠ same sound. Prove the change by raw recording hash against the prior bank; names and folders prove nothing.
- A body swap judged by a blind listener can fail in the opposite direction to the request: if the new body is reported as bigger, emptier or more synthetic than the one it replaced, that is a defect of the change, not a detail to smooth over. Report it and do not name a winner.
- Separate same-model listening calls are listening reports, not direct listening in the conversation. Label them as such and keep the owner's ear as the decision.
- Keep the room/hall sends fixed while swapping the body; otherwise the comparison measures ambience, not the instrument.
