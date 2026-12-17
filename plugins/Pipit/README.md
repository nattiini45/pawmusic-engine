# Pipit · PawMusic VST3

A monophonic, generated whistle voice, **not** a sampled flute. Its recipe builds tables locally; it needs the rack SDK but no acoustic archive. Play MIDI 60–96. `Finch` selects the duct whistle; `SplitCane` selects the other body. Overlap notes for a slur; release between them for a fresh attack. Keep wind phrases playable, leave time to breathe and control the ends of notes.

Use CC2 (breath) and CC11 (expression) together with care: their values multiply. CC1 adds vibrato; wheel range is ±2 semitones. Do not copy a piano pedal track to this voice. Compare a repeat, a joined interval and a detached interval in context before choosing a body.

`python Tools/paw.py instruments build Pipit` runs the probe before publishing a local build pointer. `python Tools/paw.py perform play Pipit line.mid out.wav --preset Finch` uses the installed binary first, otherwise the local build. Keep DPF notices with any local build.
