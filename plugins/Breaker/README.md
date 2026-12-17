# Breaker · PawMusic VST3

Monophonic electric archtop, magnetic pickup only. Recorded range: MIDI 37–84, four touch layers (boundaries 55, 83, 109), four alternate takes on each sampled note. One non-looping PCM reader; a new note replaces the old one immediately. Allow space for the damper between attacks. Keep processing in series after the instrument: the binary embeds the pickup bank, not an amp or a second microphone.

Velocity selects the stroke. Wheel ±2 semitones, CC11 expression, CC74 palm damping (0 open). The normalized host controls are `level`, `tone` and `release`. Both outputs carry the same mono pickup. DPF marks MIDI instruments as synths for host discovery; there is no oscillator in the voice.

## Source and build

Use the verified PawMusic runtime, UCRT64 compiler and studio venv. Keep the samples outside Git. [Karoryfer shinyguitar](https://github.com/sfzinstruments/karoryfer.shinyguitar/tree/57243cca85277dbcc120ce17c6178032f93c80f3) is CC0. The exact upstream file names and SHA-256 digests are in [samples.json](samples.json). Copy only those PCM files and LICENSE into `build/Sources/Breaker` under their base names. The bank builder checks the lock and every input and writes a local NOTICE and zone table. Retain the DPF notices with the build. Do not install or publish as part of the build.

From the checkout, `Tools/instruments.py build Breaker` with the studio Python builds a new bundle. Its probe checks distinct strokes, wheel, damping, a replaced note, silence and repeatability before updating `build/Breaker.latest`. The checkout's `Tools/perform.py play Breaker INPUT.mid OUTPUT.wav` uses that build if there is no installed version. If changing the bank construction helper, refresh the helper digest in both recipes so the bank cache cannot reuse the previous recipe.
