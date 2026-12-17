# Lark · PawMusic VST3

Two monophonic winds. **Skylark** uses the expressive flute takes in VSCO 2 Community Edition (`Flute/expvib`). **Wren** uses the baroque tenor recorder in VCSL (`Recorder/SusVib`). These are different recordings from the sustain sets used in Willow, from the same two CC0 libraries. They are not recordings of a bamboo flute. `bank.py` checks for shared files by content, centres the pitch of each take and preserves breath and movement. A second E take avoids a pitch excursion; two unstable recorder zones are omitted. Source credits: Versilian Studios, VSCO 2 CE and VCSL. The generated `sources.json` lists the zones. See the CC0 notice and DPF licence files.

## Play

MIDI 60–96; the upper end of the recorder is transposed beyond the recorded range. Overlap keys for a connected breath. CC11 expression, CC2 breath, CC1 vibrato, pitch wheel ±2 semitones. Body 0 selects transverse flute, 1 recorder. Lift shifts the sample selection down by up to five semitones before transposition to concert pitch; this changes the apparent size while maintaining the played pitch. Use pitch-wheel curves with Vibrato at zero to supply your own vibrato. The instrument is dry. Room and hall are separate mixer sends.

## PawMusic

From the checkout with the verified Windows runtime and acoustic-v1 samples, use the studio venv:

    python -B Tools/instruments.py build Lark
    python -B Tools/perform.py play Lark phrase.mid Skylark.wav --preset Skylark
    python -B Tools/perform.py play Lark phrase.mid Wren.wav --preset Wren

The build checks a different melody, overlap, bends, expression, long notes and repeatability before updating `build/Lark.latest`. The bank is embedded in the binary. A build does not replace any installed player. A DAW outside PawMusic needs the parameters in the included preset JSON set in its own controls; those files are not host preset files.
