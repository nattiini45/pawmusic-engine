# Identifying an unknown roster by listening with an audio model

Only use a verified audio route when the operator has authorized the exact provider, cost and transfer. Otherwise document what can be measured and what is unknown.

Separated stems leak, so stem labels are evidence, never the roster. A flute lead
often lands in a guitar stem; a bowed-string bed often lands in a low-level
residual stem that reads as "nothing". Treat a model answer as an additional
hypothesis, not a substitute for the artist or proof of the instrument used.

## Order of work

1. Measure first: tempo, bar grid, loudness, stereo correlation, chord colours,
   onset grid, per-stem levels. This fixes the clock and the harmonic frame.
2. Listen for the roster with an audio-capable model. Ask in three passes:
   - **Roster**: which instruments do you hear, one per line? Answer explicitly
     what is NOT there (no bass, no drums, no vocal) — silence in a stem is
     usually bleed, not an absent instrument.
   - **Placement**: for each instrument, when does it enter, where does it sit
     in the stereo field, is it sustained or articulated, is it legato or
     detached?
   - **Character**: what family and articulation — wooden vs metal flute,
     fingerpicked vs strummed, bowed vs plucked, breathy vs pure.
3. Reconcile against the stems: mark which stem carries which instrument.
   Where they disagree, investigate. Write the revised roster into
   a fresh versioned report instead of re-patching the old one — repeated
   identical edits to one file trip the tool loop guard, and a new report file
   also keeps the earlier evidence visible.
4. Only then inventory local banks and VSTs for each instrument. Do not fold an
   unexpected instrument into a neighbouring part to make the roster tidy; find
   the sample or instrument that actually plays that line.
5. Re-render, then ask the same audio model to compare the new mix against the
   reference. Use its verdict on structure (roster, entrances, melody, pattern),
   never on instrument realism — it hears sample realism poorly and will call
   clean sampled flute more synthetic than the reference while the arrangement
   is in fact correct. The owner's ears decide realism.

## Pitfalls

- **Probe the model's hearing first.** Send a clip of three low beeps, a pause, two high beeps and a rising sweep and ask what it hears. A model that cannot hear answers anyway, from the question. Count its roster only if the probe comes back right.
- **Ask without naming instruments.** A prompt that said "especially wooden flute, acoustic guitar, bass and bowed strings" got a string pad back; the model's own reasoning showed it guessing to match. Ask what is there, then ask present, absent or unsure for a fixed list.
- **No reachable audio model is a finding, not a gap to paper over.** Say so, and carry the roster by measurement: every sustained line of the record must belong to a transcribed note, with the unexplained rest stated in dB.
- **A hearing test passed in part limits what the answers may carry.** Right kinds and order but wrong counts or times: use the model for present or absent, never for entrances or counts. Put the same roster question to a print of your own as the control and report what the model gets wrong there (an instrument it invents, one it misses, one it names differently from the reference).
- **Do not over-segment the answer.** One line per audible instrument, not one
  line per separator stem. Maximum granularity hides the obvious instrument
  instead of revealing it, and the owner notices a missing instrument
  immediately.
- **A -50 dBFS stem is not silence.** It is usually where a soft lead or a
  quiet string bed went. Judge it by content, not by label or level.
- **"Bass guitar" in a classifier output is not a bass instrument.** If the
  evidence cannot confirm a separate bass line, flag the uncertainty. The low
  foundation may be the guitar and cello themselves.
- **Residual stems are where the truth hides.** Vocals and Other at -53 dBFS
  are where a breathy flute lead and a bowed bed were parked by separation.
