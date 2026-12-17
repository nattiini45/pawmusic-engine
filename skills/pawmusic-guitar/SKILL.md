---
name: pawmusic-guitar
description: Use when printing guitar, electric bass or layered amp FX.
version: 1.3.0
author: Argus
license: LicenseRef-Private
metadata:
  hermes:
    tags: [guitar, vst3, reverb]
    related_skills: [pawmusic-studio, pawmusic-mix-check]
---
# Electric guitar and parallel space

## When to Use
For direct guitar articulation, electric bass, high-gain layers, independent returns, or a guitar that works in isolation but loses its identity in context.

Load pawmusic-studio first. Run commands in the private PawMusic checkout with its `.venv/Scripts/python.exe -B`. Store all musical input and output in a new project directory outside Git.

## Choose the signal path

- **Flint** is a monophonic direct pickup, not an amp. Velocity changes pick layers, round robins vary attacks, Stops controls release and Bite controls the strike. Wheel range ±2 semitones. Don't pitch-shift a separated, previously processed lead to make a new instrument.
- **Copper** is the alternate mono instrument with internal overdrive, cabinet, wah and stereo echoes. Direct = 1 auditions the pickup. Pedal sets wah rest position. Overlap small intervals for legato or separate notes for distinct attacks. Compare at matched loudness.
- Rebuild into a fresh checkout with `Tools/instruments.py build Flint` or `build Copper` under UCRT64 g++ and objcopy. It verifies the local samples and SDK, builds in build/ and probes the new binary. `test NAME` tests the locked binary, not a rebuild. No publishing of embedded sample banks or binaries.

## Print a layered lead

1. Read the project's own timing and harmony. Use `Tools/guitar.py INPUT.json FRESH_DIRECTORY`. For the JSON schema and note bounds see README.md. Supply monophonic events with room for pick release. The root is a *separate* chord decision; don't parallel the lead blindly. The time values are seconds, not beats.
2. Iron uses center, lower octave and two independent strummed power chords. Furnace adds a wider octave pair. Keep independent hand timing, shared distortion per strumming hand and room for the center line. Avoid holding upper doubles across clashing passing notes. Check extremes, repeated strokes, pitch bends and note-offs solo and in context.
3. Import only Stack.wav, Room.wav and Return.wav as mix faders; the other WAVs are source takes, not additional mix layers. The Orbit or Halo return takes only the clean mono Voice into 100% wet Supermassive. Never feed in the chords, drums, bass or mix bus. Use `Tools/space.py` to check the actual quantized parameters and impulse tail. Keep the return independently trimmable. Null-check the approved mix after subtracting the new return.
4. Evaluate a short exposed phrase and the same phrase in context at matched loudness. Preserve the selected stack when changing only space. Technical checks do not replace the owner's listening choice.
5. When the owner points at a passage of an existing recording, count the performance before writing notes: measure the reference's stroke count, its accent pattern per subdivision and the note-off gaps between strokes. A sustained center line under an alternating left/right pick pattern reads to the owner as "holding the notes" — the complaint is articulation density, not pitch. Rearticulate the center and check its actual pickup attacks. Measure how much sound carries into the next strike in the reference before introducing mutes. Repeated picking need not mean short detached notes. If the owner hears manipulation, compare the body with the last sixth of each subdivision, including returns. For a ringing performance, test continuous re-picking without per-hit gain targets or a gate after the amp; never reward bigger gaps as inherently clearer.
6. Judge a rebuilt lead in mono and count the strokes. A hall return and stereo width hide both a balance error and a missing stroke; a mono render of the candidate plus a take-vs-take file exposes them. Report the stroke count and the odd/even left-minus-right difference alongside loudness — meters alone will not catch a flat performance.

## Escalating piano handoffs

For escalating piano-to-electric arrangements, let the guitar finish a phrase the keys begin. Give each later refrain a different register, articulation or rhythmic answer. Return to soft piano after every peak, leaving a little more guitar ringing each time. Preserve the digital pulse as an answering voice rather than doubling every lead attack. Do not use a master-volume ramp. Measure the post-gain lead, both piano hands summed, and the whole guitar group including returns across comparable refrains and the quieter passages after them. Check that the guitar grows at the peaks and carries further into each reset while the keys still lead the reset.

## When the solo works but the mix sounds synthetic

1. **Keep the accepted sound.** Identify the exact solo the owner heard, including mono fold, amp, post gain, omitted sends, offset and fades. Do not rebuild the pickup, change the performance or assume the stereo stack was accepted. Check the original mix against that path before adjusting levels.
2. **Locate the overlap.** Compare the lead-in, sustained chorus and next handoff separately. Count lead strikes with a same-target-pitch piano or electronic onset nearby (start with ±35 ms; count each lead strike once per competing part). Use the intended target for a bent note, not just its lower MIDI note-on. Check the rendered attack as well: compare the centred amp and the summed other faders over the same first 60–70 ms in the pick band, initially 650 Hz–4 kHz. Count coincidences and report level differences as clues, not proof of masking.
3. **Clear a place for the pick.** Try reducing the coincident right-hand attacks while retaining the left hand and piano replies. Keep offbeat electronic answers; include any early trigger or delayed repeat in the edit window. Test wide doubles, sustained pitch layers and the long wet return separately. Do not gate or re-EQ the approved lead to compensate for another player. If changing several things for the production, do not claim one was the cause.
4. **Test in context.** Use the accepted-player subtraction check in the printed-dynamics reference of `pawmusic-mix-check`. Present the same bars as isolated anchor, previous mix, then revision at matched loudness. Ask whether the instrument still reads as that guitar when the band enters, separately from any bass preference. A null verifies the signal, not the listener's impression.

## When the artist rejects the solo-preservation approach or asks for no parallel notes

A prior isolated approval does not override an explicit replacement request. Replace the requested VSTs and their recordings, not only the amp or preset. Remove the entire old stack, not just its named doubles: Furnace and Iron contain internally parallel parts; check one-shot contacts, shared wet buses, octaves, layered pickups and parallel bass splits. Under a no-doubles brief use one serial path per hand, omit other pitched layers from the diagnostic pass and keep a separate matched before. A single mono fader is not evidence that it carries only one voice.

Distinguish a part that shadows the melody from an incidental shared note. Preserve the bass harmony; do not rewrite it to eliminate every passing octave unless the brief specifically requires that. For a strict check, sweep *decoded* MIDI note-on through note-off plus release, including pitch classes traversed by bends and any octave. Test against a planted duplicate and the displaced line. Measure coincident dry attacks separately from pitch overlap: different notes can still strike together throughout the refrain. Inspect raw pickups for silence before every note. One player can connect notes without a fresh pick; some instruments require overlapping MIDI to command a single hammer-on, pull-off or slide. Read the actual articulation map. An amp comparison with identical pickups cannot test phrasing. Verify one-voice stealing with an overlap followed by an old-key release; subtract the remaining printed faders from the decoded mix to recover each solo. Validate MIDI endpoints against half a tick each, not duration against half a tick (both endpoints round). Check post-pan audio, not WAV header hashes, for A/B invariants. Require a listening verdict before attributing an improvement.

## Garage electric bass

When the artist asks for garage electric bass, replace the synth bass rather than layering another oscillator underneath. Start with a fretted performance and compare pick versus finger on the same part and amp. Keep the approved lead and non-bass faders fixed between bass options. Use `references/electric-bass.md` for the local Yamaha RBX maps, tuning, parallel speaker print and comparison checks.

## Ringing phrases and small slides

Separate the two hands. The picking hand can strike on every subdivision while the fretting hand releases only on a pitch change or at the end. On Flint, retrigger the same pitch with note-on events and let the existing vibration carry. Use a single phrase envelope through Furnace. Keep the actual event list for the pickup; do not turn an amp envelope into the performance. Save ordered note-on, note-off and wheel events, not just inferred note lengths. Check for hanging notes and motion in mono on the printed result.

For a hint of slide, bend the *outgoing* center pickup towards the next fret just before release. Start around 40 cents over 45 ms at one or two chosen changes, reset in the release gap before the next pick, then measure the direction of drift on the DI. Avoid sliding every note or shifting the stereo master. For a surgical revision, isolate the new minus old amplified center and crossfade that difference into the approved fader. Null the unchanged returns and backing, and report the changed time windows.

## Acoustic nylon guitar (Cedar)

Cedar is the fingerpicked nylon guitar; it prints through `Tools/perform.py`, not through `Tools/guitar.py`. Write the hand, not chords:

- One MIDI channel per string (2 low E to 7 high E). A new note on a string stops that string's old note while the others ring, so put each note on the string a player would use and let it ring until the hand needs the string again. End a fretted note at the change of chord unless the next chord holds it.
- Channel 10 is the hand landing on the body; velocity is how hard. The body answers at 103 Hz and 194 Hz with a soft rush between and above. Give every stroke its own landing at its own strength instead of one fixed thump.
- Controller 74 sets the nail for the strokes that follow: 64 is the `nail` parameter as set, 0 is flesh only. On a picked pattern the strokes where thumb and finger pinch carry far more nail than the single fingers between them; a uniform nail sounds mechanical.
- `thumb` rounds the wound strings, `pluck` moves the stroke towards the fretboard and thins the even partials, `damp` shortens every string alike. Velocity spans 28 dB; a stroke softer than that is not a stroke and is better left out.
- Level tables for a song are measured through the guitar's own bus. Match the ring of the strings and the body on a stretch where the guitar plays alone before touching the mix.
- `ring` is what the instrument keeps of a stroke once the string has died away: the octave of a wound string, the fundamental of a plain one; `linger` sets how slowly that falls (0.45 is about 3.5 dB a second). It is the string's own partial lifted as it fades, so it stays in step with the stroke and never beats against it. A sustain made with a second oscillator does beat: a plucked string's pitch glides after the stroke.
- The ring lasts until the note-off and survives a new note on the same string. So a note-off means the left hand lets go: send it at the change of chord, not before the next stroke; strokes of one pitch on one string share one key and only the last sends the note-off. A note-off too early cuts the afterglow, none at all lets the old chord sing under the new one.
- Set `ring` and `damp` together on a stretch where the guitar holds a pitch alone: the record's strings fall fast for half a second and then linger. More `damp` gives the fast fall, the ring the tail. Read the first partial 0.3 to 1.8 s after each stroke and the octave of a thumb note through its bar.
- A wound string carries more of the fundamental into its ring than a plain string does. When the record's thumb notes fall fast and then linger well under the stroke, raise the wound string's fundamental share in the ring instead of raising every string's ring: a flat share makes the low strings die first and leaves the bottom hollow. The shares are the `SHARE` table in `plugins/Cedar/Cedar.cpp`, not a parameter: changing them changes the instrument, so rebuild, let the probe pass and rerun `tests/instruments.py`.
- Check the ring on a bar no fit has seen. Where the guitar plays alone for a bar outside the fitted stretch (a lead-in before the loop), compare the octave of its thumb note there: it shows whether the sustain is the guitar's own or another instrument's, and whether the fit carries over.
- `width` spreads the strings and the nail's hiss between the sides. Keep that width in the mix (place by balance; a mono sum throws it away).

## Pickup instruments

For a single direct pickup, `BreakerDI` and `AxleDI` are dry mono voices in two channels. See `plugins/Breaker/README.md` and `plugins/Axle/README.md` in PawMusic for source pins, damping and replacement behaviour. These are diagnostic options, not a solution to a synthetic-sounding ensemble. Test a real handoff before adding any double or effect return.