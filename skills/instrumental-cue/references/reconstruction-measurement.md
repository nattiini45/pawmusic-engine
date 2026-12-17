# Measuring a reference for a faithful rebuild

Rules that held up while rebuilding a guitar, flute and bass piece part by part. Each one names the trap it avoids.

## Trust a measure only after it has been calibrated

- Compare the reference with itself moved by 5, 10 and 20 ms before reading any onset or attack correlation. A flux correlation that falls to 0.7 at 5 ms and 0.4 at 10 ms answers timing to a few milliseconds and nothing about likeness; do not chase it.
- Check a new reading method on notes that can also be read the plain way, and state mean error and spread. A method that cannot be checked is a guess.
- Plant a failure in every test of an instrument (a key that was never struck, a tune read a semitone off). A pitch or level check that has never been seen failing proves nothing; low notes need longer windows before neighbours can be told apart.
- Have a vision model read a constant-Q picture pair as a second opinion, then confirm each claim with a number before acting. Pitch names and causes in such a reading are often wrong (a bass partial read as a ringing string) while the location of a difference is usually right.

## Read each player where it is alone

- Use a stretch where one instrument plays alone for its colour, decay and body: string ring, body resonances and their decay, the level and spectrum of a hand landing. A mix with a bass under the guitar cannot tell a long string from a bass partial.
- Where the lead holds the pitch a string is struck on, read the pluck from the ring of the string after the lead has moved on, and walk back to the stroke along the fall the same pitch shows in the solo stretch. After a phrase end wait a third of a second: the lead's own fade reads as a ring.
- Where the accompaniment shares pitch classes with the lead, read the lead's vibrato from its strongest upper partials. Partials 1 and 2 beat with the plucked strings and double the apparent movement.
- A held bass is not tuned like a machine. Read the pitch of each bar's note and play it there; it also stops two sample instruments from sitting phase-locked on a shared partial.

## Compare a rebuilt print against the record

- Measure on the reference's clock: loudness, third octaves, the whole stereo field and each of six bands, pitch against time, attacks, level contour. Read the axes as a set — a print can match every axis and still be the wrong instrument.
- List what each file holds that the other lets go, in both directions, over a stretch long enough to contain a held note. Level and attack numbers say how close the two are; the held list says what is missing.
- Change one thing per pass and keep the same reference and the same bars across passes, so a difference in the measurement is the change you made and nothing else.

## Know what cannot be matched

- Two instruments on the same pitch add with a phase that no transcription controls. Per-note level errors at unisons of several dB are a lottery, not a calibration fault; judge each part against its own solo measure.
- A generated lead changes its colour from note to note on the same pitch, by 5 to 15 dB per partial with no tie to loudness. Voice each pitch to the median over all its notes. Chasing single notes is spectral resynthesis of the original and is out of bounds.
- When a measured profile and a like-for-like comparison of the two mixes disagree about a partial, the comparison of the mixes is the direct evidence.

## Keep the chain honest

- Controllers and the pitch wheel reach an offline-hosted instrument once per processing block. Render in blocks of 64 frames; at the default block a drawn vibrato or swell arrives as steps a sixth of a second long.
- Calibrate level tables through the instrument's own bus. A high-pass on the bus costs a low string several dB that the table otherwise never sees.
- Articulation that the record shows goes into the performance, not into the instrument: a fretted note ends at the change of chord unless the next bar holds it, a stroke far under the softest touch is left out rather than played at the floor (it would stop a ringing string for nothing), and the nail is set stroke by stroke from the burst measured at each stroke.
- A slurred lead is ended at the lowest point of the level between two tongued notes, with a short release; ending it at the midpoint lets the old note swell again under the new one.

## Look for what is held, not only for what is struck

- After the spectrum agrees, list what the record holds and the print lets go: levels per semitone through a half-second median (plucks drop out), every stretch of a second or more where one is 6 dB above the other. A print matched to a decibel in third octaves missed a held octave by 15 dB; its plucks filled the band.
- Decide whose tone a held line is from numbers: a line within a cent of a whole multiple of the bass pitch is a partial of the bass; a slow swell with a period of 0.8 s is two sources 1.3 Hz apart; a line that starts and ends with a thumb note and has no partials of its own is that string's octave, not a pad. Only a line with partials and motion of its own is a new instrument.
- Trust a band level followed through time over any fitted number. A decay fitted across a note and its release called a level bass "fading early"; the plain trace showed it level.
- Before turning a return up because one note's tail seems low, measure every note ending whose pitch is free afterwards. Single tails scatter by 10 dB either way; the mean was right.

## Sustain and unisons

- A tone kept sounding by a second oscillator beats against the string it came from: a plucked string's pitch glides for half a second after the stroke, so no fixed or once-measured pitch stays in step. Lift the string's own partial instead (narrow band, rising gain); it cannot beat.
- Two instruments on one pitch add by phase. Where a held bass and a guitar string share a pitch, fit the bass's level and pitch for that bar against the record and store the result with the build numbers of both instruments; refit after any rebuild.
- Where the bass holds a pitch that a guitar string can also play, ask whether a string is struck on it too. Take the tone at the bass's pitch as a pointer (level and phase against a steady tone, in steps of 0.1 s): a bass alone stands still, a string struck on the same pitch turns the pointer and dips the level at each stroke. Run the reading first on a bar where the bass is alone and on a known unison. A body resonance near the bass's pitch turns the pointer too (a knock ringing at 103 Hz under a bass on A flat), so check where the instrument's own body modes lie. When the second source is found but its level cannot be separated, leave it out and say so; do not guess a level.

## Width

- Read right-minus-left and correlation per band and per held line. A record can place one player by register (fundamentals right, upper partials left) and a guitar by string. One pan per part cannot follow that; place by band and keep the width an instrument has.
