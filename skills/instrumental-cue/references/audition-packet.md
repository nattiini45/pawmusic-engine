# Shipping an audition packet from a measured pass

Use when a rebuild pass has been measured against the owner's record and the result has to reach the owner's ears as one reviewable packet.

## The pass loop

1. Build the instrument (`Tools/instruments.py build NAME`) and let its own probe gate the build; a failed probe means no print.
2. Print the song (`Tools/perform.py play NAME SONG.mid OUT.wav --preset P`) with the song's own level tables. Re-level after any instrument rebuild: a rebuild changes every note the instrument plays, so the old table is stale.
3. Measure the print against the reference on the reference's clock (axes in `references/reconstruction-measurement.md`).
4. Change one thing between passes and tag every print with its pass id (`a19-wooden`). Two passes with different voicings are two candidates, not a before/after.
5. Keep the pass chain reproducible: the edit that changed the instrument, the build log, the print and the measurement travel together.

## What the packet carries

- The candidate mixes as lossless FLAC (24-bit/48 kHz), each matched to the reference's loudness over the audition stretch, so the owner compares sound, not gain.
- Every fader alone at the gain of its mix, so the files add up to the mix (assert it) and each instrument can be judged by itself. For two variants of one section add the changed instrument alone in mono.
- Pictures made from the files that are played: reference above, candidate below, on one clock.
- A report: who plays, what was transcribed, each measure against the reference, and what is still approximate and why. Say which claims rest on measurement alone.
- A listening page that plays the reference from where it lies (never a copy) beside the candidates. Check that every file the page names exists before handing it over; a page with a dead link plays nothing and says nothing.
- The editable session (LMMS `.mmp` with absolute track paths), its bounce, and the reload receipt proving the session reproduces the prints (interior max delta under 1e-6).
- Nothing in a packet is replaced. A packet that a later pass supersedes stays with a note saying so; deleting it is the owner's.

## The owner gate

One gate only: the owner's verdict on the audition. Deliver the packet and the two or three questions that actually decide it (which body, which level, which section). Do not stop the run before that gate to ask whether to continue — the run is the work.
