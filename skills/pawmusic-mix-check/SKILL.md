---
name: pawmusic-mix-check
description: Use when joining sections or checking a PawMusic master.
version: 1.3.0
author: Argus
license: LicenseRef-Private
metadata:
  hermes:
    tags: [studio, transitions, mastering]
    related_skills: [pawmusic-studio, pawmusic-guitar]
---
# Transition and lossless delivery checks

## When to Use
When an audible gap needs diagnosis or a mix is being prepared for review.

Use pawmusic-studio for runtime setup. Preserve the previous version and the editable session. Work from decoded lossless PCM and the original part files, not a chat preview.

## Compose the handoff

Map the last active notes, the first incoming phrase and their shared chord tones. Check the bass, bowed parts, piano and lead independently. If several parts retreat at once, an effects tail can hide the gap from a silence detector. Compare quarter-second and half-second stereo RMS windows on both sides, using the same clock. Do not normalize the transition in isolation.

Let the incoming piano answer while the guitar still sings. Carry a shared note across the change with cello or a bowed answer. Stagger releases; keep contrast after the join. Keep any accompanying room separate from a guitar-only send. Print pickups on separate faders. Compare the same excerpt before and after at the same gain; retain the unaltered recording and check equality outside the agreed edit windows.

## Check a piano and electronics production in context

1. Use the passage chosen in `pawmusic-producer`. Measure approved passages of comparable intensity at their native level; compare band power relative to total power separately. Set the mastering target from those readings and the role of the cue, not the trim used for an instrument audition. Warn before playback if the new reel is materially louder.
2. If the pitched voice and low attack should fuse, drive them from the same event clock. Count contacts on the isolated low print with a short peak envelope (about 2 ms), accounting for the detector’s time offset. Compare the count and individual times to the MIDI; raw threshold crossings count ringing notes repeatedly.
3. Check sustained notes just before the next accent: a loud transient can conceal a missing octave. If a missing pitch is confirmed in the score and absent from the prints, perform the sustain rather than boosting the entire bass band. Check it again through the chord change and in mono. These checks do not certify the timbre.

## Keep the comparison backing fixed

Matching send settings do not guarantee identical audio: independently printed modulated rooms can diverge. Separate the changing player and its wet returns from the common sends. Print and lock one common dry backing and its actual stereo returns for both candidates; keep the editable upstream routing but never feed those prints through the sends a second time. Before any mix-dependent gain, hash each shared fader's decoded PCM. Subtract the changed player and its own returns from each pre-master sum, then compare the recovered backings. Report the residual separately from the hashes: rounding noise in a recovered sum is not sample identity. If the backing differs, fix it before randomizing. For a strict player comparison use one static listening trim per mix. For finished production variants, a stereo-linked compressor or limiter may react differently to each lead. Describe the backing as identical **before** those envelopes, not at the exported faders. When the isolated player is accepted but the mix is not, reverse the test: recover that player from the delivered mix by subtracting the other post-gain faders. Compare to the exact solo the owner heard, not a fresh print. See `references/printed-dynamics.md` for the accepted-player check, editable post, recall and a missing-part test.

For float PCM, keep the original and new digests. A unity crossfade can flip the sign bit of zero. If digests differ, require exact numerical equality and inspect every differing bit pattern via unsigned integer views; only call it a signed-zero difference if both samples at every differing index are zero. Do not call that byte identity or use a tolerance for the test. For a byte-identical hold, copy the unity region directly and interpolate only the overlap.

Treat a PawMusic input WAV and its post-pan fader as different checkpoints. Equal-power centre pan uses float32 trigonometry; even at 0 dB it can be one float step below unity. Check source bytes against the saved source, then check rendered PCM against the actual pan/gain operation. Compare shared printed faders across candidates by hash, and separately null the LMMS bounce against the post-pan sum. Do not write off a nonzero mismatch as signed zero.

## Extend a selected excerpt

Find the earliest audition-only fade across dry and wet prints. Preserve the selected decoded opening through the last unaffected frame. Render the outgoing phrase through the cut with pre-roll, crossfade corresponding faders before their audition fades, and carry the real returns. Recheck the summed prefix against the listening file and each shared fader against its approved print. Log the first changed sample, the reload residual and the transition levels. A small float residual from summing and rounding is not proof of bit identity.

For a circular pad or ostinato, use the same phase at successive downbeats, carry tails across the seam, and vary phrasing over a longer cycle. Test multiple gapless passes and compare the seam step, neighboring energy and attack spacing against interior joins. Do not fade the loop to silence. A soundtrack ending and a loop have different tail tests.

For a rotated loop, distinguish the internal musical handoff from the file seam. Render the pickup through a shared bar, check phase there and rejoin the continuous pre-roll before the file wraps. Preserve both sides of that wrap from adjacent samples of a single performance. Apply identical cuts to wet returns and players. Compare sustained fundamentals at the internal handoff: a controller at its ceiling can leave an octave prominent while the root is missing. For 24-bit delivery, check the decoded integer sum against the master, not just the pre-encode bus.

## Verify what will be delivered

1. Leave a silent pad after the actual decay in each non-loop print and the LMMS project. Verify that the last 256 frames are zero and the last 10 ms RMS is below about −120 dBFS; testing only the final samples misses an abrupt cut. Reopen with `Tools/studio.py bounce` to a fresh file. Reject a short bounce. Compare the entire intended span, including the first attack and release, against the aligned unity sum. Inspect any extra bar padding separately for audible content. A maximum difference under 1e-6 is a float tolerance, not bit identity. Never dismiss a large edge difference as padding just because the interior passes. `scripts/session_reload_check.py` under `instrumental-cue` can help localize the residual.
2. Print the master as 48 kHz, stereo, 24-bit FLAC. Run `ffprobe -v error -show_entries stream=codec_name,sample_rate,channels,bits_per_raw_sample,duration MASTER.flac` and `ffmpeg -hide_banner -xerror -i MASTER.flac -af ebur128=peak=true -f null -`. Check clipping, mono fold-down, low-energy holes, clicks, first and last samples and inspect the whole spectrogram. Repeat after any edit.
3. Keep the receipt with the project: hashes, tool versions, exact frames, loudness, peak, isolated effects, null results and audition notes. Disclose printed versus live playback. No audio, score, render receipt, local path or session history belongs in the studio repository. The owner chooses by listening.
4. Lead with the finished stereo passages at matched loudness, then offer the changed instrument alone in mono. For a production revision, include a separate old/new comparison of the same bars at equal loudness — extra level can masquerade as better instrumentation. Cue the actual musical entrance and each take's start in the delivered file. For mobile A/B reels, pad each intact master to a common block length **after** its tail and concatenate without a second limiter. On short demonstration copies only, finish the listening fade before a silent guard (e.g. 24 ms). Verify the ordered blocks as described below.
5. To measure a print against a reference over the same stretch use `Tools/compare.py REFERENCE CANDIDATE OUT.json --seconds N --bpm B --downbeat T`: loudness, third-octave spectrum, stereo by band, pitch against time, attacks and level contour. Read its numbers against a baseline: compare the reference with itself moved by 5 and 10 ms and by one sixteenth first. Use each recording's measured shift response, not a universal attack threshold: even a few milliseconds can change the score. For faithful reconstruction, flag a pitch-time result below that same reference shifted one sixteenth. Check alignment first, then inspect the largest mismatched passages for missing or extra notes. Report unresolved deviations even if the new mix beats the last one; improvement is not a fidelity verdict.
6. Read what is held before trusting the spectrum. A print can match the third-octave spectrum to a decibel and still miss a tone the reference holds by 15 dB, because its plucks fill the same band. `compare.py` lists every stretch of a second or more where one file keeps a pitch 6 dB above the other (`held`); follow a listed pitch through time in a narrow band on the reference and on each printed track before changing anything. A fall fitted over a note together with its release reads as a fade that is not there: confirm a flagged line with the plain band levels.
7. Place by band when the reference does. `compare.py` gives right-minus-left and correlation in six bands; a part can sit right with its fundamentals and left with its upper partials, and a wide instrument must keep its own width (place it by balance, never by a mono sum). Trace a difference to the printed track that carries the band before moving a pan.
8. Two instruments on one pitch add by their phase (a held bass under the guitar's bass string): a slow beat between them makes a hole of half a second where the reference is even. For such a bar fit the level and pitch of one of them against the reference over the bar, and fit again after any rebuild or new voicing of either instrument.

## Verify ordered comparison reels

1. Make a private cue sheet keyed by role and take, with the source frame range, any listening trim and fade, expected PCM digest, output start frame and block length. Keep A/B labels consistent between mix and solo files. Derive displayed timestamps from the output frames, not the original song clock.
2. Independently decode the exported reel and sources in the same format, e.g. `ffmpeg -nostdin -v error -xerror -i INPUT.flac -f s32le -` into a captured byte buffer. Compare each block to its **named** reference plus any documented padding. Never compare a reordered selection to a contiguous slice of an earlier reel: the right clips can be in a different order. Require exact decoded equality for unchanged lossless blocks; check newly trimmed material against the intended processed PCM at its output precision.
3. Check every internal cut, not only the file ends: guard samples, true peak, loudness and duration per block. For a blind repeat, require X to equal exactly one of two distinct candidates after decoding. Keep the answer out of user-facing labels and report the musical entrance within each take.