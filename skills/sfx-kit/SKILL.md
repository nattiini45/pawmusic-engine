---
name: sfx-kit
description: "Use when choosing, placing or mixing SFX Kit sounds."
version: 1.0.0
author: Argus
license: MIT
metadata:
  hermes:
    tags: [audio, sfx, video, games, workflow]
    related_skills: [producer-desk, pawmusic-studio]
---

# SFX Kit

## When to Use

Use this skill when a task needs a short sound effect for UI, motion graphics, video, an interface, a transition or a game's non-core audio layer, or when an agent must choose, time, fit or mix a sound from the local SFX Kit catalogue.

Use the locally pinned Wyzowl SFX Kit as a searchable, timed and level-matched sound library. The kit contains 320 CC0 WAV effects with semantic metadata, sync points, fit ranges, loudness and voiceover guidance.

## Local source

- Set `SFX_KIT_HOME` to an approved checkout at the pinned revision. Nothing here downloads assets or changes a shared installation.
- Upstream: https://github.com/wyzowl/sfx-kit
- Pinned commit: `92780e7ab0cdfb557497a988089c47f46e8c7412`
- Licence: CC0-1.0; credit is optional.
- Read `GUIDE.md`, `catalogue.md` and `sounds.schema.json` in the kit root when a case falls outside the CLI.

## Workflow

1. **Verify once per host:** `python scripts/sfx.py verify --hashes`. This checks the catalogue, files, WAV format, durations and SHA-256 values.
2. **Describe the event, not the sound.** Search by what happens: `python scripts/sfx.py search "message arrives"`, `search "card slides in"`, or `search "success" --category notifications`.
3. **Read the candidate:** `python scripts/sfx.py show notification-message-in-soft`. Check `use_for`, `avoid_for`, `fits_seconds`, `tuning`, `pairs_with` and `under_voiceover_db` before choosing.
4. **Place by the sync point:** `python scripts/sfx.py place notification-message-in-soft --at 2.3 --expect instant`. Use the returned timeline start, not the file start. If the start is negative, the command returns the trim needed.
5. **Fit only inside the allowed range:** `python scripts/sfx.py fit data-countup-medium --seconds 1.2`. Rate changes pitch; tuned sounds commonly forbid rate changes.
6. **Mix from the metadata:** files share one loudness scale. Apply `under_voiceover_db` only where the sound body overlaps speech. Respect `avoid_for` warnings for bass-heavy or noisy sounds that mask voices.
7. **Copy the asset:** `python scripts/sfx.py path <id>` prints the absolute WAV path. Keep the original immutable; render, trim, fade or process a copy in the project.

## Commands

```bash
python scripts/sfx.py categories
python scripts/sfx.py search "button pressed" --limit 8
python scripts/sfx.py show click-button-medium
python scripts/sfx.py place click-button-medium --at 4.2 --expect instant --voiceover
python scripts/sfx.py fit whoosh-medium-soft --seconds 0.6
python scripts/sfx.py path click-button-medium
python scripts/sfx.py verify --hashes
```

Add `--json` to `search`, `show`, `place`, `fit` or `verify` for machine-readable output.

## Placement rules

- `start = event_time - sync.at / rate` is the one universal rule.
- `sync.at` is not always `timing.peak`: gestures anchor at their start, sequences at their first event, and builds at their arrival.
- A negative start means trim that many seconds from the file beginning; the sync point still lands on the event.
- Rate changes divide every time by the rate. Do not exceed `adapt.rate`.
- Cuts inside a sound need short fades (normally 10–50 ms; longer for long tails) to avoid clicks.

## Use boundaries

- This kit is strongest for UI, motion graphics, transitions, notifications, Foley-like props and short cinematic accents.
- It is not a replacement for bespoke combat, creature, weapon, footsteps or environmental game SFX. Use it there only as a deliberate stylistic layer.
- Tuned effects are in C major / C major pentatonic; check the project key before layering them with music.
- Do not claim a sound was auditioned unless it was actually listened to. Metadata can rank candidates; ears make the final choice.
