# PawMusic Studio • Windows x64

A checkout now has its own recovery path. The code, install recipe and SHA-256 pins live in Git. Large private inputs live in the [studio-win64-v1 release](https://github.com/nattiini45/pawmusic/releases/tag/studio-win64-v1). Other packages come directly from their publishers. Playback is local. No global VST scan, machine-wide DAW installation, workstation backup or subscription is required.

## First run

Use a short, writable path on a local disk with at least 12 GB free. The checkout must be trusted: the setup command will run the pinned host and plugins. Obtain [Git](https://git-scm.com/download/win), [GitHub CLI](https://cli.github.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/) and [64-bit 7-Zip](https://www.7-zip.org/). Windows includes `curl.exe`. Put 7-Zip on PATH or use the standard Program Files location. Sign into GitHub CLI with read access to this private repo. Do not paste credentials into scripts. In PowerShell, from a parent directory:

```powershell
gh repo clone nattiini45/pawmusic studio -- --branch studio-win64-v1
cd studio
.\setup.cmd
```

The tag pins this version. In an existing checkout **containing this feature** skip cloning; do not install over a legacy `.runtime` or an operator's `.venv`. Unset `PAWMUSIC_HOME`. `setup.cmd` creates a local Python 3.12.13 environment using [hashed wheel requirements](locks/studio-wheels.txt), fills `work/downloads`, verifies the runtime and runs an offline signal test. A repeat on its own environment rechecks the rack and prints a fresh test instead of replacing files. No prompt accepting licences is automated.

`PASS: studio signal path` means each of nine VST3s produced non-silent stereo audio and five banks played through sfizz. The test drives Amber and Speaker, renders both Dragonfly returns, writes six equal-length faders to `studio.mmp`, renders in LMMS and compares **all** samples and tail padding to the stem sum (tolerance `5e-5`). Omitting the Amber fader must fail that comparison. It peak-scales and limits the bounce, writes 24-bit FLAC and decodes it back. See `work/studio-proof-*/proof.json`, `master.flac`, `bounce.wav` and `stems/`. These are generated test notes, not a listening verdict, loudness target or song. LMMS edits printed tracks, not live VST3 instances. Keep the directory together; moving it breaks absolute paths in the MMP.

## First prints

In PowerShell, from that checkout:

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -B Tools/paw.py studio check
& $p -B Tools/paw.py perform list
$demo = (Get-ChildItem work -Directory -Filter 'studio-proof-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $p -B Tools/studio.py open "$demo\studio.mmp"
```

Or print a single pickup through a serial amp and a separate wet room. Use new output names; leave silence in the MIDI for tails. Replace the diagnostic score with your own when ready.

```powershell
& $p -B Tools/paw.py perform play Breaker "$demo\Spanish.mid" "$demo\DI.wav" --preset BreakerDI
& $p -B Tools/paw.py machines Amber "$demo\DI.wav" "$demo\Amp.wav"
& $p -B Tools/paw.py perform chain Hearth "$demo\Amp.wav" "$demo\Room.wav"
```

Use **Amp and Room**, not DI as a second dry player. For bass try Axle → Speaker, or Walnut. Copper has its own amp. Pick a voice by articulation, not by whether it is newest. See the [Producer upgrade](workflows/producer-upgrade/README.md) for controlled comparisons and `verify_rack.py --cedar --ixox` for broader checks.

## What comes from where

| Source | Installed or linked |
| --- | --- |
| [LMMS 1.2.2](https://github.com/LMMS/lmms/releases/tag/v1.2.2) | Official win64 installer extracted with 7-Zip, **never executed**. Only locked runtime members, not the uninstaller, installer helpers or demo projects. |
| [sfizz 1.2.3](https://github.com/sfztools/sfizz/releases/tag/1.2.3) and [Dragonfly 3.2.10](https://github.com/michaelwillis/dragonfly-reverb/releases/tag/3.2.10) | Publisher ZIPs. Native SFZ playback and Room/Hall VST3; Hearth and Longhall are wet-only chains. |
| [DPF source](https://github.com/DISTRHO/DPF/tree/4238e1c7f0351bbe488d79f0899c540543ac7583) | Locked headers, sources, utilities and notices from the exact commit; restored to the original Windows line endings. |
| Release: `studio-banks-v1.zip` | FreePats upright, Spanish and direct electric guitar; selected VSCO 2 CE orchestra. SFZ maps live beside samples under `.runtime`. |
| Release: `studio-acoustic-v1.zip` | Meta nylon guitar, FreePats finger/picked bass, VSCO flute and VCSL recorder build sources. No embedded repository metadata. |
| Release: `studio-sources-v1.zip` | Shinyguitar, Swagbass and Ixox Flute. Supplied under `.runtime/Sources` and staged for the CLI under `build/Sources`; no separate hunting or staging. |
| Release: `studio-instruments-v1.zip` | Prebuilt Copper, Cedar, Willow, Walnut, Maple, Lark, Pipit, Breaker and Axle, plus Copper's Airwindows build input and notices. No compiler needed to play. |

See the [licences and credits](THIRD_PARTY.md), [vendor and bank sources](sources.json), [archive and plugin pins](studio.lock.json), [base file hashes](runtime.lock.json), [acoustic hashes](locks/acoustic-v1.lock.json) and the [selection logic](Tools/studio_dist.py). The installer does not trust a filename or a release tag by itself.

## Optional, not in the release

- **Flint** embeds [Karoryfer Emilyguitar](https://shop.karoryfer.com/pages/free-emilyguitar). Royalty-free music use is not a grant to repackage the library. If entitled, place the [original v1.001 ZIP](https://github.com/sfzinstruments/karoryfer.emilyguitar/releases/download/v1.001/Karoryfer.Emilyguitar.v1.001.zip) unchanged at `.runtime/Flint/Source/emily.zip`. With [MSYS2 UCRT64](https://www.msys2.org/) `g++` and `objcopy` on PATH, run the checkout Python with `-B Tools/instruments.py build Flint`, then `-B Tools/instruments.py install Flint` after the probe succeeds. The build checks the archive pin before reading samples. Keep it local.
- **[Valhalla Supermassive](https://valhalladsp.com/shop/reverb/valhalla-supermassive/)** is proprietary. For historical Halo/Orbit get the matching Windows VST3 4.0.0 from the vendor; set `PAWMUSIC_SUPERMASSIVE` to the actual plugin file if necessary. `Tools/space.py` checks the pinned build. `Tools/guitar.py` needs **both** Flint and this effect. There is no silent substitution. Hearth/Longhall are alternatives, not replicas.
- **[SFX Kit](https://github.com/wyzowl/sfx-kit/tree/92780e7ab0cdfb557497a988089c47f46e8c7412)** is separate optional Foley; see [SFX workflow](skills/sfx-kit/SKILL.md). [Model weights](workflows/open-weight-models/README.md), remote workers and music projects are not studio dependencies.

## Offline, troubleshooting and recovery

- To see every filename, URL, byte count and hash before installation run `python -B Tools/paw.py studio plan` with Python 3.12; it uses only the standard library. If a browser is easier, get the four release ZIPs and four official downloads listed there. Save the DPF commit archive as `DPF.zip`. Supply the folder with `setup.cmd --cache "D:\PawCache" --offline`. Offline here applies to **studio archives**; provision Python and wheels first, or also set `UV_OFFLINE=1` with a populated uv cache. Private release downloads use the user's `gh` session only. A complete verified cache requires no `gh`.
- For a separately managed environment, provision 64-bit Python 3.12.13 and the packages pinned in `requirements.txt` without modifying another environment. Run that interpreter with `-B Tools/paw.py studio install` instead of `setup.cmd`. `studio check` verifies installed files; `studio prove` rechecks and produces another test. No network is needed for either. `studio install` also accepts `--cache` and `--offline`.
- Pin mismatch? Do not run that file or lower the check. Move the suspect cache file aside yourself and retry from a verified source. GitHub-generated source ZIPs can change; compare the commit and every extracted member before approving any new lock. For 404 check repo access and the release tag. For Windows DLL dependency errors see the [Microsoft x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). DPF may log active-component assertions on teardown. Check the signal receipt, not just process exit.
- `.runtime` is promoted only after verification. An interrupted install can leave verified cache entries or staged `build/Sources` folders, which are checked before reuse. An interrupted proof leaves a checked rack: rerun `studio prove`. For rollback switch back to your untouched prior checkout; never overlay the two profiles. The old `restore.py check`, `samples.py check acoustic-v1` and `tests/accept.py` target the **historical** archive, including files intentionally absent here.

## Maintaining the distribution

Build each voice with `Tools/instruments.py build NAME` in a clean build tree. `perform` prefers installed versions over fresh builds; the build probe opens the new file directly. With approved inputs staged and `PAWMUSIC_HOME` unset, `Tools/package_studio.py NEW_DIRECTORY` reads the probed `.latest` pointers and the file allowlists. It writes the four ZIPs and candidate lock **outside Git**, never uploads. Review rights, notices, file set and digests before cutting a new version. Update the version constants and asset names together, commit the reviewed lock, use a new immutable tag and test a fresh clone from the actual release. Do not replace v1 assets. Rebuild the wheel lock with `uv pip compile --no-header --generate-hashes --only-binary :all: --python-version 3.12.13 --python-platform x86_64-pc-windows-msvc requirements.txt` when pins change.
