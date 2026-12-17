# Third-party material and restore boundaries

Private workstation use. The repository holds integration code and a manifest, not a licence to redistribute instruments, sample packs or installers. Keep each upstream notice with the corresponding runtime. Check [sources.json](sources.json) for the recorded releases, commits and digests; [runtime.lock.json](runtime.lock.json) is authoritative for the local files, not a download list.

| Component | Role and provenance |
| --- | --- |
| [LMMS 1.2.2](https://github.com/LMMS/lmms/releases/tag/v1.2.2) | Windows mixer and offline render. Its bundled plugins and content carry their own notices. |
| [sfizz 1.2.3](https://github.com/sfztools/sfizz/releases/tag/1.2.3) | SFZ playback through its native library. |
| [FreePats](https://freepats.zenvoid.org/) | Upright Piano KW, Spanish Classical Guitar and FSBS electric guitar direct. Copper builds its bank from the direct samples. See the bank notices, including `Copper/Licenses/FreePats.txt`. |
| [VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE) | Selected orchestral samples and maps; `VSCO-CE/LICENSE` (CC0). Not the full library. |
| [Meta Open Sound](https://github.com/facebookincubator/Meta-open-sound) | Meta Nylon Guitar: 348 recordings, six strings, one fingered and two picked touches; `Guitar/Meta-Nylon-Guitar/LICENSE` (CC0 1.0). Cedar builds its bank from them. |
| [FreePats Finger Bass YR and Picked Bass YR](https://freepats.zenvoid.org/) | Yamaha RBX samples by Andrea Biasior, version 2019-09-30; `Bass/FreePats-ElectricBass-YR/LICENSE.txt` (CC0 1.0). Walnut builds its bank from them. |
| [VCSL](https://github.com/sgossner/VCSL) | Baroque tenor recorder, sustains; `Willow/Source/Recorder/provenance.json` records the commit and every file (CC0 1.0). One of Willow's bodies. |
| VSCO 2 CE flute and strings | Flute without vibrato for Willow (`Willow/Source/Flute`, `Willow/Source/LICENSE`), section strings for Maple (`VSCO-CE/Strings`); CC0 1.0. |
| [Emilyguitar](https://shop.karoryfer.com/pages/free-emilyguitar) | Played and mapped by D. Smolken, copyright 2014 Karoryfer Lecolds. The readme permits royalty-free use. Flint embeds a processed bank. No assumption of permission to distribute the samples or binary. See `Flint/Emilyguitar.txt`. |
| [Shinyguitar](https://github.com/sfzinstruments/karoryfer.shinyguitar/tree/57243cca85277dbcc120ce17c6178032f93c80f3) | Karoryfer Lecolds, archtop, magnetic pickup only (CC0 1.0). Breaker uses recorded notes only. Per-file digests in `plugins/Breaker/samples.json`; retain the upstream LICENSE with the local bank. |
| [Swagbass](https://github.com/sfzinstruments/karoryfer.swagbass/tree/9d10fcae71af1975988ddecd5af1c95d372c7355) | Karoryfer Lecolds, Ibanez BTB-400QM, neck pickup only (CC0 1.0). Axle uses recorded notes only. Per-file digests in `plugins/Axle/samples.json`; retain the upstream LICENSE with the local bank. |
| [SFX Kit](https://github.com/wyzowl/sfx-kit/tree/92780e7ab0cdfb557497a988089c47f46e8c7412) | Wyzowl, CC0 1.0 sound effects. Optional external data only; the local catalogue helper checks the LF-normalized manifest and individual WAV hashes. |
| [Ixox Flute](https://github.com/sfzinstruments/Ixox.Flute/tree/0cc54468bb0d2d9b32921958585caad65ba8df21) | Xavier Hosxe; SFZ/FLAC conversion by kinwie. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only hashes in Git. The private release carries the credited selection described below. |
| [DPF](https://github.com/DISTRHO/DPF) | Instrument framework. Keep its LICENSE and LICENSING.md, including the format-specific guidance. |
| [Airwindows Cabs](https://github.com/airwindows/airwindows) | Cabinet source used by the Copper bank builder. Notice below. |
| [Dragonfly 3.2.10](https://github.com/michaelwillis/dragonfly-reverb/releases/tag/3.2.10) | Room and Hall VST3 effects. |
| [Valhalla Supermassive 4.0.0](https://valhalladsp.com/shop/reverb/valhalla-supermassive/) | Proprietary external VST3. Not in Git or the recovery archive. Obtain the matching Windows version from the vendor; preserve the installation. |
| Python packages | [Pinned versions](requirements.txt) include Pedalboard for offline hosting. Package metadata and notices are installed with the environment. |

## Portable studio release

[Windows setup](STUDIO.md) uses the upstream Windows packages and DPF directly. Neither those installers nor the historical workstation archives are re-hosted. The private release is a selection of locked data, not a general grant of redistribution rights. Keep accompanying notices when moving material:

- `banks` and `acoustic`: the CC0 FreePats, VSCO 2 CE, Meta and VCSL selections above. Source folders retain their licence texts; see [source commits and upstream downloads](sources.json).
- `sources`: Shinyguitar and Swagbass pickup recordings (CC0; flattened filenames); **Ixox Flute by Xavier Hosxe, SFZ/FLAC conversion by kinwie**, [source](https://github.com/sfzinstruments/Ixox.Flute/tree/0cc54468bb0d2d9b32921958585caad65ba8df21), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Text line endings normalized to LF; media unchanged. Keep `Sources/Ixox/README.md` and `LICENSE`. No Ixox data embedded in the plugins.
- `instruments`: PawMusic Windows VST3 builds using DPF (ISC, copyright Filipe Coelho, see `Copper/Licenses/DPF.txt`), CC0 bank inputs or generated tables. Copper also uses Airwindows Cabs (MIT, `Copper/air/LICENSE`); it does not depend on Emilyguitar. No Flint, Supermassive, SFX Kit, private sessions or installer bytes in these packs.

## Airwindows

MIT License

Copyright (c) 2018 Chris Johnson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## DPF

Copyright (C) 2012-2025 Filipe Coelho <falktx@falktx.com>

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR
OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
