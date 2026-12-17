# Local sample banks and plug-ins for orchestral parts

This is a candidate inventory, not evidence that these banks are installed. Check local licences and the PawMusic source locks. Ixox is optional; read THIRD_PARTY.md before using it.
Check the banks here before inventing a substitution or folding an instrument
into a neighbouring part.

| Instrument | Bank | Licence | Notes |
| --- | --- | --- | --- |
| Spanish / classical acoustic guitar | FreePats Spanish Classical Guitar | CC0 | Fingerpicked styles, direct bridge. |
| Upright piano | FreePats Upright Piano KW | CC0 | Keys resolve via `pitch_keycenter` or `key`. |
| Electric guitar | FreePats Electric Guitar FSBS | CC0 | Direct bridge; used by the electric-lead work. |
| Violin, viola, cello, percussion | Versilian Studios Chamber Orchestra CE | CC0 | Bowed bed and low foundation. |
| Flute | Ixox Flute (Xavier Hosxe) | **CC BY 4.0** | Wooden/breathy tone. Legato via CC64, vibrato via CC1. |
| Bass | FreePats Finger Bass YR / Picked Bass YR | CC0 | Two articulations of the same instrument. |

Plug-ins in the same rack: Dragonfly Room and Hall VST3 (`Contents/x86_64-win/*.vst3`,
Pedalboard on this build). Dragonfly Hall `low_cut_hz` tops out at 200 Hz here.

## Pitfalls

- **Check the licence, not just the bank.** Most of these banks are CC0, but the
  Ixox Flute is CC BY 4.0: any delivery that uses it must carry attribution to
  Xavier Hosxe and the CC BY 4.0 notice. Keep the licence facts with the
  project so a later release does not ship an uncredited flute.
- **FreePats and VSCO have no bass instrument family beyond the FreePats
  basses.** If a reconstruction needs a distinct bass and no separate bass is
  audible in the reference, do not add one — the guitar and cello can carry the
  low foundation.
- **Verify the sample key mapping** per bank: SFZ groups resolve by
  `pitch_keycenter` or `key`, and a missing `pitch_keycenter` defaults to C4.
