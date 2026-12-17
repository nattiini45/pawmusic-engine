"""Offline, 48 kHz serial pickup paths and an authored-key contact return.

These are study paths, not approved tones. Supply a padded, isolated DI for
Amber, Heat or Speaker. Splice takes a clean authored keyboard print and a
MIDI contact score on the same timeline; output is the wet return alone.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import guitar
import palette
import perform
from guitar import S, eq, n, roll


def stage(x, drive, bias, hp, lp):
    power = signal.lfilter([.0013], [1, -.9987], np.abs(x))
    up = signal.resample_poly(drive * x / (1 + 1.8 * power), 4, 1)
    y = np.tanh(up + bias) - np.tanh(bias)
    y = roll(y, hp, "high", 1, 4 * S)
    y = roll(y, lp, "low", 2, 4 * S)
    return signal.resample_poly(y, 1, 4)[:len(x)]


def pickup(x, path):
    """One mono hand, no parallel clean split. No arrangement-specific rides."""
    if path == "Speaker":
        x = eq(roll(x, 32, "high"), 116, -2.3, .85)
        x = eq(eq(x, 660, 3.7, .85), 1720, 5.1, .62)
        x = stage(x, 11.8, .23, 31, 6800)
        x = eq(eq(x, 79, 2, .81), 268, -2.9, .85)
        x = eq(eq(x, 1180, 1.7, 1.1), 2830, -2.4, 1.7)
        return roll(x, 4640, "low", 3)
    x = eq(roll(x, 100, "high"), 330, -2.1, .85)
    x = eq(x, 2110, 3.8, .61)
    if path == "Amber":
        y = stage(x, 7.3, .14, 81, 9700)
        y = eq(eq(y, 1250, 1.7, .85), 3270, -2.2, 1.1)
        y = guitar.cabinet(y, "Left")
    elif path == "Heat":
        y = stage(x, 15.4, .225, 146, 8600)
        y = eq(eq(y, 790, -1.8, .85), 1960, 2.1, .85)
        y = stage(y, 2.35, -.18, 89, 7300)
        y = eq(guitar.cabinet(y, "Voice"), 3660, -3.3, 1)
    else:
        raise ValueError(path)
    return eq(eq(y, 465, 1.7, .64), 2790, -1.25, 1.2)


def splice(x, messages):
    """Two tape speeds and a moving phase-modulated course per contact.

    Use a sparse, deliberate contact score. Note-on time identifies both the
    recorded key and destination. Velocity controls effort; CC74 sets colour.
    No unrequested release triggers. Leave a rest for the next player's pick.
    """
    out = np.zeros((len(x), 2))
    u = np.arange(n(.307)) / S
    gate = np.exp(-.5 * ((u - .028) / .0082) ** 2)
    ring = palette.shape(np.exp(-np.maximum(u - .036, 0) / .082), .008, .023)
    colour = [64 / 127] * 16
    count = 0
    for msg in messages:
        if msg.type == "control_change" and msg.control == 74:
            colour[msg.channel] = msg.value / 127
        if msg.type != "note_on" or not msg.velocity:
            continue
        start = n(msg.time)
        if start < 0 or start + len(u) > len(x):
            raise ValueError("Pad the source through the last contact plus 307 ms")
        sample = palette.cut(x[start:start + n(.287)], 165, 9000)
        sample = palette.shape(sample, .002, .048)
        peak = np.max(np.abs(sample))
        if peak < 1e-5:
            raise ValueError("Silent contact; check MIDI alignment")
        sample /= peak
        f = 440 * 2 ** ((msg.note - 69) / 12)
        if f > 3000:
            raise ValueError("Choose a lower contact to leave room for overtones")
        cents = .00058 * (2 + 3 * np.cos(count * .73))
        for channel, side in enumerate((-1, 1)):
            index = np.maximum(0, u - .008) * S * (1 + side * cents * 1.65)
            head = np.arange(len(sample))
            grain = np.interp(index, head, sample, right=0)
            high = np.interp(2 * index, head, sample, right=0)
            phi = 2 * np.pi * (f * u * (1 + side * cents) + .09 * (1 - np.exp(-55 * u)))
            pm = np.sin(phi + (.16 + .48 * gate) * np.sin(2.001 * phi + .12 * side))
            pm += .44 * np.sin(2.002 * phi + .06 * side) + .16 * np.sin(4.998 * phi + .1)
            wave = ring * (.61 * grain + colour[msg.channel] * (.51 * high + .58 * pm))
            wave += gate * ring * .54 * np.sin(2 * phi)
            out[start:start + len(u), channel] += np.tanh(1.44 * wave) * (msg.velocity / 98) ** 1.17
        count += 1
    if not count:
        raise ValueError("No contact notes")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=("Speaker", "Heat", "Amber", "Splice"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--trim-db", type=float, default=-12)
    args = parser.parse_args()
    if (args.path == "Splice") != bool(args.contacts):
        parser.error("--contacts is required only for Splice")
    if args.output.suffix.lower() != ".wav" or not -90 <= args.trim_db <= 12:
        parser.error("use a new WAV output and trim between -90 and +12 dB")
    z, rate = sf.read(args.source, always_2d=True)
    if rate != S or z.shape[1] not in (1, 2) or not len(z) or not np.isfinite(z).all():
        parser.error("require finite 48 kHz mono/stereo input")
    if args.contacts:
        y = splice(z.mean(axis=1), perform.messages(args.contacts)[0])
    else:
        if z.shape[1] == 2 and not np.array_equal(z[:, 0], z[:, 1]):
            parser.error("supply a mono or dual-mono pickup; refusing a stereo fold-down")
        y = np.repeat(pickup(z[:, 0], args.path)[:, None], 2, axis=1)
    y *= guitar.scale(args.trim_db)
    if not np.isfinite(y).all() or y.shape != (len(z), 2) or np.max(np.abs(y)) == 0:
        raise ValueError("Invalid or silent return")
    with args.output.open("xb") as output:
        sf.write(output, y, S, format="WAV", subtype="FLOAT")
    print(args.path, y.shape, "peak", float(np.max(np.abs(y))))


if __name__ == "__main__":
    main()
