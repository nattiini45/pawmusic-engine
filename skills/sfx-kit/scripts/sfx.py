#!/usr/bin/env python3
"""CLI for the locally pinned Wyzowl SFX Kit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any

EVENTS = {"instant", "action-start", "move-peak", "arrival", "release"}


def kit_root() -> Path:
    env = os.environ.get("SFX_KIT_HOME")
    if not env:
        raise SystemExit("Set SFX_KIT_HOME to the approved, pinned SFX Kit folder.")
    return Path(env).resolve(strict=True)


def load_kit() -> tuple[Path, dict[str, Any]]:
    root = kit_root()
    raw = (root / "sounds.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "67f4debfc7077d15391a896bac71a5d12c5c596dc194564e6054a844a98c9726":
        raise SystemExit("Unexpected SFX catalogue; check the pinned revision.")
    data = json.loads(raw)
    for item in data["sounds"]:
        path = (root / item["file"]).resolve()
        if not path.is_relative_to(root / "sounds") or path.suffix.lower() != ".wav":
            raise SystemExit("Unexpected SFX path")
    return root, data


def by_id(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {sound["id"]: sound for sound in data["sounds"]}


def get_sound(data: dict[str, Any], sound_id: str) -> dict[str, Any]:
    try:
        return by_id(data)[sound_id]
    except KeyError:
        raise SystemExit(f"Unknown sound id: {sound_id}")


def search_blob(sound: dict[str, Any]) -> str:
    fields = [
        sound["id"], sound["name"], sound["category"], sound["description"],
        sound.get("character", ""), *sound.get("tags", []), *sound.get("use_for", []),
        *sound.get("avoid_for", []), *sound.get("variant", {}).values(),
    ]
    return " ".join(str(field) for field in fields).lower()


def compact(sound: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": sound["id"],
        "name": sound["name"],
        "category": sound["category"],
        "description": sound["description"],
        "use_for": sound.get("use_for", []),
        "avoid_for": sound.get("avoid_for", []),
        "duration": sound["duration"],
        "sync": sound["sync"],
        "fits_seconds": sound.get("fits_seconds"),
        "level": sound["level"],
        "under_voiceover_db": sound["under_voiceover_db"],
        "adapt": sound["adapt"],
        "tuning": sound.get("tuning"),
        "pairs_with": sound.get("pairs_with", []),
        "character": sound.get("character"),
    }


def cmd_categories(args: argparse.Namespace) -> None:
    _, data = load_kit()
    rows = [{"id": c["id"], "title": c["title"], "count": c["count"], "description": c["description"]} for c in data["categories"]]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['id']:<22} {row['count']:>3}  {row['title']} — {row['description']}")


def cmd_search(args: argparse.Namespace) -> None:
    _, data = load_kit()
    tokens = " ".join(args.query).lower().split()
    if not tokens:
        raise SystemExit("Search query cannot be empty.")
    scored: list[tuple[int, dict[str, Any]]] = []
    for sound in data["sounds"]:
        if args.category and sound["category"] != args.category:
            continue
        blob = search_blob(sound)
        score = sum(1 for token in tokens if token in blob)
        if score:
            scored.append((score, sound))
    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    rows = [compact(sound) for _, sound in scored[: args.limit]]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif not rows:
        print("No matches.")
    else:
        for row in rows:
            fits = f" fits={row['fits_seconds'][0]:g}–{row['fits_seconds'][1]:g}s" if row["fits_seconds"] else ""
            print(f"{row['id']:<34} {row['duration']:>6.3f}s{fits}  {row['description']}")


def cmd_show(args: argparse.Namespace) -> None:
    _, data = load_kit()
    rows = [get_sound(data, sound_id) for sound_id in args.ids]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for row in rows:
            print(json.dumps(row, indent=2, ensure_ascii=False))


def checked_rate(sound: dict[str, Any], rate: float) -> None:
    low, high = sound["adapt"]["rate"]
    if rate <= 0:
        raise SystemExit("Rate must be greater than zero.")
    if not (low - 1e-9 <= rate <= high + 1e-9):
        raise SystemExit(f"Rate {rate:g} is outside {sound['id']}'s allowed range {low:g}–{high:g}.")


def cmd_place(args: argparse.Namespace) -> None:
    _, data = load_kit()
    sound = get_sound(data, args.id)
    if args.expect and sound["sync"]["meets"] != args.expect:
        raise SystemExit(
            f"{sound['id']} meets {sound['sync']['meets']!r}, not {args.expect!r}."
        )
    rate = args.rate if args.rate is not None else 1.0
    checked_rate(sound, rate)
    sync_at = sound["sync"]["at"] / rate
    raw_start = args.at - sync_at
    duration = sound["duration"] / rate
    trim_seconds = max(0.0, -raw_start)
    result = {
        "id": sound["id"],
        "file": sound["file"],
        "event_time": args.at,
        "event_kind": sound["sync"]["meets"],
        "rate": rate,
        "sync_at_file_seconds": sound["sync"]["at"],
        "sync_at_timeline_seconds": sync_at,
        "raw_start": round(raw_start, 6),
        "timeline_start": round(max(0.0, raw_start), 6),
        "trim_start_seconds": round(trim_seconds, 6),
        "timeline_end": round(max(0.0, raw_start + duration), 6),
        "body_start": round(max(0.0, raw_start + sound["timing"]["onset"] / rate), 6),
        "body_end": round(max(0.0, raw_start + sound["timing"]["body_end"] / rate), 6),
        "gain_db": sound["under_voiceover_db"] if args.voiceover else 0,
        "gain_reason": "under_voiceover_db" if args.voiceover else "file level",
        "avoid_for": sound.get("avoid_for", []),
    }
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"{sound['id']}: start={result['timeline_start']:.3f}s", end="")
        if trim_seconds:
            print(f" trim_start={trim_seconds:.3f}s", end="")
        print(f" end={result['timeline_end']:.3f}s sync={args.at:.3f}s gain={result['gain_db']:g}dB")


def cmd_fit(args: argparse.Namespace) -> None:
    _, data = load_kit()
    sound = get_sound(data, args.id)
    if "span_seconds" not in sound:
        raise SystemExit(f"{sound['id']} has no span_seconds; choose a sibling whose length fits.")
    if args.seconds <= 0:
        raise SystemExit("Target seconds must be greater than zero.")
    rate = sound["span_seconds"] / args.seconds
    checked_rate(sound, rate)
    result = {
        "id": sound["id"],
        "target_seconds": args.seconds,
        "span_seconds": sound["span_seconds"],
        "rate": rate,
        "allowed_rate": sound["adapt"]["rate"],
        "pitch_changes": True,
        "tuning": sound.get("tuning"),
    }
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"{sound['id']}: rate={rate:.6f} for {args.seconds:.3f}s (allowed {result['allowed_rate'][0]:g}–{result['allowed_rate'][1]:g})")


def cmd_path(args: argparse.Namespace) -> None:
    root, data = load_kit()
    sound = get_sound(data, args.id)
    print((root / sound["file"]).resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_verify(args: argparse.Namespace) -> None:
    root, data = load_kit()
    errors: list[str] = []
    sounds = data["sounds"]
    ids = [sound["id"] for sound in sounds]
    if len(ids) != len(set(ids)):
        errors.append("duplicate sound ids")
    if len(sounds) != 320:
        errors.append(f"expected 320 sounds, found {len(sounds)}")
    expected_files = {sound["file"] for sound in sounds}
    actual_files = {str(path.relative_to(root)).replace("\\", "/") for path in (root / "sounds").rglob("*.wav")}
    for missing in sorted(expected_files - actual_files):
        errors.append(f"missing file: {missing}")
    for extra in sorted(actual_files - expected_files):
        errors.append(f"unlisted file: {extra}")
    for category in data["categories"]:
        count = sum(1 for sound in sounds if sound["category"] == category["id"])
        if count != category["count"]:
            errors.append(f"category {category['id']}: metadata count {category['count']} != records {count}")
    checked = 0
    for sound in sounds:
        path = root / sound["file"]
        if not path.is_file():
            continue
        try:
            with wave.open(str(path), "rb") as wav:
                channels = wav.getnchannels()
                sample_width = wav.getsampwidth()
                sample_rate = wav.getframerate()
                duration = wav.getnframes() / sample_rate
            if sample_rate != data["format"]["sample_rate"]:
                errors.append(f"{sound['id']}: sample rate {sample_rate}")
            if sample_width * 8 != data["format"]["bit_depth"]:
                errors.append(f"{sound['id']}: bit depth {sample_width * 8}")
            if channels != sound["channels"]:
                errors.append(f"{sound['id']}: channels {channels} != {sound['channels']}")
            if abs(duration - sound["duration"]) > 0.002:
                errors.append(f"{sound['id']}: duration {duration:.6f} != {sound['duration']}")
            if args.hashes:
                actual_hash = sha256(path)
                if actual_hash != sound["sha256"]:
                    errors.append(f"{sound['id']}: sha256 mismatch")
            checked += 1
        except (wave.Error, EOFError, OSError) as exc:
            errors.append(f"{sound['id']}: cannot read WAV: {exc}")
    result = {
        "ok": not errors,
        "kit_root": str(root),
        "version": data["version"],
        "sounds": len(sounds),
        "files_checked": checked,
        "hashes_checked": checked if args.hashes else 0,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"{'OK' if result['ok'] else 'FAILED'}: {checked}/{len(sounds)} WAVs, {result['hashes_checked']} hashes, {len(errors)} errors")
        for error in errors[:50]:
            print(f"- {error}")
        if len(errors) > 50:
            print(f"... and {len(errors) - 50} more")
    if errors:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    categories = sub.add_parser("categories", help="List categories.")
    categories.add_argument("--json", action="store_true")
    categories.set_defaults(func=cmd_categories)

    search = sub.add_parser("search", help="Search semantic metadata.")
    search.add_argument("query", nargs="+")
    search.add_argument("--category")
    search.add_argument("--limit", type=int, default=12)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)

    show = sub.add_parser("show", help="Show full records.")
    show.add_argument("ids", nargs="+")
    show.add_argument("--json", action="store_true")
    show.set_defaults(func=cmd_show)

    place = sub.add_parser("place", help="Calculate placement from a sync point.")
    place.add_argument("id")
    place.add_argument("--at", type=float, required=True, help="Event time in seconds.")
    place.add_argument("--rate", type=float)
    place.add_argument("--expect", choices=sorted(EVENTS))
    place.add_argument("--voiceover", action="store_true")
    place.add_argument("--json", action="store_true")
    place.set_defaults(func=cmd_place)

    fit = sub.add_parser("fit", help="Calculate rate for an exact moment length.")
    fit.add_argument("id")
    fit.add_argument("--seconds", type=float, required=True)
    fit.add_argument("--json", action="store_true")
    fit.set_defaults(func=cmd_fit)

    path = sub.add_parser("path", help="Print the absolute WAV path.")
    path.add_argument("id")
    path.set_defaults(func=cmd_path)

    verify = sub.add_parser("verify", help="Verify catalogue, WAVs and optional hashes.")
    verify.add_argument("--hashes", action="store_true")
    verify.add_argument("--json", action="store_true")
    verify.set_defaults(func=cmd_verify)
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args()
    handler = args.func
    if not callable(handler):
        parser.error("Missing command handler")
    handler(args)


if __name__ == "__main__":
    main()
