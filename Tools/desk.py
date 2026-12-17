"""Append-only local take and feedback records. This does not render or authorize audio."""

import argparse
import json
import re
from datetime import date
from pathlib import Path

from layout import ROOT

FIELDS = ("id", "date", "kind", "song", "take", "decision", "evidence", "diagnosis", "action", "next", "proof")
OUTCOMES = ("accepted", "failed", "revise", "inconclusive", "pending")


def validate(record):
    if not isinstance(record, dict) or record.get("kind") not in ("take", "feedback"):
        raise ValueError("Expected a take or feedback object")
    fields = FIELDS + (("parent", "quote", "outcome") if record["kind"] == "feedback" else ())
    for key in fields:
        v = record.get(key)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"Missing text: {key}")
    day = date.fromisoformat(record["date"]).isoformat()
    if not re.fullmatch(day + r"-[a-z0-9][a-z0-9_-]{0,88}", record["id"]):
        raise ValueError("Use YYYY-MM-DD-lowercase-slug with the event date")
    if record["kind"] == "feedback" and record["outcome"] not in OUTCOMES:
        raise ValueError(f"Expected outcome in {OUTCOMES}")
    if record["kind"] == "take" and any(k in record for k in ("parent", "quote", "outcome")):
        raise ValueError("Feedback belongs in its own event")
    if set(record) - set(fields):
        raise ValueError("Unexpected fields; keep other details in local evidence")
    return record


def load(directory):
    if directory.is_relative_to(ROOT):
        raise ValueError("Keep the private ledger outside PawMusic")
    records = {}
    for file in sorted(directory.glob("*.json")):
        if file.is_symlink() or file.resolve().parent != directory:
            raise ValueError("Unexpected linked event")
        item = validate(json.loads(file.read_text(encoding="utf-8")))
        if item["id"] != file.stem:
            raise ValueError(f"Event id does not match {file.name}")
        records[file.stem] = item
    for item in records.values():
        relation(item, records)
    return records


def relation(item, records):
    if item["kind"] == "feedback":
        take = records.get(item["parent"])
        if (not take or take["kind"] != "take" or take["date"] > item["date"]
                or (item["song"], item["take"]) != (take["song"], take["take"])):
            raise ValueError("Feedback must reference a matching existing take")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    brief = subs.add_parser("brief")
    brief.add_argument("directory", type=Path)
    brief.add_argument("--song")
    add = subs.add_parser("record")
    add.add_argument("directory", type=Path)
    add.add_argument("event", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "brief" and not directory.is_dir():
        parser.error("Ledger not found; check the project path")
    records = load(directory)
    if args.action == "record":
        item = validate(json.loads(args.event.read_text(encoding="utf-8")))
        relation(item, records)
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / (item["id"] + ".json")
        with file.open("x", encoding="utf-8") as handle:
            json.dump(item, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        if load(directory).get(item["id"]) != item:
            raise RuntimeError("Event read-back mismatch")
        print(item["id"])
        return
    by_take = {}
    for item in records.values():
        if item["kind"] == "feedback":
            by_take.setdefault(item["parent"], []).append(item)
    report = [dict(take=r, feedback=by_take.get(r["id"], [])) for r in records.values()
              if r["kind"] == "take" and (not args.song or args.song == r["song"])]
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
