"""Names, types and values of a hosted plug-in's parameters.

Songs store parameters by these names and values, so the rules here are part of the song format:
a name is the lower-cased title (plus the unit), a type comes from the texts the plug-in shows over
its range, and a value picks the raw position whose text is nearest to it. tests/plugin_host.py pins
them; change them only with a migration for stored songs.

Beside a name a song keeps the plug-in's own fixed number for the knob (param_ids), which decides:
the name is what people read, and a maker may change it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from layout import D

_log = logging.getLogger(__name__)
_NUMBERED = re.compile(r"#([0-9]+)$")

STEPS = 1000
_SUFFIXES = ("x", "%", "*", ",", ".", "hz", "ms", "sec", "seconds", "db", "dbtp")
_TRUE_WORDS = frozenset(("on", "yes", "true", "enabled"))
_LEADING_NUMBER = re.compile(r"-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def key_for(title: str, units: str) -> str:
    name = f"{title} {units}" if units and not units.startswith(":") else title
    name = name.lower().replace("#", " sharp ").replace("\u266f", " sharp ").replace("\u266d", " flat ")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def parse_number(text: str) -> tuple[float, str | None] | None:
    """(value, unit) of a parameter text such as "-6.0 dB" or "1.2kHz", or None when it is not a number."""
    text = text.strip()
    if text.lower().endswith("khz"):
        try:
            return float(text[:-3].strip()) * 1000.0, text[-2:]
        except ValueError:
            return None
    rest = text
    while suffix := next((s for s in _SUFFIXES if rest.lower().endswith(s)), None):
        rest = rest[: -len(suffix)].rstrip()
    try:
        return float(rest), text[len(rest):].strip() or None
    except ValueError:
        return None


def _guess(text: str) -> float:
    """The position a text stands for when the plug-in cannot read it: its digits, dots and minus signs."""
    found = _LEADING_NUMBER.match(re.sub(r"[^0-9.\-]", "", text))
    return float(found.group()) if found else 0.0


class Param:
    """One parameter. texts() returns what the plug-in shows at 0, 1/1000 ... 1; it is asked once, when first needed."""

    def __init__(self, index: int, title: str, units: str, texts: Callable[[int], list[str]]):
        self.index, self.name, self.units = index, title, units
        self.key = key_for(title, units)
        self._texts = texts

    def __getattr__(self, name: str) -> Any:
        if name not in ("type", "label", "valid_values", "min_value", "max_value", "_ranges"):
            raise AttributeError(name)
        self._read()
        return getattr(self, name)

    def _read(self) -> None:
        texts = self._texts(self.index)
        starts = [i for i, text in enumerate(texts) if i == 0 or text != texts[i - 1]]
        runs = [texts[i] for i in starts]
        spans = [(start / STEPS, end / STEPS) for start, end in zip(starts, starts[1:] + [STEPS])]
        numbers = [parse_number(text) for text in runs]
        label = None
        if all(number is not None for number in numbers):
            self.type, values = float, [number[0] for number in numbers]
            units = {number[1] for number in numbers}
            label = units.pop() if len(units) == 1 else None
        elif len(runs) == 2 and any(text.lower() in _TRUE_WORDS for text in runs):
            self.type, values = bool, [text.lower() in _TRUE_WORDS for text in runs]
        else:
            self.type, values = str, runs
        self.label = self.units or label
        self.valid_values = values
        self.min_value = min(values) if self.type is not str else None
        self.max_value = max(values) if self.type is not str else None
        self._ranges = dict(zip(values, spans))

    def value(self, raw: float, text: str) -> Any:
        """The value shown for this raw position; text is what the plug-in shows there."""
        if self.type is bool:
            return raw >= 0.5
        if self.type is float:
            number = parse_number(text)
            return raw if number is None else number[0]
        return text

    def raw_for(self, value: Any, parse: Callable[[int, str], float | None]) -> float:
        """The raw position for a value given by a song; parse asks the plug-in to read a text."""
        kind = self.type
        if kind is bool:
            if not isinstance(value, bool):
                raise ValueError(f"Value received for parameter '{self.key}' ({value!r}) should be a boolean, "
                                 f"but got an object of type: {type(value)}")
            return 1.0 if value else 0.0
        if kind is float:
            number = self._number(value)
            label = self.label or ""
            if number < self.min_value or number > self.max_value:
                raise ValueError(f"Value received for parameter '{self.key}' ({number}) is out of range "
                                 f"[{self.min_value}{label}, {self.max_value}{label}]")
            target = min(self._ranges, key=lambda known: abs(known - number))
            text = str(number)
        else:
            text = target = str(value)
            if text not in self._ranges:
                raise ValueError(f"Value received for parameter '{self.key}' ('{text}') not in list of valid values: "
                                 f"{self.valid_values}")
        start, end = self._ranges[target]
        answer = parse(self.index, text)
        raw = _guess(text) if answer is None else answer
        return raw if start <= raw <= end else start

    def _number(self, value: Any) -> float:
        if not isinstance(value, str):
            return float(value)
        label = self.label
        try:
            return float(value[: -len(label)] if label and value.endswith(label) else value)
        except ValueError:
            suffix = f" (with the optional suffix '{label}')" if label else ""
            raise ValueError(f"Value received for parameter '{self.key}' ('{value}') must be a number or a string{suffix}") from None


def number_in(name: str) -> int | None:
    """The fixed number a name like "level#4021" ends in, which reaches a knob with a shared title."""
    found = _NUMBERED.search(name)
    return int(found.group(1)) if found else None


def by_number(described: list[tuple[str, str]], numbers: list[int], named: dict[str, Param],
              texts: Callable[[int], list[str]]) -> dict[int, Param]:
    """{fixed number: Param} for every parameter, also those no name reaches."""
    reachable = {param.index: param for param in named.values()}
    return {number: reachable.get(index) or Param(index, *described[index], texts)
            for index, number in enumerate(numbers)}


def _known_file(binary: Path) -> Path:
    return D / "plugin-ids" / (hashlib.sha256(str(binary).encode("utf-8")).hexdigest()[:24] + ".json")


def _stamp(binary: Path) -> list[int]:
    stat = binary.stat()
    return [stat.st_size, stat.st_mtime_ns]


def remember(binary: Path, numbers: dict[str, int]) -> None:
    """Keep a loaded plug-in's names and numbers, so that saving a song need not load it again."""
    try:
        target = _known_file(binary)
        text = json.dumps({"stamp": _stamp(binary), "numbers": numbers})
        if target.is_file() and target.read_text(encoding="utf-8") == text:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(name, target)
    except OSError as exc:
        _log.debug("Parameter numbers of %s not kept, so it is loaded again when a song is saved: %s", binary.name, exc)


def known(binary: Path) -> dict[str, int] | None:
    """What remember() kept for this very file."""
    try:
        kept = json.loads(_known_file(binary).read_text(encoding="utf-8"))
        return kept["numbers"] if kept["stamp"] == _stamp(binary) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def build(described: list[tuple[str, str]], texts: Callable[[int], list[str]]) -> dict[str, Param]:
    """{name: Param} from the plug-in's (title, unit) list in its order.

    A title seen before is left out; two titles that give the same name keep the later one.
    """
    seen: set[str] = set()
    found: dict[str, Param] = {}
    for index, (title, units) in enumerate(described):
        if title in seen:
            continue
        seen.add(title)
        param = Param(index, title, units, texts)
        if param.key:
            found[param.key] = param
    return found
