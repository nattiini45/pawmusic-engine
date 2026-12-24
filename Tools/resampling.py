"""Sample-rate conversion to the 48 kHz project rate.

Imported audio at any other rate is converted with one linear-phase polyphase
filter designed for transparency instead of SciPy's generic default:

- flat (micro-dB ripple) to 91.3 % of the lower Nyquist, libsoxr's default
  passband end: 21.9 kHz from 88.2 kHz and up, 20.1 kHz from 44.1 kHz,
- a stopband from the lower Nyquist upwards designed for 150 dB (146 to 149 dB
  measured on the prototypes for 44.1 to 192 kHz), which bounds how far content
  at or above 24 kHz can fold back and how loud an upsampling image can be,
- odd-length, symmetric taps, so every output sample sits exactly on the input
  clock (no fractional delay) and the length is ceil(frames * 48000 / rate).

The filter runs as one block matrix per rate: each row holds the polyphase
taps of one output, and a strided view of the input makes every block of
outputs one matrix product. This is the same sum as resample_poly over the
same taps, in a different order; ratios whose block would be too large fall
back to resample_poly. A Converter takes the input in blocks of any size and,
for rates with a block matrix, keeps only the samples the next outputs still
need, so those imports and stem sources are converted in bounded memory with
the same result as one call. Fallback ratios (44056, 47999 or 96001 Hz, for
example) hold the whole input and convert it once at the end.

48 kHz input is returned untouched.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import threading
from typing import Iterable, Iterator

import numpy as np
from numpy.lib.stride_tricks import as_strided
import soundfile as sf
from scipy import signal

from child_process import open_child

S = 48000
PASSBAND = 0.913
ATTENUATION_DB = 150.0
# The prototype runs at up * rate; an exotic rate such as 47999 Hz has a huge
# up factor. Beyond this length the transition widens, keeping the rejection.
MAX_TAPS = 1 << 22
BLOCK_ROWS = 64
BLOCK_CHUNK = 1024
# Inner products longer than this are split and summed in a fixed order, so
# BLAS never partitions them differently by thread count.
BLOCK_DEPTH = 256
MAX_BLOCK_ENTRIES = 1 << 22
READ_FRAMES = 1 << 16
# A RIFF WAV that libsndfile decodes to exactly the samples ffmpeg produces, so
# an import of one skips the ffmpeg decode. ffmpeg remixes a file whose channel
# mask is not the default for its channel count (FC+LFE to stereo, say), so only
# files without a mask or with the default one qualify.
PCM_CONTAINERS = {"WAV", "WAVEX"}
PCM_SUBTYPES = {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}
DEFAULT_MASKS = {1: (0, 0x4), 2: (0, 0x3)}


def check_rate(rate: object) -> int:
    if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)) or int(rate) <= 0:
        raise ValueError(f"Unsupported sample rate: {rate!r}")
    return int(rate)


@functools.lru_cache(maxsize=4)
def design(rate: int) -> tuple[int, int, np.ndarray]:
    """Up factor, down factor and the low-pass prototype at up * rate."""
    rate = check_rate(rate)
    g = math.gcd(S, rate)
    up, down = S // g, rate // g
    stop = min(rate, S) / 2
    passband = PASSBAND * stop
    fs = up * rate
    taps, beta = signal.kaiserord(ATTENUATION_DB, (stop - passband) / (fs / 2))
    if taps > MAX_TAPS:
        passband = stop - (stop - passband) * taps / MAX_TAPS
        taps = MAX_TAPS
    taps |= 1
    h = signal.firwin(taps, (passband + stop) / 2, window=("kaiser", beta), fs=fs)
    h.flags.writeable = False
    return up, down, h


@functools.lru_cache(maxsize=4)
def blocks(rate: int) -> tuple[np.ndarray, int, int] | None:
    """The prototype as a block matrix, the first input it reads and its input step.

    Column r of the matrix weights the input window of output r of a block; a
    block of rows outputs starts step inputs after the previous one. None when
    the matrix would be too large (ratios with a huge up factor).
    """
    up, down, h = design(rate)
    n = len(h)
    half = (n - 1) // 2
    rows = up * -(-BLOCK_ROWS // up)
    first = -(half // up)
    width = ((rows - 1) * down + half) // up - first + 1
    if rows * width > MAX_BLOCK_ENTRIES:
        return None
    g = np.zeros((width, rows))
    for r in range(rows):
        t = r * down + half
        j = np.arange(-((n - 1 - t) // up), t // up + 1)
        g[j - first, r] = h[t - j * up] * up
    g.flags.writeable = False
    return g, first, rows // up * down


class Converter:
    """Converts channels-last audio pushed in blocks of any size to 48 kHz float64.

    The outputs of all pushes and finish() together equal to_48k of the whole
    signal bit for bit: the windows are evaluated in the same groups of
    BLOCK_CHUNK, each group as soon as all of its input has arrived, and only
    the input the next group still needs is kept. Rates without a block matrix
    keep every push and convert in finish().
    """

    def __init__(self, rate: int, channels: int):
        self.rate = check_rate(rate)
        self.channels = channels
        self.up, self.down, _ = design(self.rate)
        self.block = blocks(self.rate) if self.rate != S else None
        self.frames = 0
        self.emitted = 0
        self.pending: list[np.ndarray] = []
        if self.block is not None:
            g, first, step = self.block
            self.windows = 0
            self.start = 0  # held[:, 0] is input frame start + first; the first -first are zeros
            # Two buffers take turns holding the input, so a push copies the kept tail once
            # and allocates nothing in the steady state.
            capacity = g.shape[0] + BLOCK_CHUNK * step + READ_FRAMES
            self.buffers = [np.zeros((channels, capacity)), np.zeros((channels, capacity))]
            self.held = self.buffers[0][:, : -first]
            self.chunk = np.empty((BLOCK_CHUNK, g.shape[0]))
            self.out = np.empty((channels, BLOCK_CHUNK, g.shape[1]))
            self.part = np.empty((BLOCK_CHUNK, g.shape[1]))

    def push(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        self.frames += len(x)
        if self.rate == S:
            return x
        if self.block is None:
            self.pending.append(np.array(x, dtype=np.float64))
            return np.empty((0, self.channels))
        step = self.block[2]
        kept = self.held[:, self.windows * step - self.start :]
        self.start = self.windows * step
        self._refill(kept, kept.shape[1] + len(x))
        self.held[:, kept.shape[1] :] = x.T
        return self._emit(self._run(None))

    def _refill(self, kept: np.ndarray, length: int):
        """Make held the other buffer: kept first, then room up to length."""
        spare = self.buffers[1]
        if spare.shape[1] < length:
            spare = np.empty((self.channels, max(length, 2 * spare.shape[1])))
        spare[:, : kept.shape[1]] = kept
        self.buffers = [spare, self.buffers[0]]
        self.held = spare[:, :length]

    def finish(self) -> np.ndarray:
        """The remaining outputs; all outputs total ceil(frames * 48000 / rate)."""
        frames = -(-self.frames * self.up // self.down)
        if self.rate == S:
            return np.empty((0, self.channels))
        if self.block is None:
            _, _, h = design(self.rate)
            x = np.concatenate(self.pending) if self.pending else np.empty((0, self.channels))
            self.pending = []
            y = np.empty((frames, self.channels))
            for c in range(self.channels):
                y[:, c] = signal.resample_poly(x[:, c], self.up, self.down, window=h)
            return self._emit(y)
        g, _, step = self.block
        width, rows = g.shape
        count = -(-frames // rows)
        need = (count - 1) * step + width - self.start if count else 0
        if need > self.held.shape[1]:
            kept = self.held
            self._refill(kept, need)
            self.held[:, kept.shape[1] :] = 0
        return self._emit(self._run(count)[: frames - self.emitted])

    def _emit(self, y: np.ndarray) -> np.ndarray:
        self.emitted += len(y)
        return y

    def _run(self, count: int | None) -> np.ndarray:
        g, _, step = self.block
        width, rows = g.shape
        produced = []
        while True:
            n = BLOCK_CHUNK if count is None else min(BLOCK_CHUNK, count - self.windows)
            offset = self.windows * step - self.start
            if n <= 0 or offset + (n - 1) * step + width > self.held.shape[1]:
                break
            out = self.out[:, :n]
            chunk = self.chunk[:n]
            for c, row in enumerate(self.held):
                chunk[...] = as_strided(row[offset:], shape=(n, width), strides=(step * row.itemsize, row.itemsize))
                np.matmul(chunk[:, :BLOCK_DEPTH], g[:BLOCK_DEPTH], out=out[c])
                for k in range(BLOCK_DEPTH, width, BLOCK_DEPTH):
                    np.matmul(chunk[:, k : k + BLOCK_DEPTH], g[k : k + BLOCK_DEPTH], out=self.part[:n])
                    out[c] += self.part[:n]
            produced.append(out.reshape(self.channels, -1).T.copy())
            self.windows += n
        if not produced:
            return np.empty((0, self.channels))
        return produced[0] if len(produced) == 1 else np.concatenate(produced)


def convert_blocks(blocks_in: Iterable[np.ndarray], rate: int, channels: int) -> Iterator[np.ndarray]:
    """The 48 kHz float64 output of channels-last blocks, as it becomes available."""
    converter = Converter(rate, channels)
    for x in blocks_in:
        y = converter.push(x)
        if len(y):
            yield y
    y = converter.finish()
    if len(y):
        yield y


def to_48k(x: np.ndarray, rate: int, axis: int = 0) -> np.ndarray:
    """Convert audio at rate to 48 kHz in float64; 48 kHz input is returned as is."""
    rate = check_rate(rate)
    if rate == S:
        return x
    up, down, _ = design(rate)
    x = np.moveaxis(np.asarray(x), axis, 0)
    shape = x.shape[1:]
    x = x.reshape(len(x), math.prod(shape))
    y = np.empty((-(-len(x) * up // down), x.shape[1]), dtype=np.float64)
    at = 0
    pieces = (x[i : i + READ_FRAMES] for i in range(0, len(x), READ_FRAMES))
    for part in convert_blocks(pieces, rate, x.shape[1]):
        y[at : at + len(part)] = part
        at += len(part)
    return np.moveaxis(y.reshape(len(y), *shape), 0, axis)


def decode_48k(source: Path, destination: Path, channels: int | None = None, before_input: tuple = (),
               select: tuple = (), timeout: float | None = None) -> int:
    """Decode any file ffmpeg reads to a new float WAV at 48 kHz and return its frames.

    The audio streams through in blocks: a plain WAV is read with libsndfile,
    anything else is decoded by ffmpeg at the file's own rate, so its default
    resampler never runs; the conversion is to_48k's. The audio is written to a
    file of its own beside the destination and given that name only if it is
    still free. So an existing file, or one saved there meanwhile, is never
    overwritten or removed.
    Raises RuntimeError with ffmpeg's message when a step fails.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise RuntimeError(f"File '{destination}' already exists.")
    # Named for the destination, so a second import of one name stops here; short, so any name fits.
    part = destination.with_name(f".import-{hashlib.sha256(destination.name.encode()).hexdigest()[:16]}.wav")
    try:
        os.close(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        raise RuntimeError(f"'{destination}' is already being imported. If no import is running, "
                           f"remove '{part.name}' beside it.") from None
    except OSError as exc:
        raise RuntimeError(f"Cannot create '{destination}': {exc.strerror}") from None
    deadline = Deadline(timeout)
    try:
        # libsndfile knows nothing of ffmpeg's options, so a request with any goes to ffmpeg.
        plain = None if before_input or select else _plain_wav(source, channels)
        frames = None
        if plain is not None:
            try:
                frames = _write_48k(plain, part, deadline)
            except _NotPlain:
                pass
        if frames is None:
            with _ffmpeg_source(source, channels, before_input, select, deadline) as decoded:
                frames = _write_48k(decoded, part, deadline)
        _publish(part, destination)
        return frames
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        deadline.cancel()


# What os.link answers on a drive that has no hard links, such as FAT, exFAT or some network shares.
_NO_LINKS = (errno.EPERM, errno.EACCES, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)


def _copy_to_new(part: Path, destination: Path) -> None:
    """Copy into a file created under a free name, never over one.

    No rename here is sure to refuse a taken name, so the audio goes into the file
    this call created. Nothing is removed by that name afterwards, not even after a
    failed copy: another program may have saved its own file there meanwhile.
    """
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as out, part.open("rb") as audio:
            shutil.copyfileobj(audio, out, 1 << 20)
            out.flush()
            ours = os.path.samestat(os.fstat(out.fileno()), os.lstat(destination))
    except OSError as exc:
        raise RuntimeError(f"Cannot save '{destination}': {exc.strerror}. Part of it may be left there; "
                           "delete that before importing again.") from None
    if not ours:
        raise FileExistsError(errno.EEXIST, "File exists", str(destination))
    part.unlink()


def _publish(part: Path, destination: Path) -> None:
    """Give finished audio its name. That fails when the name is taken, so nothing is written over."""
    try:
        if os.name == "nt":
            os.rename(part, destination)  # Windows never renames over a file
            return
        try:
            os.link(part, destination)
        except OSError as exc:
            if exc.errno not in _NO_LINKS:
                raise
            _copy_to_new(part, destination)
        else:
            part.unlink()
    except FileExistsError:
        raise RuntimeError(f"File '{destination}' was saved by someone else during the import and was left alone.") from None
    except OSError as exc:
        raise RuntimeError(f"Cannot save '{destination}': {exc.strerror}.") from None


class _NotPlain(Exception):
    """libsndfile read a different number of frames than the header states."""


class Deadline:
    """Kills the registered children when the timeout passes."""

    def __init__(self, timeout: float | None):
        self.timeout = timeout
        self.children: list[sp.Popen] = []
        self.expired = False
        self.timer = None if timeout is None else threading.Timer(timeout, self._expire)
        if self.timer is not None:
            self.timer.daemon = True
            self.timer.start()

    def watch(self, child: sp.Popen) -> sp.Popen:
        self.children.append(child)
        if self.expired:
            child.kill()
        return child

    def _expire(self):
        self.expired = True
        for child in self.children:
            child.kill()

    def check(self, command):
        if self.expired:
            raise sp.TimeoutExpired(command, self.timeout)

    def cancel(self):
        if self.timer is not None:
            self.timer.cancel()


def _in_time(data: Iterable[np.ndarray], deadline: Deadline, command: list[str]) -> Iterator[np.ndarray]:
    """The blocks, stopping as soon as the deadline has passed."""
    for block in data:
        deadline.check(command)
        yield block
    deadline.check(command)


def _write_48k(source: tuple[int, int, Iterable[np.ndarray]], destination: Path, deadline: Deadline) -> int:
    rate, channels, data = source
    command = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "f32le",
               "-ar", str(S), "-ac", str(channels), "-i", "-", "-c:a", "pcm_f32le", "-rf64", "auto", str(destination)]
    writer = None
    frames = 0
    stopped = False
    try:
        for y in convert_blocks(_in_time(data, deadline, command), rate, channels):
            if writer is None:
                writer = deadline.watch(open_child(command, stdin=sp.PIPE, stdout=sp.DEVNULL, stderr=sp.PIPE))
                errors = _Drain(writer.stderr)
            try:
                writer.stdin.write(memoryview(np.ascontiguousarray(y, dtype="<f4")).cast("B"))
            except (BrokenPipeError, OSError):
                stopped = True
                break
            frames += len(y)
        if writer is None:
            writer = deadline.watch(open_child(command, stdin=sp.PIPE, stdout=sp.DEVNULL, stderr=sp.PIPE))
            errors = _Drain(writer.stderr)
        try:
            writer.stdin.close()
        except (BrokenPipeError, OSError):
            stopped = True
        writer.wait()
        deadline.check(command)
        if writer.returncode or stopped:
            raise RuntimeError(errors.text() or "ffmpeg stopped reading the converted audio")
        return frames
    except BaseException:
        if writer is not None:
            writer.kill()
            writer.wait()
            writer.stdin.raw.close()
        raise


class _Drain:
    """Keeps the tail of a child's stderr without letting the pipe fill."""

    def __init__(self, stream):
        self.tail = b""
        self.thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self.thread.start()

    def _read(self, stream):
        for line in iter(lambda: stream.read(4096), b""):
            self.tail = (self.tail + line)[-4096:]
        stream.close()

    def text(self) -> str:
        self.thread.join()
        return self.tail.decode(errors="replace")[-300:]


def _plain_wav(source: Path, channels: int | None) -> tuple[int, int, Iterator[np.ndarray]] | None:
    """Rate, channels and blocks of a WAV that ffmpeg would decode without remixing, else None."""
    try:
        info = sf.info(str(source))
        if (info.format not in PCM_CONTAINERS or info.subtype not in PCM_SUBTYPES or info.frames <= 0
                or (channels is not None and info.channels != channels)
                or _channel_mask(source) not in DEFAULT_MASKS.get(info.channels, ())):
            return None
    except (sf.LibsndfileError, OSError):
        return None

    def read():
        frames = 0
        with sf.SoundFile(str(source)) as f:
            for x in f.blocks(blocksize=READ_FRAMES, dtype="float32", always_2d=True):
                frames += len(x)
                yield x
        # ffmpeg reads a WAV whose data size is 0 to the end of the file.
        if frames != info.frames:
            raise _NotPlain

    return info.samplerate, info.channels, read()


def _channel_mask(source: Path) -> int | None:
    """The WAVE_FORMAT_EXTENSIBLE channel mask of a RIFF WAV, 0 without one, None if unreadable."""
    with open(source, "rb") as f:
        if f.read(4) != b"RIFF" or len(f.read(4)) != 4 or f.read(4) != b"WAVE":
            return None
        while len(header := f.read(8)) == 8:
            size = int.from_bytes(header[4:], "little")
            if header[:4] == b"fmt ":
                fmt = f.read(size)
                if len(fmt) < 16:
                    return None
                if int.from_bytes(fmt[:2], "little") != 0xFFFE:
                    return 0
                return int.from_bytes(fmt[20:24], "little") if len(fmt) >= 24 else None
            f.seek(size + (size & 1), 1)
    return None


class _ffmpeg_source:
    """ffmpeg decoding a file at its own rate to float32, read from its pipe in blocks."""

    def __init__(self, source: Path, channels: int | None, before_input: tuple, select: tuple, deadline: Deadline):
        layout = [] if channels is None else ["-ac", str(int(channels))]
        self.command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *before_input,
                        "-i", str(source), *select, *layout, "-map_metadata", "-1",
                        "-c:a", "pcm_f32le", "-f", "wav", "-"]
        self.deadline = deadline
        self.child = deadline.watch(open_child(self.command, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE))
        self.errors = _Drain(self.child.stderr)

    def __enter__(self) -> tuple[int, int, Iterator[np.ndarray]]:
        try:
            rate, channels = self._header()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return rate, channels, self._blocks(channels)

    def __exit__(self, kind, value, trace):
        if kind is not None or self.child.poll() is None:
            self.child.kill()
        self.child.stdout.close()
        self.child.wait()

    def _fail(self):
        self.child.stdout.close()
        self.child.wait()
        self.deadline.check(self.command)
        raise RuntimeError(self.errors.text() or "ffmpeg produced no audio")

    def _read(self, size: int) -> bytes:
        data = self.child.stdout.read(size)
        if len(data) != size:
            self._fail()
        return data

    def _header(self) -> tuple[int, int]:
        if self.child.stdout.read(12)[8:] != b"WAVE":
            self._fail()
        fmt = None
        while True:
            header = self._read(8)
            size = int.from_bytes(header[4:], "little")
            if header[:4] == b"data":
                break
            body = self._read(size + (size & 1))
            if header[:4] == b"fmt ":
                fmt = body
        if (fmt is None or int.from_bytes(fmt[:2], "little") not in (3, 0xFFFE)
                or int.from_bytes(fmt[14:16], "little") != 32):
            raise RuntimeError("ffmpeg wrote an unexpected sample format")
        return int.from_bytes(fmt[4:8], "little"), int.from_bytes(fmt[2:4], "little")

    def _blocks(self, channels: int) -> Iterator[np.ndarray]:
        size = READ_FRAMES * channels * 4
        rest = b""
        while True:
            data = self.child.stdout.read(size)
            if not data:
                break
            data = rest + data
            usable = len(data) - len(data) % (channels * 4)
            rest = data[usable:]
            if usable:
                yield np.frombuffer(data[:usable], dtype="<f4").reshape(-1, channels)
        self.child.stdout.close()
        self.child.wait()
        self.deadline.check(self.command)
        if self.child.returncode:
            raise RuntimeError(self.errors.text())
