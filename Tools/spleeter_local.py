"""Worker for a separate, local Spleeter environment. No model acquisition."""
from contextlib import ExitStack
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.io import wavfile

PARTS = ("vocals", "drums", "bass", "piano", "other")
RATE = 44100


def separate(samples, separator, output, block=RATE * 20, overlap=RATE // 2, pad=RATE * 2):
    """Bound inference memory and crossfade predictions made with overlapping context."""
    size = len(samples)
    ramp = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
    with ExitStack() as stack:
        writers = {}
        for part in PARTS:
            stream = stack.enter_context(wave.open(str(output / (part + ".wav")), "wb"))
            stream.setparams((2, 4, RATE, 0, "NONE", "not compressed"))
            writers[part] = stream
        tails = {}
        for start in range(0, size, block):
            stop = min(size, start + block)
            left, right = max(0, start - pad), min(size, stop + overlap + pad)
            audio = np.asarray(samples[left:right], dtype=np.float32)
            if len(audio) < RATE * 2:
                audio = np.pad(audio, ((0, RATE * 2 - len(audio)), (0, 0)))
            result = separator.separate(audio)
            for part in PARTS:
                chunk = result[part][start - left:min(size, stop + overlap) - left].copy()
                if chunk.shape != (min(size, stop + overlap) - start, 2) or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid {part} prediction")
                if start:
                    n = len(tails[part])
                    chunk[:n] = tails[part] * (1 - ramp[:n]) + chunk[:n] * ramp[:n]
                tails[part] = chunk[stop - start:].copy()
                # PCM32 avoids an extra dependency in the Spleeter environment.
                # Preserve up to +12 dBFS of headroom, restored on import.
                pcm = np.rint(chunk[:stop - start].astype(np.float64) * (2**29))
                if np.any(np.abs(pcm) >= 2**31):
                    raise ValueError(f"{part} exceeded the separation headroom")
                writers[part].writeframesraw(pcm.astype("<i4").tobytes())


def main(source, model, output):
    from spleeter.model.provider import ModelProvider
    from spleeter.separator import Separator

    class LocalOnly:
        @staticmethod
        def get(directory):
            if directory != "5stems" or not (model / "checkpoint").is_file():
                raise RuntimeError("The local Spleeter 5stems checkpoint is missing")
            return str(model)

    # Replace the network-capable provider only inside this one-shot worker.
    ModelProvider.default = staticmethod(LocalOnly)
    rate, samples = wavfile.read(source, mmap=True)
    if rate != RATE or samples.dtype != np.float32 or samples.shape[1:] != (2,):
        raise ValueError("Expected stereo 44.1 kHz float audio")
    separate(samples, Separator("spleeter:5stems-16kHz", multiprocess=False), output)


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
