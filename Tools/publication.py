"""A process-owned publisher guard and a persistent marker for uncommitted audio."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path


class PublishBusy(RuntimeError):
    pass


@dataclass
class Transaction:
    rolled_back: bool = False


@contextmanager
def publish(folder: Path, *, recover: bool = False):
    # Never unlink the guard. Waiters and new writers must lock the same inode.
    guard = folder / ".publish.guard"
    marker = folder / ".publishing"
    if guard.is_symlink() or marker.is_symlink():
        raise PublishBusy("Unexpected link in the render folder.")
    with guard.open("a+b") as owner:
        try:
            if os.name == "nt":
                import msvcrt
                owner.seek(0)
                msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PublishBusy("Another publisher is using this render tag.") from exc

        # No process using this protocol is still publishing. Only a complete
        # new render can repair a crashed file set. Do not trust its receipt.
        magic = b"PawMusic render v1\n"
        try:
            with marker.open("xb") as file:
                file.write(magic)
            interrupted = False
        except (FileExistsError, PermissionError) as exc:
            if not marker.is_file() or marker.stat().st_size != len(magic) or marker.read_bytes() != magic:
                raise PublishBusy("Legacy or unknown publication marker. Use a new tag or see STUDIO.md.") from exc
            if not recover:
                raise PublishBusy("Interrupted publication. Render the song again first.") from exc
            interrupted = True
        transaction = Transaction()
        try:
            yield transaction
        except BaseException:
            if transaction.rolled_back and not interrupted:
                marker.unlink()
            raise
        else:
            marker.unlink()
        # Closing the descriptor releases the OS lock, even on process exit.
