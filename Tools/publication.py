"""A process-owned publisher guard and a persistent marker for uncommitted audio."""
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import time


class PublishBusy(RuntimeError):
    pass


@dataclass
class Transaction:
    rolled_back: bool = False


# What a file system without any locking answers. A lock someone else holds is not among these.
NO_LOCKING = (errno.ENOLCK, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)
BUSY_WAIT_S = 2.0


@contextmanager
def publish(folder: Path, *, recover: bool = False):
    # Never unlink the guard. Waiters and new writers must lock the same inode.
    guard = folder / ".publish.guard"
    marker = folder / ".publishing"
    if guard.is_symlink() or marker.is_symlink():
        raise PublishBusy("Unexpected link in the render folder.")
    with guard.open("a+b") as owner:
        locked = True
        # Storage tidying holds the guard for a moment at a time.
        deadline = time.monotonic() + BUSY_WAIT_S
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    owner.seek(0)
                    msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if os.name != "nt" and exc.errno in NO_LOCKING:
                    locked = False
                elif time.monotonic() < deadline:
                    time.sleep(0.05)
                    continue
                else:
                    raise PublishBusy("Another publisher is using this render tag.") from exc
            break

        # With the lock held, no other locking publisher is still running. Only a complete
        # new render can repair a crashed file set. Do not trust its receipt. A marker
        # written or found without the lock says nothing about that and is never taken over.
        magic, unlocked = b"PawMusic render v1\n", b"PawMusic render v1, no file locking\n"
        try:
            with marker.open("xb") as file:
                file.write(magic if locked else unlocked)
            interrupted = False
        except (FileExistsError, PermissionError) as exc:
            known = marker.is_file() and marker.stat().st_size in (len(magic), len(unlocked))
            found = marker.read_bytes() if known else None
            if found not in (magic, unlocked):
                raise PublishBusy("Legacy or unknown publication marker. Use a new tag or see STUDIO.md.") from exc
            if not locked or found == unlocked:
                raise PublishBusy(
                    "A render here had no file locking, so an interrupted one cannot be told from a running "
                    "one. Once none is running, use a new tag, or delete render_receipt.json and then "
                    ".publishing in this folder.") from exc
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
