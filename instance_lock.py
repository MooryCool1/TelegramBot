"""Process-wide single-instance lock for the bot data directory.

The lock is held on a file handle for the lifetime of the process. The
operating system releases it if the process exits or crashes, so a stale
lock file does not block a later start. Lock files are deliberately not
deleted: unlinking a locked file can let a second process lock a different
inode at the same path.
"""

import os
import sys

from pathlib import Path


class SingleInstanceError(RuntimeError):
    """The bot data directory is already owned by another process."""


class SingleInstanceLock:
    """Hold an OS-level exclusive lock until release or process exit."""

    def __init__(self, path):
        self.path = Path(path)
        self._handle = None

    @property
    def acquired(self):
        return self._handle is not None

    def _lock_handle(self, handle):
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(
                handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

    def _unlock_handle(self, handle):
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def acquire(self):
        """Acquire the lock or raise SingleInstanceError without waiting."""

        if self._handle is not None:
            return True

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+b")
        except OSError as error:
            raise SingleInstanceError(
                f"Could not open the bot lock file ({type(error).__name__})."
            ) from error

        try:
            self._lock_handle(handle)
        except OSError as error:
            handle.close()
            raise SingleInstanceError(
                "Another TelegramBot process already owns this data "
                "directory."
            ) from error

        try:
            handle.seek(0)
            handle.truncate()
            handle.write(
                f"pid={os.getpid()} platform={sys.platform}\n".encode("ascii")
            )
            handle.flush()
            os.fsync(handle.fileno())
        except OSError:
            # PID metadata is diagnostic only; it is never used for ownership.
            pass

        self._handle = handle
        return True

    def release(self):
        """Release the OS lock. The lock file itself is intentionally kept."""

        handle = self._handle
        self._handle = None

        if handle is None:
            return

        try:
            self._unlock_handle(handle)
        except OSError:
            pass
        finally:
            handle.close()
