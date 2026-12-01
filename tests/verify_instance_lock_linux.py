"""Linux-only verification for the OS single-instance lock.

Run on Ubuntu from the project root:

    python3 tests/verify_instance_lock_linux.py -v

The test is intentionally excluded from the normal test discovery pattern and
uses only temporary lock files. It never opens sessions, queues, or production
data.
"""

import selectors
import subprocess
import sys
import tempfile
import textwrap
import unittest

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CHILD = textwrap.dedent(
    r"""
    import sys
    import time

    sys.path.insert(0, sys.argv[1])

    from instance_lock import SingleInstanceError, SingleInstanceLock

    lock = SingleInstanceLock(sys.argv[2])

    try:
        lock.acquire()
    except SingleInstanceError:
        print("BLOCKED", flush=True)
        raise SystemExit(2)

    if sys.argv[3] == "probe":
        print("ACQUIRED", flush=True)
        lock.release()
        raise SystemExit(0)

    print("LOCKED", flush=True)
    time.sleep(float(sys.argv[3]))
    lock.release()
    print("RELEASED", flush=True)
    """
)


@unittest.skipUnless(
    sys.platform.startswith("linux"),
    "This verification deliberately runs only on Linux."
)
class LinuxSingleInstanceTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.lock_path = Path(self.temp.name) / ".bot.lock"

    def _command(self, mode):

        return [
            sys.executable,
            "-c",
            CHILD,
            str(PROJECT_ROOT),
            str(self.lock_path),
            str(mode),
        ]

    def _read_line(self, process, timeout=5.0):

        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)

        try:
            if not selector.select(timeout):
                return None
            return process.stdout.readline().strip()
        finally:
            selector.close()

    def _stop(self, process):

        if process.poll() is None:
            process.kill()

        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except Exception:
                pass

    def _start_holder(self, seconds=30):

        process = subprocess.Popen(
            self._command(seconds),
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self._stop, process)

        line = self._read_line(process)

        if line != "LOCKED":
            stderr = ""
            try:
                stderr = process.stderr.read()
            except Exception:
                pass
            self.fail(
                f"holder did not acquire the lock: {line!r}; "
                f"stderr={stderr!r}"
            )

        return process

    def _run_probe(self):

        result = subprocess.run(
            self._command("probe"),
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result

    def _assert_acquired(self):

        result = self._run_probe()

        self.assertEqual(
            result.returncode,
            0,
            f"probe failed: stdout={result.stdout!r} "
            f"stderr={result.stderr!r}"
        )
        self.assertIn("ACQUIRED", result.stdout)

    def _assert_blocked(self):

        result = self._run_probe()

        self.assertEqual(
            result.returncode,
            2,
            f"probe unexpectedly acquired: stdout={result.stdout!r} "
            f"stderr={result.stderr!r}"
        )
        self.assertIn("BLOCKED", result.stdout)

    def test_contention_then_release_allows_reacquisition(self):

        holder = self._start_holder()

        self._assert_blocked()

        holder.terminate()

        self.assertEqual(holder.wait(timeout=5), -15)
        self.assertTrue(self.lock_path.exists())
        self._assert_acquired()

    def test_normal_release_lets_next_process_acquire(self):

        holder = self._start_holder(0.5)

        self.assertEqual(
            self._read_line(holder),
            "RELEASED"
        )
        self.assertEqual(holder.wait(timeout=5), 0)

        self._assert_acquired()

    def test_kill_releases_lock_and_stale_file_is_reusable(self):

        holder = self._start_holder()

        holder.kill()
        holder.wait(timeout=5)

        self.assertTrue(
            self.lock_path.exists(),
            "stale lock file should remain on disk"
        )
        self._assert_acquired()

    def test_stale_file_without_owner_does_not_block(self):

        self.lock_path.write_text(
            "pid=999999 platform=linux\n",
            encoding="ascii"
        )

        self._assert_acquired()
        self.assertTrue(self.lock_path.exists())

    def test_two_independent_processes_have_exactly_one_owner(self):

        first = subprocess.Popen(
            self._command(30),
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        second = subprocess.Popen(
            self._command(30),
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(self._stop, first)
        self.addCleanup(self._stop, second)

        first_line = self._read_line(first)
        second_line = self._read_line(second)

        self.assertEqual(
            sorted([first_line, second_line]),
            ["BLOCKED", "LOCKED"],
            "exactly one process must own the lock"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
