"""Small fixtures for complete, interrupted and resumed snapshot transfers."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import pull_snapshot


class SnapshotTransferTests(unittest.TestCase):
    def transfer(self, target, size, script, seconds=2):
        with patch.object(pull_snapshot, 'SSH', [sys.executable, '-u', '-c', script]):
            pull_snapshot.download_chunk({'path': '/fixture'}, target,
                                         target.stat().st_size if target.exists() else 0,
                                         size, seconds=seconds)

    def test_complete_binary_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'snapshot.part'
            self.transfer(target, 512, "import sys; sys.stdout.buffer.write(bytes(range(256))*2)")
            self.assertEqual(target.read_bytes(), bytes(range(256)) * 2)

    def test_complete_bytes_do_not_wait_for_hung_ssh(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'snapshot.part'
            self.transfer(target, 512,
                          "import sys,time; sys.stdout.buffer.write(b'x'*512); sys.stdout.flush(); time.sleep(30)")
            self.assertEqual(target.read_bytes(), b'x' * 512)

    def test_timeout_retains_prefix_then_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'snapshot.part'
            with self.assertRaises(TimeoutError):
                self.transfer(target, 512,
                              "import sys,time; sys.stdout.buffer.write(b'y'*256); sys.stdout.flush(); time.sleep(30)",
                              seconds=1)
            self.assertEqual(target.read_bytes(), b'y' * 256)
            self.transfer(target, 256, "import sys; sys.stdout.buffer.write(b'y'*256)")
            self.assertEqual(hashlib.sha256(target.read_bytes()).digest(),
                             hashlib.sha256(b'y' * 512).digest())


if __name__ == '__main__':
    unittest.main()
