# SPDX-License-Identifier: GPL-3.0-or-later
"""The Linux publishing primitive must not replace a file or symlink."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "blenderctl"))
from protocol import Failure


class Pending:
    body = b"independently reopened candidate"
    size = len(body)
    digest = hashlib.sha256(body).hexdigest()

    def chunks(self, check):
        check()
        yield self.body

    def check(self):
        pass


@unittest.skipUnless(sys.platform == "linux", "Linux file-descriptor publication")
class LinuxPublishTest(unittest.TestCase):
    def test_success_and_no_replacement(self):
        from linux_publish import publish

        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            final = job / "batch-candidate.blend"
            original = job / "other.blend"
            original.write_bytes(b"existing")
            final.symlink_to(original)
            with self.assertRaisesRegex(Failure, "refusing replacement"):
                publish(job, Pending(), Pending.digest, lambda: None)
            self.assertTrue(final.is_symlink())
            self.assertEqual(original.read_bytes(), b"existing")
            final.unlink()
            publish(job, Pending(), Pending.digest, lambda: None)
            self.assertEqual(final.read_bytes(), Pending.body)
            inode = final.stat().st_ino
            with self.assertRaisesRegex(Failure, "refusing replacement"):
                publish(job, Pending(), Pending.digest, lambda: None)
            self.assertEqual(final.stat().st_ino, inode)
            self.assertEqual(final.read_bytes(), Pending.body)

    def test_bad_digest_leaves_no_destination(self):
        from linux_publish import publish

        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            with self.assertRaisesRegex(Failure, "differs"):
                publish(job, Pending(), "f" * 64, lambda: None)
            self.assertFalse((job / "batch-candidate.blend").exists())


if __name__ == "__main__":
    unittest.main()
