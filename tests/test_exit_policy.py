"""Pin exit evidence to one candidate and one native verifier lifetime."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/sculpt_studio"))
from exit_policy import registered, checked_exit, exit_unix, process_exit, FILETIME_EPOCH


class ExitChecks(unittest.TestCase):
    def setUp(self):
        self.end = FILETIME_EPOCH + 1_850_000_000 * 10_000_000
        owner = dict(pid=187, birth=self.end-100, attempt="a", batch="b",
                     version="v", prepared="c"*64)
        stamp = dict(owner, deadline=exit_unix(self.end), exit_100ns=self.end,
                     returncode=0, proof_sha256="d"*64)
        self.job = dict(id="b", version="v", attempt="a", verifier=owner,
                        attempts=[dict(owner)], exit=stamp, deadline=stamp["deadline"])

    def test_admission_before_candidate_access(self):
        owner = self.job["verifier"]
        args = [owner[k] for k in ("attempt", "pid", "birth", "prepared")]
        self.assertTrue(registered(self.job, *args))
        for i in range(len(args)):
            changed = args.copy()
            changed[i] = None
            self.assertFalse(registered(self.job, *changed))
        for p in (None, dict(self.job, launching="a"), dict(self.job, verifier=None),
                  dict(self.job, attempts=[]), dict(self.job, id="other"),
                  dict(self.job, version="other"), dict(self.job, attempt="other")):
            self.assertFalse(registered(p, *args))

    def test_actual_exit_inclusive_and_timed_out_rejected(self):
        self.assertEqual(checked_exit(self.job), "d"*64)
        self.job["exit"]["exit_100ns"] -= 20
        self.assertEqual(checked_exit(self.job), "d"*64)
        with self.assertRaisesRegex(ValueError, "timed out"):
            checked_exit(dict(self.job, timed_out=True))
        self.job["exit"]["exit_100ns"] = self.end + 20
        with self.assertRaisesRegex(ValueError, "timed out"):
            checked_exit(self.job)

    def test_early_crash_or_missing_evidence(self):
        for k, v in (("exit", None), ("attempts", []), ("verifier", None)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                checked_exit(dict(self.job, **{k: v}))
        for k, v in (("returncode", 123), ("returncode", False), ("exit_100ns", 0),
                     ("exit_100ns", None), ("exit_100ns", float(self.end)),
                     ("proof_sha256", None), ("proof_sha256", "k"*64), ("proof_sha256", "f"*63)):
            p = deepcopy(self.job)
            p["exit"][k] = v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                checked_exit(p)

    def test_cannot_reuse_another_exit(self):
        for field in ("batch", "version", "prepared", "attempt", "pid", "birth", "deadline"):
            p = deepcopy(self.job)
            p["exit"][field] = "wrong"
            with self.subTest(field=field), self.assertRaises(ValueError):
                checked_exit(p)
        for k in ("attempt", "version", "id"):
            with self.subTest(field=k), self.assertRaises(ValueError):
                checked_exit(dict(self.job, **{k: "wrong"}))
        self.job["attempts"].append(dict(self.job["verifier"], attempt="second"))
        with self.assertRaises(ValueError):
            checked_exit(self.job)

    def test_never_treats_a_running_or_closed_handle_as_an_exit(self):
        for code, handle in [(None, 1), (0, None)]:
            with self.assertRaises(RuntimeError):
                process_exit(SimpleNamespace(poll=lambda: code, process=handle))


if __name__ == "__main__":
    unittest.main()
