"""Offline estimator must preserve protections and non-selected steps."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from test_edges import strip, config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/blender-agent-sculpt/scripts"))
from fit_strength import suggest, Engine, destination


class TestStrength(unittest.TestCase):
    def setUp(self):
        self.c = strip()
        self.body = dict(config=config(part="face", max_mm=3.),
                         steps=[dict(id="curve",kind="field",region="pair",knots=[[0,[.67,0,0]]]),
                                dict(id="last",kind="smooth",path=[5,6,7,8,9],strength=.03)])

    def test_only_declared_curve_changes(self):
        before = deepcopy(self.body)
        with self.assertRaisesRegex(ValueError, "length ratio"):
            Engine(self.c,self.body["config"]).solve(self.body["steps"])
        proposal, rows = suggest(self.c,self.body,["curve"],.35)
        self.assertEqual(self.body, before)
        self.assertEqual([x["id"] for x in rows], ["curve"])
        self.assertTrue(.35<=rows[0]["suggested"]<1)
        self.assertEqual(proposal["steps"][1],self.body["steps"][1])
        self.assertEqual(proposal["config"],self.body["config"])
        again, more = suggest(self.c,proposal,["curve"],.35)
        self.assertEqual(again,proposal)
        self.assertFalse(more)

    def test_wrong_or_small_range(self):
        for labels,floor in ((["curve"],.98),(["last"],.35),(["bad"],.35),(["curve"],0)):
            with self.assertRaises(ValueError):
                suggest(self.c,self.body,labels,floor)

    def test_output_outside_session(self):
        with self.assertRaisesRegex(ValueError,"outside"):
            destination(Path("studio-test/queue/guess.json"))
        with self.assertRaisesRegex(ValueError,"new JSON"):
            destination(Path("wrong.blend"))
        self.assertEqual(destination(Path("preview.json")),Path("preview.json").resolve())

    def test_protection_and_budget_errors_propagate(self):
        self.body["config"]["max_mm"]=.1
        with self.assertRaisesRegex(ValueError, "displacement"):
            suggest(self.c,self.body,["curve"],.1)
        self.body["config"].update(max_mm=3.,fixed=["pair"])
        with self.assertRaises(ValueError):
            suggest(self.c,self.body,["curve"],.1)


if __name__=="__main__":
    unittest.main()
