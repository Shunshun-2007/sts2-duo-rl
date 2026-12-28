"""Test public offline receipts and reject changed team, actor, native and transport data."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"training/sts2-duo/route"))
from twin_verify import check_proof

MODELS = ROOT/"models/a10"
DOCS = ROOT/"docs/evidence"


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = json.loads((DOCS/"twin-full-9101.json").read_text(encoding="utf-8"))

    def test_bind_all(self):
        self.assertTrue(check_proof(self.example, MODELS)["file_checked"])
        for f in DOCS.glob("twin-*-91*.json"):
            with self.subTest(name=f.name):
                proof = json.loads(f.read_text(encoding="utf-8"))
                self.assertTrue(check_proof(proof, MODELS)["file_checked"])

    def test_changed(self):
        for field in ("policy", "client", "trace", "errors", "seed", "terminal", "live", "timing", "actions"):
            d = copy.deepcopy(self.example)
            a, b = d["results"]["Dread"]
            if field == "policy":
                d["policy"] = "a"*64
            if field == "client":
                d["clients"][1]["calls"] -= 1
            if field == "trace":
                b["rows"][0]["trace"] = "b"*64
            if field == "live":
                d["live"] = True
            if field == "timing":
                a["timing"]["events"] += 1
            for x in (a, b):
                if field == "errors":
                    x["native"][0]["errors"] = 1
                if field == "seed":
                    x["rows"][0]["seed"] = x["rows"][1]["seed"]
                if field == "terminal":
                    x["rows"][0]["reason"] = "TIMEOUT"
                if field == "actions":
                    x["rows"][0]["actions"][0][0] += 1
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                check_proof(d, MODELS)


if __name__ == "__main__":
    unittest.main()
