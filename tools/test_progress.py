"""Offline training progress, including CPU concurrency changes across a resume."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from progress import add_segment, train


class ResumeTest(TestCase):
    def test_worker_history_and_eta(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"team-9702"
            d.mkdir()
            cfg = dict(epochs=16,block=4,teams=24)
            for start, workers, seconds in [(0,2,120),(4,1,240),(8,1,360)]:
                mark = dict(key=d.name,seconds=seconds,workers=workers,
                            native=[dict(teams=96//workers,decisions=30000//workers)]*workers)
                (d/f"done-{start:03}.json").write_text(json.dumps(mark),encoding="utf8")
            row = train(d,"stock",cfg)
            self.assertEqual(row["worker_history"],[
                dict(first=1,last=4,workers=2,seconds=120),
                dict(first=5,last=12,workers=1,seconds=600)])
            self.assertEqual(row["committed"],288)
            self.assertEqual(row["decisions_s"],125)
            self.assertEqual(row["remaining_min"],5)
            (d/"done-004.json").unlink()
            with self.assertRaises(ValueError):
                train(d,"stock",cfg)

    def test_mode_total_and_bad_markers(self):
        history = []
        add_segment(history,dict(workers={"Standard":1,"Dread":2},seconds=8),0,4)
        self.assertEqual(history[0]["workers"],3)
        for workers in (False,1.4,-1,{},{"Standard":0},{"unknown":1}):
            with self.subTest(workers=workers),self.assertRaises(ValueError):
                add_segment([],dict(workers=workers,seconds=1),0,4)


if __name__ == "__main__":
    main()
