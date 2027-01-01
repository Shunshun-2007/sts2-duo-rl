"""Memory checks are independent of the learner. Do not touch the operator's stop request."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import act_reserve as r


class Fake:
    def __init__(self,marker,count,rewrite=False):
        self.marker,self.remaining,self.rewrite = marker,count,rewrite
        self.running = True

    def wait(self,timeout):
        if self.remaining:
            self.remaining -= 1
            raise subprocess.TimeoutExpired("trainer",timeout)
        self.saw = self.marker.read_bytes() if self.marker.exists() else None
        if self.rewrite:
            self.marker.write_bytes(b"operator")
        self.running = False
        return 1 if self.saw else 0

    def poll(self):
        return None if self.running else 1


class Reserve(unittest.TestCase):
    def test_both_limits(self):
        self.assertFalse(r.ready((3000,1600),False))
        self.assertFalse(r.ready((1610,5000),False))
        self.assertFalse(r.ready((2000,3000),True))
        self.assertTrue(r.ready((2000,3000),False))
        self.assertTrue(r.ready((2300,3600),True))
        self.assertEqual(r.pressure((1500,2000),2),0)
        self.assertEqual(r.pressure((880,2500),1),2)
        self.assertEqual(r.pressure((1200,800),0),3)

    def test_start_waits_for_two_stable_samples(self):
        values = iter([(2000,3000),(800,2000),(2000,3000),(2000,3000)])
        pauses = []
        r.wait_for_space([],False,values.__next__,pauses.append)
        self.assertEqual(pauses,[10]*3)
        with self.assertRaises(RuntimeError):
            r.wait_for_space([Path(__file__)],False,values.__next__,pauses.append)

    def test_sustained_threshold_and_stop_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp)/"STOP"
            for count,expected in ((2,0),(3,1)):
                child = Fake(marker,count)
                self.assertEqual(r.watch(child,marker,lambda:(870,1300)),expected)
                self.assertFalse(marker.exists())
                if expected:
                    self.assertTrue(child.saw.startswith(b"reserve-"))
            child = Fake(marker,1,True)
            self.assertEqual(r.watch(child,marker,lambda:(740,3000)),1)
            self.assertEqual(marker.read_bytes(),b"operator")
            child = Fake(marker,3)
            self.assertEqual(r.watch(child,marker,lambda:(740,3000)),1)
            self.assertEqual(marker.read_bytes(),b"operator")


if __name__=="__main__":
    unittest.main()
