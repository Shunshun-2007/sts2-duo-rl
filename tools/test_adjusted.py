"""Check protocol failures and the one public case. No game or optimizer is loaded."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch
import contextlib
import io
import twin_extras as ex


class Limits(TestCase):
    def test_one_historical_case(self):
        binding, packet, rows = ex.published(ex.EXAMPLE)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]["index"],rows[0]["trace"]),(27,ex.CASE_TRACE))
        self.assertEqual(set(packet),{"kind","campaign","parent","actor"})
        self.assertNotIn("seed",packet)
        self.assertNotIn("trace",packet)
        self.assertEqual(binding["key"],ex.EXAMPLE)
        self.assertNotEqual(ex.scope(ex.EXAMPLE),ex.scope("within-9801"))

    def test_envelopes(self):
        msg = dict(wire=ex.WIRE,seat=0,seq=3,local={},potions=[1,2])
        ex.header(msg,"stock",0,3)
        ex.header(dict(msg,potions=None),"pick",0,3)
        for name,change in (("seat",1),("seq",1),("seat",False),("seed",1),("potions",None),
                            ("potions",[1,-1]),("potions",[1,2,3]),("potions",[True,2])):
            with self.subTest(name=name,bad=change),self.assertRaises(RuntimeError):
                ex.header(dict(msg,**{name:change}),"stock",0,3)
        with self.assertRaises(RuntimeError):
            ex.header(msg,"pick",0,3)

    def test_receipts(self):
        row = dict(seed="TEST",priority=0,index=0,trace="a"*64,win=0,four=0,floor=1,elite=0)
        clients = [dict(seat=i,calls=2,projection_bytes=60,applicable=1,
                        latency_ms_p50_p95_p99=[2.,3.,4.]) for i in (0,1)]
        native = dict.fromkeys(ex.ZERO,0)
        native.update(mode="Standard",teams=1,wins=0,deaths=1,decisions=4)
        receipt = dict(schema=ex.WIRE,scope="Standard A10 dev",binding={},key="convert-9701",hosts=1,
                       live=False,decisions=4,checks=["seat","seq","extra","potions","local"],
                       clients=clients,games=[dict(row,actions=[[1,1],[1,1]],steps=4)],native=[native])
        with patch.object(ex,"published",return_value=({},None,[row,{}])),contextlib.redirect_stdout(io.StringIO()):
            ex.check_proof(receipt)
            for k,attr,v in (("native","caps",1),("clients","calls",3),("games","steps",5),
                             ("games","trace","b"*64),("games","priority",1),("games","seed","OTHER")):
                edited = deepcopy(receipt)
                edited[k][0][attr]=v
                with self.subTest(field=attr),self.assertRaises(RuntimeError):
                    ex.check_proof(edited)
            with self.assertRaises(RuntimeError):
                ex.check_proof(dict(receipt,live=True))


if __name__ == "__main__":
    main()
