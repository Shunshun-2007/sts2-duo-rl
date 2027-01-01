"""The optional advisor inspection is release-pinned and independent from game and training files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import unittest

import act_teacher_probe as probe


class Teacher(unittest.TestCase):
    def test_no_unrecognized_weight_or_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root/"new-file"
            f.write_bytes(b"unknown")
            with self.assertRaisesRegex(ValueError,"weights"):
                probe.metadata(f)
            with self.assertRaisesRegex(ValueError,"release"):
                probe.bundle(root,[f],probe.SOURCE_HASH)

    def test_solo_fixture_scope(self):
        parts = {}
        for name,kind in probe.KINDS.items():
            raw = bytearray(320)
            raw[:4] = b"SPOB"
            for i,v in {2:1,7:320,9:64,12:4,16:kind,18:1}.items():
                struct.pack_into("<i",raw,4*i,v)
            parts[f"probes/SILENT/{name}.frame"] = raw
        self.assertEqual(len(probe.fixtures(parts)),4)
        struct.pack_into("<i",parts["probes/SILENT/MAP.frame"],72,2)
        with self.assertRaisesRegex(ValueError,"solo"):
            probe.fixtures(parts)

    def test_table_comparison(self):
        self.assertEqual(probe.hash32({"b":3,"a":-1}),probe.hash32({"a":-1,"b":3}))
        self.assertNotEqual(probe.hash32({"vocab_version":4}),probe.hash32({"vocab_version":5}))


if __name__=="__main__":
    unittest.main()
