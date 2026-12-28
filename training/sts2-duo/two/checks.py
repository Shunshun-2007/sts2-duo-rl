"""Exact transport checksum accelerator. Verification remains on for every table."""
from boot import require, sha
from spire import proto
import ctypes
from pathlib import Path
import random
from contextlib import contextmanager


@contextmanager
def checksum(path=None):
    original = proto.fnv1a32
    if path is None:
        yield dict(backend="spire.proto", checks=0)
        return
    path = Path(path).resolve(strict=True)
    binary = ctypes.CDLL(str(path))
    fn = binary.duo_transport_fnv
    fn.argtypes = [ctypes.c_char_p,ctypes.c_uint32]
    fn.restype = ctypes.c_uint32

    def fast(data):
        b = bytes(data)
        return fn(b,len(b))

    r = random.Random(7028)
    lengths = [0,1,2,3,7,31,32,63,64,1024,65536]+[r.randrange(2048) for _ in range(117)]
    for n in lengths:
        buf = memoryview(r.randbytes(n+7))[3:3+n]
        require(fast(buf)==original(buf),"transport checksum mismatch")
    proto.fnv1a32 = fast
    try:
        yield dict(backend="fnv.c",sha256=sha(path),checks=len(lengths))
    finally:
        proto.fnv1a32 = original
