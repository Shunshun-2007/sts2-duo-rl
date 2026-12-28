"""Bounded-memory reader for pretty-printed evaluation arrays, including long loops."""
from pathlib import Path
from base import require
import json
import struct


class Vectors:
    """Exact storage of integer counters and binary64 log probabilities."""
    def __init__(self,seq,fmt):
        self.struct = struct.Struct("<"+fmt)
        self.blob = bytearray(len(seq)*self.struct.size)
        for i,item in enumerate(seq):
            self.struct.pack_into(self.blob,i*self.struct.size,*item)

    def __len__(self):
        return len(self.blob)//self.struct.size

    def __iter__(self):
        for row in self.struct.iter_unpack(self.blob):
            yield list(row)

    def __getitem__(self,i):
        if not -len(self)<=i<len(self):
            raise IndexError(i)
        return list(self.struct.unpack_from(self.blob,i*self.struct.size))

    def __eq__(self,other):
        return len(self)==len(other) and all(x==y for x,y in zip(self,other))


def compact(r):
    if len(r["menu"])>100:
        # Intern *identical* accepted menu records only, within one episode.
        # No steps are dropped. The reader never changes training or inference.
        unique = {}
        seq = r["menu"]
        for i,m in enumerate(seq):
            key = m["seat"],m["floor"],m["kind"],tuple(m["choices"]),m["selected"]
            old = unique.setdefault(key,m)
            require(m==old,"unexpected menu schema")
            seq[i] = old
        r["targets"] = Vectors(r["targets"],"iidi")
        r["repeats"] = Vectors(r["repeats"],"iii")
    return r


def read_rows(path):
    """One JSON array, decode one object at a time without loading all text."""
    decoder = json.JSONDecoder()
    ans = []
    chunk = 1<<20
    with Path(path).open(encoding="utf-8-sig") as fp:
        buf = fp.read(chunk)
        pos = 0
        def skip():
            nonlocal buf,pos
            while True:
                while pos<len(buf) and buf[pos].isspace():
                    pos+=1
                if pos<len(buf):
                    return buf[pos]
                buf = fp.read(chunk)
                require(buf,"unterminated rows")
                pos = 0
        require(skip()=="[","expected array")
        pos+=1
        while True:
            ch = skip()
            if ch=="]":
                require(not buf[pos+1:].strip() and not fp.read().strip(),"trailing data")
                break
            if ans:
                require(ch==",","missing row separator")
                pos+=1
                ch=skip()
            require(ch=="{","missing row object")
            while True:
                try:
                    item,pos = decoder.raw_decode(buf,pos)
                    break
                except json.JSONDecodeError:
                    more = fp.read(chunk)
                    if not more:
                        raise
                    buf = buf[pos:]+more
                    pos = 0
            ans.append(compact(item))
    return ans
