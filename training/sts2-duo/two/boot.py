"""Run from training/sts2-duo with python two/<script>.py."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from project import (HERE, ROOT, SKILL, DIST, SRC, FLAGS, VOCAB, CATALOG, GAME,
                     append, digest, dump, load, require, sha, verify_host)
