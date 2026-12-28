"""Pinned local experiment. No checkout or game installation is written at runtime."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKILL = Path(os.getenv("DUO_SKILL", ROOT / "skills/sts2-duo-rl")).resolve()
SRC = Path(os.getenv("DUO_CHECKOUT", ROOT / ".research/sts2-rl-20261227/duo115")).resolve()
DIST = Path(os.getenv("DUO_DIST", SRC / "host/dist/20261228-001353-silent-duo-r2")).resolve()
GAME = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
VOCAB, CATALOG = 0xD47C2735, 0x19EDFBF9
FLAGS = 2118
EXE = DIST / "SpireHost.exe"
HIDE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  DOTNET_gcServer="0", DOTNET_PROCESSOR_COUNT="3", DOTNET_CLI_TELEMETRY_OPTOUT="1")
sys.path[:0] = [str(SKILL / "scripts"), str(SRC / "py")]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def dump(path, data):
    dest = Path(path)
    tmp = dest.with_name(dest.name + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def append(path, obj):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")


def verify_host():
    for p in (EXE, DIST / "dist.json", SKILL / "scripts/duo_view.py", SRC / "py/spire/proto.py"):
        require(p.is_file(), f"Missing {p}. See DUO_CHECKOUT, DUO_DIST and DUO_SKILL.")
    r = subprocess.run([str(EXE), "--verify-dist"], cwd=DIST, capture_output=True,
                       creationflags=HIDE, timeout=100, check=True)
    v = json.loads(r.stdout.decode("utf-8-sig"))
    require(v["ok"] and not v["differences"] and v["driver_api_version"] == "h5-4p"
            and v["sts2_sha256"] == GAME and int(v["vocab_hash_hex"],16) == VOCAB
            and int(v["catalog_hash_hex"],16) == CATALOG, "SpireHost/game/schema mismatch")
    return {k:v[k] for k in ("sts2_sha256","label","stamp","driver_api_version","patch_hash",
                              "vocab_hash_hex","catalog_hash_hex","files_verified")}


def interface():
    return dict(
        schema="duo-first-fight/1", game=GAME, host=sha(DIST / "dist.json"),
        vocab=hex(VOCAB), catalog=hex(CATALOG), flags=FLAGS, ascension=10, mode="Standard",
        party=["SILENT","SILENT"], seats=2, weights_shared=True,
        scope="seat_local", auto_single=False, auto_gold=False, undo=False,
        search=False, fallback=False, votes="per seat", hidden=False, forced_hp=False,
        prefix="frozen_probe_20261227_per_seat_sampled_by_panel_index_v1",
        scheduler="prompt_owner_else_public_alternating_index_mod2",
        reward="first_CombatWon_on_same_floor=1;team_death=0",
        files={p.name:sha(p) for p in [HERE/"battle.py", HERE/"tokens.py", HERE/"model.py",
                                       SKILL/"scripts/duo_view.py", SRC/"py/spire/proto.py",
                                       SRC/"py/spire/schema.py"]})
