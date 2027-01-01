"""Opt-in Windows memory guard for a single foreground, resumable Act 1 command."""
import ctypes
from pathlib import Path
import subprocess
import sys
import time
import uuid

TOOLS = Path(__file__).resolve().parent
SCRIPTS = {"act_duel.py","act_relative.py","act_duel_eval.py","act_relative_eval.py","act_duel_twin.py","act_selected.py","act_practice.py"}


def free_mib():
    # MEMORYSTATUSEX contains two DWORDs followed by seven uint64 values.
    buf = (ctypes.c_uint64*8)()
    buf[0] = ctypes.sizeof(buf)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        raise ctypes.WinError()
    return buf[2]>>20,buf[4]>>20


def ready(memory,twin):
    ram,commit = memory
    return ram>=(2100 if twin else 1740) and commit>=(3550 if twin else 2550)


def pressure(memory,consecutive):
    ram,commit = memory
    if ram<760 or commit<820:
        return 3
    return consecutive+1 if ram<960 or commit<1080 else 0


def claim(marker,token):
    try:
        with marker.open("xb") as f:
            f.write(token)
    except FileExistsError:
        return False
    return True


def release(marker,token):
    try:
        if marker.read_bytes()==token:
            marker.unlink()
    except FileNotFoundError:
        pass


def wait_for_space(paths,twin,sample=free_mib,pause=time.sleep):
    stable = 0
    for i in range(540):
        if any(path.exists() for path in paths):
            raise RuntimeError("STOP requested before host start")
        memory = sample()
        stable = stable+1 if ready(memory,twin) else 0
        if stable>=2:
            print("Ready, available physical and commit MiB",*memory,flush=True)
            return
        if i%12==0:
            print("Checking physical and commit headroom MiB",*memory,flush=True)
        pause(10)
    raise RuntimeError("Insufficient available memory. Resume the same phase later.")


def watch(process,marker,sample=free_mib):
    token = ("reserve-"+uuid.uuid4().hex).encode("ascii")
    low = 0
    owned = False
    try:
        while True:
            try:
                return process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if owned:
                continue
            try:
                memory = sample()
                low = pressure(memory,low)
            except OSError:
                memory,low = ("unknown","unknown"),3
            if low>=3:
                owned = claim(marker,token)
                if owned:
                    print("Requesting stop at next block. Available physical and commit MiB",*memory,
                          flush=True)
    finally:
        if owned and process.poll() is not None:
            release(marker,token)


def main(argv):
    if sys.platform!="win32":
        raise RuntimeError("The memory guard needs Windows")
    if argv==["--probe"]:
        print("Available physical and commit MiB",*free_mib())
        return 0
    if len(argv)<4:
        raise ValueError("Use -Options @{ReserveMemory=$true} with quiet.ps1 acts Run")
    path = Path(argv[0]).resolve()
    if (path.parent!=TOOLS or path.name not in SCRIPTS or argv.count("--out")!=1 or
            argv[1] not in ("train","dev","test","run","export")):
        raise ValueError("Guard only one resumable Act 1 run")
    out = Path(argv[argv.index("--out")+1]).resolve()
    home = out/"duel-v1"
    if not (home/"lock.json").is_file():
        raise ValueError("Use a prepared local opening bank")
    marker = home/"STOP"
    wait_for_space([out/"STOP",marker],path.name=="act_duel_twin.py" and argv[1]=="run")
    # Inherit the quiet launcher's CPU mask, thread limits and pipes. No restart or changed game args.
    flags = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
    with subprocess.Popen([sys.executable,"-B","-u",*argv],creationflags=flags,
                          stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr) as process:
        return watch(process,marker)


if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))
