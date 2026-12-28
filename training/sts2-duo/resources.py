"""Low-duty telemetry. Device-wide NVML usage includes other applications."""
import ctypes
import os
import threading
import time
import psutil
import pynvml as nv

MIB = 2**20


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length",ctypes.c_ulong),("load",ctypes.c_ulong)] + [
        (k,ctypes.c_ulonglong) for k in ("phys","available","commit","availableCommit",
                                        "virtual","availableVirtual","extended")]


def commit_free():
    if os.name == "nt":
        x = MemoryStatus()
        x.length = ctypes.sizeof(x)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):
            return int(x.availableCommit/MIB)
    return int((psutil.virtual_memory().available+psutil.swap_memory().free)/MIB)


def gpu():
    try:
        nv.nvmlInit()
        return nv.nvmlDeviceGetHandleByIndex(0)
    except nv.NVMLError:
        return None


def sample(handle, owner=None, child=None):
    point = dict(t=time.time(),commit_free=commit_free(),ram_free=round(psutil.virtual_memory().available/MIB))
    for name,p in (("python_rss",owner),("host_rss",child)):
        if p:
            try:
                point[name]=round(p.memory_info().rss/MIB,2)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
    if handle:
        try:
            mem = nv.nvmlDeviceGetMemoryInfo(handle)
            point.update(vram_used=round(mem.used/MIB,2),vram_free=round(mem.free/MIB,2),
                         gpu_util=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                         gpu_c=nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU))
        except nv.NVMLError:
            pass
    return point


def cuda_guard(*, start=True):
    point = sample(gpu())
    # Leave room for a Windows CUDA runtime, model and host. Do not evict any other client.
    if start and (point["commit_free"]<3650 or point.get("vram_free",0)<1450):
        raise RuntimeError(f"low headroom for CUDA startup: {point}")
    return point


def brief(points):
    if not points:
        return {}
    out = {}
    for key in ("vram_used","vram_free","gpu_c","gpu_util","python_rss","host_rss","ram_free","commit_free"):
        xs = [p[key] for p in points if key in p]
        if xs:
            out[key] = {"min":min(xs),"max":max(xs),"mean":round(sum(xs)/len(xs),2)}
    return out


class Monitor:
    def __init__(self,proc):
        self.points = []
        self.done = threading.Event()
        self.me = psutil.Process()
        self.host = psutil.Process(proc.pid)
        self.handle = gpu()

    def __enter__(self):
        def run():
            while not self.done.is_set():
                self.points.append(sample(self.handle,self.me,self.host))
                self.done.wait(.5)
        self.thread = threading.Thread(target=run,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.done.set()
        self.thread.join(timeout=2)
