import platform
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from numpy._core._multiarray_umath import __cpu_features__

import config

CPU_FEATURES = ["SSE42", "AVX2", "FMA3", "AVX512F", "AVX512VNNI", "ASIMD", "ASIMDDP"]


def cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def environment() -> dict:
    return {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "cpu_features": {name: bool(__cpu_features__.get(name, False)) for name in CPU_FEATURES},
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "execution_provider": "CPUExecutionProvider",
        "intra_op_num_threads": config.THREADS,
        "inter_op_num_threads": config.THREADS,
        "batch_size": config.LATENCY_BATCH,
    }


def measure(session: ort.InferenceSession, feed: dict) -> list[float]:
    for _ in range(config.LATENCY_WARMUP):
        session.run(None, feed)
    times = []
    for _ in range(config.LATENCY_ITERS):
        start = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - start)
    return [t * 1000 for t in times]


def latency(sessions: dict[str, ort.InferenceSession], image: np.ndarray) -> dict:
    feed = {config.INPUT_NAME: image}
    times = {name: [] for name in sessions}
    for r in range(1, config.LATENCY_ROUNDS + 1):
        for name, session in sessions.items():
            round_times = measure(session, feed)
            times[name].append(round_times)
            print(f"  раунд {r}, {name}: p50 {np.percentile(round_times, 50):.2f} мс")
    result = {}
    for name, rounds in times.items():
        flat = [t for round_times in rounds for t in round_times]
        result[name] = {
            "p50_ms": float(np.percentile(flat, 50)),
            "p95_ms": float(np.percentile(flat, 95)),
            "p50_by_round_ms": [float(np.percentile(rt, 50)) for rt in rounds],
            "times_ms": rounds,
        }
    return result


def measured(a: dict, b: dict) -> bool:
    lo_a, hi_a = min(a["p50_by_round_ms"]), max(a["p50_by_round_ms"])
    lo_b, hi_b = min(b["p50_by_round_ms"]), max(b["p50_by_round_ms"])
    return hi_a < lo_b or hi_b < lo_a


def format_latency(lat: dict, sizes: dict[str, float]) -> str:
    lines = ["| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |", "|---|---|---|---|---|"]
    for name, v in lat.items():
        rounds = ", ".join(f"{p:.2f}" for p in v["p50_by_round_ms"])
        lines.append(f"| {name} | {sizes[name]:.2f} | {v['p50_ms']:.2f} | {v['p95_ms']:.2f} | {rounds} |")
    return "\n".join(lines)
