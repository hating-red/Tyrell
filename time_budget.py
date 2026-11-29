"""Wall-clock supervision shared by the official CLI and the local diagnostics."""
import math
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


def available_cpus():
    affinity = getattr(os, "sched_getaffinity", None)
    try:
        count = len(affinity(0)) if affinity else os.cpu_count()
    except OSError:
        count = os.cpu_count()
    return max(1, min(8, count or 1))


def limit_openmp():
    maximum = available_cpus()
    try:
        requested = int(os.environ.get("OMP_NUM_THREADS", maximum))
    except ValueError:
        requested = maximum
    os.environ["OMP_NUM_THREADS"] = str(max(1, min(requested, maximum)))


def time_limit(value=7200):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("TYRELL_TIME_LIMIT must be a positive finite number")
    return min(7200.0, seconds)


def shutdown_reserve(limit):
    # Include interpreter startup/shutdown and process-tree termination, also in short smoke tests.
    return min(30.0, limit / 240)


def worker_command(script, deadline, args):
    return [sys.executable, "-B", "-u", str(script), "--worker-deadline", str(deadline), *args]


def pop_worker_deadline():
    if sys.argv[1:2] == ["--worker-deadline"]:
        deadline = float(sys.argv[2])
        del sys.argv[1:3]
        return deadline
    return None


def run_until(command, deadline, **popen_options):
    """Include process startup in the timeout and terminate model descendants on expiry."""
    import psutil

    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(command, 0)
    with subprocess.Popen(command, **popen_options) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=max(0, deadline - time.monotonic()))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Freeze each parent before enumerating children so no new worker is missed.
            try:
                pending = [psutil.Process(proc.pid)]
            except psutil.NoSuchProcess:
                pending = []
            while pending:
                process = pending.pop()
                try:
                    process.suspend()
                    pending.extend(process.children())
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            raise
        return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def _bundled_openmp():
    """Locate a working wheel OpenMP runtime when the Linux loader lacks libgomp.so.1.

    Slim containers often miss the system libgomp that LightGBM links against, while the
    scikit-learn and XGBoost wheels ship their own copy."""
    import ctypes
    try:
        ctypes.CDLL("libgomp.so.1")
        return None
    except OSError:
        pass
    from importlib import metadata
    for package in ("scikit-learn", "xgboost"):
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        for entry in dist.files or ():
            if not entry.match(package.replace("-", "_") + ".libs/libgomp-*.so.1*"):
                continue
            runtime = Path(dist.locate_file(entry)).resolve()
            try:
                ctypes.CDLL(str(runtime))
            except OSError:
                continue
            return runtime
    return None


def supervised_exit(command, deadline, **popen_options):
    try:
        with ExitStack() as resources:
            runtime = None
            if sys.platform == "linux":
                try:
                    runtime = _bundled_openmp()
                except Exception:
                    runtime = None
            if runtime:
                from tempfile import TemporaryDirectory

                # The dynamic loader reads LD_LIBRARY_PATH at process startup. Keep the alias
                # alive for this worker and all of its model subprocesses.
                directory = resources.enter_context(TemporaryDirectory(prefix="tyrell-openmp-"))
                (Path(directory) / "libgomp.so.1").symlink_to(runtime)
                env = popen_options.get("env")
                child_env = dict(os.environ if env is None else env)
                previous = child_env.get("LD_LIBRARY_PATH")
                child_env["LD_LIBRARY_PATH"] = directory + (os.pathsep + previous if previous else "")
                popen_options["env"] = child_env
                print(f"OPENMP alias libgomp.so.1 -> {runtime.name}", file=sys.stderr, flush=True)
            return run_until(command, deadline, **popen_options).returncode
    except subprocess.TimeoutExpired:
        print("Wall-clock deadline reached; stopped the worker tree.", file=sys.stderr, flush=True)
        return 124
