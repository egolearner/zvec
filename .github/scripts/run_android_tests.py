"""Parallel Android Emulator test runner using batched ADB commands."""

from __future__ import annotations

import concurrent.futures
import contextlib
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from mobile_test_summary import REQUIRED_DISKANN_COUNTS, verify_test_summary

# Schedule known slowest tests first to minimize parallel tail latency.
_SLOW_PRIORITY: dict[str, int] = {
    "collection_test": 100,
    "diskann_searcher_test": 98,
    "segment_test": 95,
    "hnsw_sparse_streamer_test": 90,
    "readonly_close_test": 80,
    "write_recovery_test": 75,
    "flat_streamer_buffer_time_test": 70,
    "hnsw_turbo_index_test": 65,
    "forward_filter_collection_test": 62,
    "concurrent_read_test": 60,
    "optimize_recovery_test": 55,
    "multi_chunk_cluster_test": 50,
    "buffer_storage_write_test": 45,
    "hnsw_streamer_test": 40,
    "flat_sparse_streamer_test": 35,
    "inverted_column_indexer_sequential_numbers_test": 30,
}

_SHARD_COUNTS: dict[str, int] = {
    "collection_test": 4,
    "diskann_searcher_test": 4,
    "hnsw_sparse_streamer_test": 4,
    "segment_test": 4,
    "hnsw_turbo_index_test": 4,
    "forward_filter_collection_test": 4,
}

_EXIT_CODE_RE = re.compile(r"EXIT_CODE=([0-9]+)")
_DEFAULT_WORKERS = 4


def _emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def _push(test_bin: Path, device_path: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["adb", "push", str(test_bin), device_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


class _SharedBinary:
    """Keep one device executable from the first shard through the last."""

    def __init__(self, device_path: str, count: int) -> None:
        self.device_path = device_path
        self._remaining = count
        self._lock = threading.Lock()
        self._present = False
        self._error: tuple[str, str] | None = None

    def prepare(self, test_bin: Path) -> tuple[str, str] | None:
        with self._lock:
            if self._present or self._error is not None:
                return self._error

            # Even a failed push can leave a large partial file on the device.
            self._present = True
            step = "push"
            try:
                proc = _push(test_bin, self.device_path)
                if proc.returncode == 0:
                    step = "chmod"
                    proc = subprocess.run(
                        ["adb", "shell", "chmod", "755", self.device_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                if proc.returncode != 0:
                    self._error = (
                        f"adb {step} failed (exit={proc.returncode})",
                        proc.stdout or "",
                    )
            except Exception as exc:
                self._error = (f"adb {step} failed", str(exc))
            if self._error is not None:
                self.cleanup()
            return self._error

    def release(self) -> None:
        with self._lock:
            self._remaining -= 1
            if self._remaining == 0:
                self.cleanup()

    def cleanup(self) -> None:
        # Called under the lock or after the executor has joined all workers.
        if self._present:
            proc = subprocess.run(
                ["adb", "shell", "rm", "-f", self.device_path], check=False
            )
            if proc.returncode == 0:
                self._present = False


def _run_one(
    device_test_dir: str,
    device_lib_dir: str,
    test_bin: Path,
    shard: int = 0,
    shared: _SharedBinary | None = None,
) -> tuple[str, bool, str, str, float]:
    t0 = time.monotonic()
    count = _SHARD_COUNTS.get(test_bin.name, 1)
    test_name = f"{test_bin.name}_shard_{shard}" if count > 1 else test_bin.name
    device_path = shared.device_path if shared else f"{device_test_dir}/{test_bin.name}"
    # Give each test its own working directory to avoid name collisions.
    work_dir = f"{device_test_dir}/workdir_{test_name}"
    executable = device_path
    setup = f"chmod 755 {device_path} && "
    shard_env = ""
    cleanup = f"{device_path} {work_dir}"
    if count > 1:
        # A distinct argv[0] lets timeout cleanup kill just this shard.
        executable = f"{work_dir}/{test_bin.name}"
        setup = f"ln -sf {device_path} {executable} && "
        shard_env = f"GTEST_TOTAL_SHARDS={count} GTEST_SHARD_INDEX={shard} "
        cleanup = work_dir
    else:
        push_proc = _push(test_bin, device_path)
        if push_proc.returncode != 0:
            return (
                test_name,
                False,
                f"adb push failed (exit={push_proc.returncode})",
                push_proc.stdout or "",
                time.monotonic() - t0,
            )

    # Link/copy helper binaries into working directory so crash_recovery tests
    # (which fork+exec data_generator / collection_optimizer) can find them.
    # Use `if` inside the loop so a missing optional helper never makes the
    # loop exit non-zero and skip running the test.
    # GTEST_COLOR=no keeps the required summary machine-readable.
    shell_cmd = (
        f"mkdir -p {work_dir} && "
        f"for h in {device_test_dir}/data_generator {device_test_dir}/collection_optimizer; do "
        f'if [ -f "$h" ]; then ln -sf "$h" {work_dir}/ || cp "$h" {work_dir}/; fi; done && '
        f"{setup}"
        f"(cd {work_dir} && GTEST_COLOR=no {shard_env}LD_LIBRARY_PATH={device_lib_dir} {executable} 2>&1); "
        f"rc=$?; rm -rf {cleanup} 2>/dev/null || true; echo EXIT_CODE=$rc"
    )

    try:
        if shared is not None:
            error = shared.prepare(test_bin)
            if error is not None:
                return (test_name, False, *error, time.monotonic() - t0)
        proc = subprocess.run(
            ["adb", "shell", shell_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=600,
            check=False,
        )
        output = proc.stdout or ""
        adb_exit = proc.returncode
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or ""
        output = (
            raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        )
        adb_exit = 124
        subprocess.run(
            [
                "adb",
                "shell",
                f"pkill -f '^{executable}$'; rm -rf {cleanup}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    finally:
        if shared is not None:
            shared.release()

    elapsed = time.monotonic() - t0
    output = output.replace("\r\n", "\n").replace("\r", "")
    matches = _EXIT_CODE_RE.findall(output)
    exit_code = int(matches[-1]) if matches else None
    clean_output = "\n".join(
        line for line in output.splitlines() if "EXIT_CODE=" not in line
    )

    if adb_exit in (124, 137):
        passed, reason = False, "timed out after 600 seconds"
    elif adb_exit != 0:
        passed, reason = False, f"adb exit={adb_exit}"
    elif exit_code is None:
        passed, reason = False, "missing device exit code"
    elif exit_code != 0:
        passed, reason = False, f"exit={exit_code}"
    else:
        passed, reason = verify_test_summary(test_bin.name, clean_output)

    return (test_name, passed, reason, clean_output, elapsed)


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        _emit(
            "Usage: run_android_tests.py <device_test_dir> <device_lib_dir> <test_bin>..."
        )
        return 2

    device_test_dir = argv[1]
    device_lib_dir = argv[2]
    test_bins = [Path(arg) for arg in argv[3:]]
    test_bins.sort(key=lambda p: (-_SLOW_PRIORITY.get(p.name, 0), p.name))

    total = sum(_SHARD_COUNTS.get(tb.name, 1) for tb in test_bins)
    workers = _DEFAULT_WORKERS
    _emit(f"Running {total} unit tests on emulator (parallel={workers})...")
    passed_tests: set[str] = set()
    failed_names: list[str] = []

    # Wait for all workers before fallback cleanup if some shards never ran.
    with (
        contextlib.ExitStack() as stack,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        futures = []
        for tb in test_bins:
            count = _SHARD_COUNTS.get(tb.name, 1)
            shared = None
            if count > 1:
                shared = _SharedBinary(f"{device_test_dir}/{tb.name}", count)
                stack.callback(shared.cleanup)
            futures.extend(
                executor.submit(
                    _run_one, device_test_dir, device_lib_dir, tb, shard, shared
                )
                for shard in range(count)
            )
        for fut in concurrent.futures.as_completed(futures):
            test_name, ok, reason, out, elapsed = fut.result()
            if ok:
                passed_tests.add(test_name)
            else:
                failed_names.append(test_name)
            completed = len(passed_tests) + len(failed_names)
            if ok:
                _emit(f"  [{completed}/{total}] PASS {test_name} ({elapsed:.1f}s)")
            else:
                _emit(
                    f"::group::FAIL [{completed}/{total}] {test_name} "
                    f"({elapsed:.1f}s): {reason}"
                )
                _emit(out.rstrip("\n"))
                _emit("::endgroup::")

    _emit("")
    _emit("=" * 60)
    _emit(" Test Summary")
    _emit("=" * 60)
    _emit(f"  Total  : {total}")
    _emit(f"  Passed : {len(passed_tests)}")
    _emit(f"  Failed : {len(failed_names)}")
    if failed_names:
        _emit("\n  Failed tests:")
        for name in failed_names:
            _emit(f"    - {name}")
    _emit("=" * 60)

    missing_required = [t for t in REQUIRED_DISKANN_COUNTS if t not in passed_tests]
    if missing_required:
        _emit(
            "Required DiskAnn tests did not complete successfully: "
            f"{' '.join(missing_required)}"
        )
        return 1
    if len(passed_tests) != total or failed_names:
        _emit(f"Only {len(passed_tests)}/{total} Android tests completed successfully")
        return 1
    _emit("All tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
