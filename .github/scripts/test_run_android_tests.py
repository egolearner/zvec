"""Exercise Android GTest scheduling and shared executable lifetime without ADB."""

from __future__ import annotations

import contextlib
import subprocess
import threading
import unittest
from unittest import mock

import run_android_tests as runner

_ARGS = ["runner", "/tests", "/lib", "collection_test", *runner.REQUIRED_DISKANN_COUNTS]
_PUSH = ["adb", "push", "collection_test", "/tests/collection_test"]
_CHMOD = ["adb", "shell", "chmod", "755", "/tests/collection_test"]
_REMOVE = ["adb", "shell", "rm", "-f", "/tests/collection_test"]


def _adb(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    if cmd[:2] == ["adb", "push"] or cmd[2] in {"rm", "chmod"}:
        return subprocess.CompletedProcess(cmd, 0, "")
    count = next(
        (n for test, n in runner.REQUIRED_DISKANN_COUNTS.items() if test in cmd[2]), 3
    )
    return subprocess.CompletedProcess(
        cmd,
        0,
        f"[==========] {count} tests from 1 test suite ran.\n"
        f"[  PASSED  ] {count} tests.\nEXIT_CODE=0\n",
    )


class AndroidShardsTest(unittest.TestCase):
    def test_lazy_push_and_cleanup_between_binaries(self) -> None:
        # A single worker makes the boundaries between binaries deterministic.
        with (
            mock.patch.object(runner, "_DEFAULT_WORKERS", 1),
            mock.patch.object(runner.subprocess, "run", side_effect=_adb) as run,
        ):
            assert runner.main([*_ARGS, "segment_test"]) == 0

        calls = [call.args[0] for call in run.call_args_list]
        for name in ("collection_test", "segment_test"):
            path = f"/tests/{name}"
            assert calls.pop(0) == ["adb", "push", name, path]
            assert calls.pop(0) == ["adb", "shell", "chmod", "755", path]
            for i in range(4):
                cmd = calls.pop(0)[2]
                assert f"GTEST_SHARD_INDEX={i}" in cmd
                assert f"ln -sf {path} " in cmd
                assert "chmod" not in cmd
            assert calls.pop(0) == ["adb", "shell", "rm", "-f", path]
        assert calls[0][1] == "push"
        assert calls[0][2] in runner.REQUIRED_DISKANN_COUNTS
        assert len(calls) == 2 * len(runner.REQUIRED_DISKANN_COUNTS)

    def test_shared_binary_lifetime_and_required_counts(self) -> None:
        assert runner._SHARD_COUNTS == {
            "collection_test": 4,
            "diskann_searcher_test": 4,
            "hnsw_sparse_streamer_test": 4,
            "segment_test": 4,
            "hnsw_turbo_index_test": 4,
            "forward_filter_collection_test": 4,
        }
        started = threading.Barrier(4, timeout=10)

        def parallel(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "GTEST_SHARD_INDEX" in cmd[2]:
                started.wait()
            return _adb(cmd, **kwargs)

        with mock.patch.object(runner.subprocess, "run", side_effect=parallel) as run:
            assert runner.main(_ARGS) == 0
        calls = [call.args[0] for call in run.call_args_list]
        assert calls.count(_PUSH) == calls.count(_CHMOD) == calls.count(_REMOVE) == 1
        assert calls[:2] == [_PUSH, _CHMOD]
        shells = [cmd[2] for cmd in calls if "GTEST_COLOR=no" in cmd[2]]
        assert len(shells) == 6
        for i in range(4):
            work = f"/tests/workdir_collection_test_shard_{i}"
            (cmd,) = [s for s in shells if f"GTEST_SHARD_INDEX={i}" in s]
            assert "GTEST_TOTAL_SHARDS=4" in cmd
            assert f"cd {work} " in cmd
            assert f"ln -sf /tests/collection_test {work}/collection_test" in cmd
            assert f"rm -rf {work} " in cmd
        for name in runner.REQUIRED_DISKANN_COUNTS:
            (cmd,) = [s for s in shells if f"/tests/{name} " in s]
            assert "GTEST_SHARD" not in cmd
            assert "GTEST_TOTAL_SHARDS" not in cmd

    def test_incorrect_required_diskann_count_fails_the_run(self) -> None:
        def short(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            result = _adb(cmd, **kwargs)
            if "diskann_mobile_compat_test" in cmd[2]:
                result.stdout = result.stdout.replace("10 tests", "9 tests")
            return result

        with mock.patch.object(runner.subprocess, "run", side_effect=short):
            assert runner.main(_ARGS) == 1

    def test_one_truncated_shard_fails_the_run(self) -> None:
        def truncated(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "GTEST_SHARD_INDEX=2" in cmd[2]:
                return subprocess.CompletedProcess(cmd, 0, "EXIT_CODE=0\n")
            return _adb(cmd, **kwargs)

        with mock.patch.object(runner.subprocess, "run", side_effect=truncated) as run:
            assert runner.main(_ARGS) == 1
        assert [call.args[0] for call in run.call_args_list].count(_REMOVE) == 1

    def test_setup_failure_removes_partial_file_without_retry(self) -> None:
        for failed in (_PUSH, _CHMOD):
            with self.subTest(failed=failed):

                def fail(
                    cmd: list[str], *, step=failed, **kwargs: object
                ) -> subprocess.CompletedProcess[str]:
                    if cmd == step:
                        return subprocess.CompletedProcess(cmd, 1, "no space")
                    return _adb(cmd, **kwargs)

                with (
                    mock.patch.object(
                        runner.subprocess, "run", side_effect=fail
                    ) as run,
                    mock.patch.object(runner, "_emit") as emit,
                ):
                    assert runner.main(_ARGS) == 1
                calls = [call.args[0] for call in run.call_args_list]
                setup = [_PUSH] if failed == _PUSH else [_PUSH, _CHMOD]
                assert calls[: len(setup) + 1] == [*setup, _REMOVE]
                assert len(calls) == len(setup) + 1 + 2 * len(
                    runner.REQUIRED_DISKANN_COUNTS
                )
                assert emit.call_args_list.count(mock.call("no space")) == 4

    def test_timeout_cleanup_does_not_kill_siblings(self) -> None:
        def timeout(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "GTEST_SHARD_INDEX=3" in cmd[2]:
                raise subprocess.TimeoutExpired("adb", 600)
            return _adb(cmd, **kwargs)

        with (
            mock.patch.object(runner.subprocess, "run", side_effect=timeout) as run,
            mock.patch.object(runner, "_emit") as emit,
        ):
            assert runner.main(_ARGS) == 1
        assert any(
            "collection_test_shard_3" in call.args[0] and "timed out" in call.args[0]
            for call in emit.call_args_list
        )
        calls = [call.args[0] for call in run.call_args_list]
        work = "/tests/workdir_collection_test_shard_3"
        kill = ["adb", "shell", f"pkill -f '^{work}/collection_test$'; rm -rf {work}"]
        assert calls.count(kill) == calls.count(_REMOVE) == 1
        assert calls.index(kill) < calls.index(_REMOVE)

    def test_incomplete_submission_cleans_up_after_worker(self) -> None:
        executor = runner.concurrent.futures.ThreadPoolExecutor
        submit = executor.submit

        def submit_once(pool, fn, *args):
            if args[3] == 1:
                raise InterruptedError("interrupted submission")
            return submit(pool, fn, *args)

        with (
            mock.patch.object(executor, "submit", submit_once),
            mock.patch.object(runner.subprocess, "run", side_effect=_adb) as run,
            contextlib.suppress(InterruptedError),
        ):
            runner.main(_ARGS)
        calls = [call.args[0] for call in run.call_args_list]
        assert calls[:2] == [_PUSH, _CHMOD]
        assert calls.count(_REMOVE) == 1
        assert "GTEST_SHARD_INDEX=0" in calls[-2][2]
        assert calls[-1] == _REMOVE
