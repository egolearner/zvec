"""Exercise Android GTest scheduling and shared executable lifetime without ADB."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest import mock

import run_android_tests as runner

_ARGS = ["runner", "/tests", "/lib", "collection_test", *runner.REQUIRED_DISKANN_COUNTS]
_REMOVE = ["adb", "shell", "rm", "-f", "/tests/collection_test"]


def _adb(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    if cmd[:2] == ["adb", "push"] or cmd[2] == "rm":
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
    def test_shared_binary_lifetime_and_required_counts(self) -> None:
        assert runner._SHARD_COUNTS == {
            "collection_test": 4,
            "diskann_searcher_test": 4,
            "hnsw_sparse_streamer_test": 4,
            "segment_test": 4,
            "hnsw_turbo_index_test": 4,
            "forward_filter_collection_test": 4,
        }
        with mock.patch.object(runner.subprocess, "run", side_effect=_adb) as run:
            assert runner.main(_ARGS) == 0
        calls = [call.args[0] for call in run.call_args_list]
        push = ["adb", "push", "collection_test", "/tests/collection_test"]
        assert calls.count(push) == calls.count(_REMOVE) == 1
        assert calls[0] == push
        assert calls[-1] == _REMOVE
        shells = [cmd[2] for cmd in calls if cmd[1] == "shell" and cmd[2] != "rm"]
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

    def test_one_truncated_shard_fails_the_run(self) -> None:
        def truncated(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "GTEST_SHARD_INDEX=2" in cmd[2]:
                return subprocess.CompletedProcess(cmd, 0, "EXIT_CODE=0\n")
            return _adb(cmd, **kwargs)

        with mock.patch.object(runner.subprocess, "run", side_effect=truncated) as run:
            assert runner.main(_ARGS) == 1
        assert run.call_args.args[0] == _REMOVE

    def test_push_failure_cleans_up_without_spawning(self) -> None:
        failed = subprocess.CompletedProcess([], 1, "no space")
        with mock.patch.object(runner.subprocess, "run", return_value=failed) as run:
            assert runner.main(_ARGS) == 1
        assert run.call_count == 2
        assert run.call_args.args[0] == _REMOVE

    def test_timeout_cleanup_does_not_kill_siblings(self) -> None:
        with mock.patch.object(
            runner.subprocess,
            "run",
            side_effect=[subprocess.TimeoutExpired("adb", 600), None],
        ) as run:
            name, ok, reason, _, _ = runner._run_one(
                "/tests", "/lib", Path("segment_test"), 3
            )
        assert name == "segment_test_shard_3"
        assert not ok
        assert "timed out" in reason
        work = "/tests/workdir_segment_test_shard_3"
        assert (
            run.call_args.args[0][2]
            == f"pkill -f '^{work}/segment_test$'; rm -rf {work}"
        )
