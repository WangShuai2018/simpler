#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-serial-chain task graph for the die-affinity comparison.

die_chain_orch builds two serial chains (tasks 0..L-1 and L..2L-1) with sparse
cross-chain edges j -> L+j whenever chain-0 index j is a multiple of G.

- Correctness runs it under the original percounter schedule (free-for-all, policy
  ALL) and under task-to-die pinning (TASK_PIN), both checked against the same
  topological-order model: pinning tasks to dies must not change the result.
- A per-task die mask (die_pin_die1_tasks) must give the same result for the
  split pinning and for pinnings no split can express.
- The benchmark (manual, a5 only) runs the whole device under free-for-all vs
  TASK_PIN and reports the difference from the on-chip aicore_wall marker.

TASK_PIN pins chain 1 to die 1, so it needs two physical dies: on single-die sim
die-1 tasks would never be drawn. Those cases run on a5 only.
"""

import statistics
from pathlib import Path

import pytest
import torch

import simpler.task_interface as task_interface
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker
from simpler_setup.scene_test import compile_chip_callable_spec
from simpler_setup.tools.strace_timing import parse_spans

pytestmark = [pytest.mark.platforms(["a5", "a5sim"]), pytest.mark.runtime("percounter"), pytest.mark.device_count(1)]

# CallConfig.die_sched_policy values; mirror CallConfig::DieSchedPolicy.
_DIE_SCHED_ALL = 0
_DIE_SCHED_TASK_PIN = 3

# The add_scalar / add kernels are fixed to one 128x128 float32 tile.
_TILE = 128 * 128

_AICORE_WALL = "chip.run.runner_run.aicore_wall"


def _build_chain_callable(platform):
    vector_kernels = Path(__file__).resolve().parents[2] / "host_build_graph/vector_example/kernels"
    spec = {
        "orchestration": {
            "source": str(Path(__file__).resolve().parent / "kernels/orchestration/die_chain_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT, D.IN, D.IN],  # buf tensor, then scalars chain_len, cross_stride
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(vector_kernels / "aiv/kernel_add_scalar.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.OUT],
            },
            {
                "func_id": 1,
                "source": str(vector_kernels / "aiv/kernel_add.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.IN, D.OUT],
            },
        ],
    }
    return compile_chip_callable_spec(spec, platform, "percounter", (__file__, platform, "percounter"))


def _chain_input(chain_len):
    """Buffer of 2*L+1 tiles. The last tile (row 2L) is task 0's input, seeded to
    0; output rows start at -1 so an unwritten tile is visible."""
    rows = 2 * chain_len + 1
    host = torch.full((rows * _TILE,), -1.0, dtype=torch.float32)
    host[2 * chain_len * _TILE :] = 0.0
    return host


def _chain_golden(chain_len, cross_stride):
    """Per-tile constant value (every element of a tile is equal), by task id.

    Mirrors die_chain_orch: chain 0 is add_scalar(+1); chain 1 uses add_scalar(+1)
    except at a join with both a within-chain and a cross-chain producer, which
    adds the two producer tiles."""
    val = [0.0] * (2 * chain_len)
    for j in range(chain_len):  # chain 0; task 0 reads the seeded 0 tile
        val[j] = (0.0 if j == 0 else val[j - 1]) + 1.0
    for j in range(chain_len):  # chain 1
        row = chain_len + j
        has_cross = j % cross_stride == 0
        has_local = j >= 1
        if has_local and has_cross:
            val[row] = val[chain_len + j - 1] + val[j]
        else:
            val[row] = (val[j] if has_cross else val[chain_len + j - 1]) + 1.0
    return val


def _run_chain(
    worker,
    handle,
    buf,
    host,
    chain_len,
    cross_stride,
    *,
    policy=_DIE_SCHED_ALL,
    split=0,
    die1_tasks=(),
    output_prefix=None,
):
    worker.copy_to(buf, host)
    args = TaskArgs()
    args.add_tensor(buf.tensor(shapes=(2 * chain_len + 1, _TILE), dtype=DataType.FLOAT32), TensorArgType.INOUT)
    args.add_scalar(chain_len)
    args.add_scalar(cross_stride)
    config = CallConfig()
    config.die_sched_policy = policy
    config.die_pin_split = split
    config.die_pin_die1_tasks = list(die1_tasks)
    if output_prefix is not None:
        config.output_prefix = str(output_prefix)
    worker.run(handle, args, config)
    assert worker.scheduler_runtime_mode == 5
    out = torch.empty_like(host)
    worker.copy_from(out, buf)
    return out


def _assert_chain_golden(out, chain_len, golden):
    for row in range(2 * chain_len):
        base = row * _TILE
        assert torch.all(out[base : base + _TILE] == golden[row]), f"task {row} != {golden[row]}"


def _aicore_walls(log_dir):
    """aicore_wall durations (ns), ordered by invocation id."""
    samples = []
    for log_file in sorted(Path(log_dir).glob("host.*.log")):
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for span in parse_spans(lines):
            if span.name == _AICORE_WALL:
                samples.append((span.inv, span.dur))
    samples.sort()
    return [dur for _, dur in samples]


def test_die_chain_correctness(st_platform, st_device_ids):
    chain_len, cross_stride = 20, 5
    worker = Worker(level=2, platform=st_platform, runtime="percounter", device_id=int(st_device_ids[0]))
    buf = None
    try:
        handle = worker.register(_build_chain_callable(st_platform))
        worker.init()
        host = _chain_input(chain_len)
        buf = worker.malloc(host.nbytes)
        out = _run_chain(worker, handle, buf, host, chain_len, cross_stride)  # policy ALL
        _assert_chain_golden(out, chain_len, _chain_golden(chain_len, cross_stride))
    finally:
        if buf is not None:
            worker.free(buf)
        worker.close()


def test_die_chain_task_pin_matches(st_platform, st_device_ids):
    if st_platform != "a5":
        pytest.skip("TASK_PIN pins chain 1 to die 1; single-die sim would never draw its tasks")
    chain_len, cross_stride = 20, 5
    worker = Worker(level=2, platform=st_platform, runtime="percounter", device_id=int(st_device_ids[0]))
    buf = None
    try:
        handle = worker.register(_build_chain_callable(st_platform))
        worker.init()
        host = _chain_input(chain_len)
        buf = worker.malloc(host.nbytes)
        # split=chain_len: ids 0..L-1 (chain 0) pin to die 0, ids L..2L-1 (chain 1) to die 1.
        out = _run_chain(
            worker, handle, buf, host, chain_len, cross_stride, policy=_DIE_SCHED_TASK_PIN, split=chain_len
        )
        _assert_chain_golden(out, chain_len, _chain_golden(chain_len, cross_stride))
    finally:
        if buf is not None:
            worker.free(buf)
        worker.close()


def test_die_chain_task_pin_mask_matches(st_platform, st_device_ids):
    if st_platform != "a5":
        pytest.skip("TASK_PIN pins tasks to die 1; single-die sim would never draw them")
    chain_len, cross_stride = 20, 5
    golden = _chain_golden(chain_len, cross_stride)
    worker = Worker(level=2, platform=st_platform, runtime="percounter", device_id=int(st_device_ids[0]))
    buf = None
    try:
        handle = worker.register(_build_chain_callable(st_platform))
        worker.init()
        host = _chain_input(chain_len)
        buf = worker.malloc(host.nbytes)
        pinnings = {
            "chain 1 on die 1, the split=L pinning": range(chain_len, 2 * chain_len),
            "chain 0 on die 1, which no split expresses": range(chain_len),
            "odd ids on die 1, every chain edge crosses dies": range(1, 2 * chain_len, 2),
        }
        for name, die1 in pinnings.items():
            out = _run_chain(
                worker, handle, buf, host, chain_len, cross_stride, policy=_DIE_SCHED_TASK_PIN, die1_tasks=die1
            )
            try:
                _assert_chain_golden(out, chain_len, golden)
            except AssertionError as error:
                raise AssertionError(f"{name}: {error}") from error
    finally:
        if buf is not None:
            worker.free(buf)
        worker.close()


@pytest.mark.manual(["a5"])
def test_die_chain_affinity_benchmark(st_platform, st_device_ids, tmp_path):
    if st_platform != "a5":
        pytest.skip("die-affinity comparison needs two physical dies; sim is one die")
    chain_len, cross_stride, repeats = 20, 5, 20
    worker = Worker(level=2, platform=st_platform, runtime="percounter", device_id=int(st_device_ids[0]))
    buf = None
    prefix = tmp_path / "artifacts"
    prefix.mkdir()
    try:
        handle = worker.register(_build_chain_callable(st_platform))
        worker.init()
        host = _chain_input(chain_len)
        buf = worker.malloc(host.nbytes)
        golden = _chain_golden(chain_len, cross_stride)

        def run_batch(policy, split):
            for _ in range(repeats):
                out = _run_chain(
                    worker, handle, buf, host, chain_len, cross_stride, policy=policy, split=split, output_prefix=prefix
                )
                _assert_chain_golden(out, chain_len, golden)

        run_batch(_DIE_SCHED_ALL, 0)  # method A: original free-for-all schedule
        run_batch(_DIE_SCHED_TASK_PIN, chain_len)  # method B: chain 0 -> die 0, chain 1 -> die 1
        task_interface._native_flush_host_log()

        log_dir = Path(str(task_interface._native_host_log_directory()))
        walls = _aicore_walls(log_dir)
        assert len(walls) >= 2 * repeats, f"found only {len(walls)} aicore_wall markers"
        walls = walls[-2 * repeats :]
        free_for_all, task_pin = walls[:repeats], walls[repeats:]
        median_a = statistics.median(free_for_all)
        median_b = statistics.median(task_pin)
        speedup = (median_a - median_b) / median_a
        print(
            f"\ndie-chain full-device: free-for-all median aicore_wall={median_a / 1000:.1f}us "
            f"task-pin={median_b / 1000:.1f}us task_pin_speedup={speedup:.2%} "
            f"(chain_len={chain_len} cross_stride={cross_stride} repeats={repeats})"
        )
        assert median_a > 0 and median_b > 0
    finally:
        if buf is not None:
            worker.free(buf)
        worker.close()
