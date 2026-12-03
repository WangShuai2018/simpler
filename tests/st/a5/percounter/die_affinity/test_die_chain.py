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
cross-chain edges j -> L+j whenever chain-0 index j is a multiple of G. This
correctness test runs it under the original percounter schedule (free-for-all,
policy ALL) and checks the result against a topological-order model. It is the
same workload the die-affinity benchmark will later run under task-to-die pinning.
"""

from pathlib import Path

import pytest
import torch

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker
from simpler_setup.scene_test import compile_chip_callable_spec

pytestmark = [pytest.mark.platforms(["a5", "a5sim"]), pytest.mark.runtime("percounter"), pytest.mark.device_count(1)]

# The add_scalar / add kernels are fixed to one 128x128 float32 tile.
_TILE = 128 * 128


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


def test_die_chain_correctness(st_platform, st_device_ids):
    chain_len, cross_stride = 20, 5
    worker = Worker(level=2, platform=st_platform, runtime="percounter", device_id=int(st_device_ids[0]))
    buf = None
    try:
        handle = worker.register(_build_chain_callable(st_platform))
        worker.init()
        host = _chain_input(chain_len)
        buf = worker.malloc(host.nbytes)
        worker.copy_to(buf, host)

        args = TaskArgs()
        args.add_tensor(buf.tensor(shapes=(2 * chain_len + 1, _TILE), dtype=DataType.FLOAT32), TensorArgType.INOUT)
        args.add_scalar(chain_len)
        args.add_scalar(cross_stride)
        worker.run(handle, args, CallConfig())  # policy ALL: original free-for-all schedule
        assert worker.scheduler_runtime_mode == 5

        out = torch.empty_like(host)
        worker.copy_from(out, buf)
        golden = _chain_golden(chain_len, cross_stride)
        for row in range(2 * chain_len):
            base = row * _TILE
            assert torch.all(out[base : base + _TILE] == golden[row]), f"task {row} != {golden[row]}"
    finally:
        if buf is not None:
            worker.free(buf)
        worker.close()
