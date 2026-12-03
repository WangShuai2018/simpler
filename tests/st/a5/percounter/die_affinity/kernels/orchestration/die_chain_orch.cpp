/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
/**
 * Two serial chains with a few sparse cross-chain edges, for the die-affinity
 * comparison. Chain 0 is tasks 0..L-1, chain 1 is tasks L..2L-1.
 *
 * Dependencies (all expressed as read/write overlap on one INOUT buffer):
 *   - within a chain: task (k) reads the tile task (k-1) wrote, so each chain is
 *     a serial pipeline; the two chains are not joined head to tail.
 *   - across chains: for local index j in chain 0 that is a multiple of G, an
 *     edge j -> L+j. With L=20, G=5 those are 0->20, 5->25, 10->30, 15->35.
 *
 * Buffer layout: 2*L+1 tiles of 128x128 float32, one tile per row.
 *   row 0..2L-1  = the output tile of task 0..2L-1
 *   row 2L       = task 0's input tile (seeded by the host)
 *
 * Compute per task:
 *   - add_scalar(in, out): out = in + 1.0, used by every task with one producer.
 *   - add(in0, in1, out):  out = in0 + in1, used at a cross-chain join that has
 *     both a within-chain and a cross-chain producer (chain-1 index j multiple
 *     of G and j >= 1).
 *
 * Arg layout: [buf (INOUT)], then scalars L and G.
 */

#include <cstdint>

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

namespace {

constexpr int32_t kAddScalar = 0;
constexpr int32_t kAdd = 1;

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 3};  // 1 tensor + 2 scalars
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &orch_args) {
    const auto &buf = orch_args.tensor(0).ref();
    const uint32_t chain_len = static_cast<uint32_t>(orch_args.scalar<int64_t>(0));
    const uint32_t cross_stride = static_cast<uint32_t>(orch_args.scalar<int64_t>(1));
    const uint32_t init_row = 2 * chain_len;

    union {
        float f32;
        uint64_t u64;
    } one;
    one.f32 = 1.0f;

    // Chain 0: tasks 0..L-1, each a single-input add_scalar.
    for (uint32_t j = 0; j < chain_len; ++j) {
        const uint32_t out_row = j;
        const uint32_t in_row = (j == 0) ? init_row : (j - 1);
        const auto in_tile = buf.slice(0, in_row, in_row + 1);
        const auto out_tile = buf.slice(0, out_row, out_row + 1);
        CoreTaskArgs task;
        task.add_input(in_tile);
        task.add_output(out_tile);
        task.add_scalar(one.u64);
        rt_submit_aiv_task(kAddScalar, task);
    }

    // Chain 1: tasks L..2L-1. A join with both producers uses the two-input add.
    for (uint32_t j = 0; j < chain_len; ++j) {
        const uint32_t out_row = chain_len + j;
        const bool has_cross = (j % cross_stride == 0);
        const bool has_local = (j >= 1);
        const auto out_tile = buf.slice(0, out_row, out_row + 1);
        if (has_local && has_cross) {
            const auto local_tile = buf.slice(0, chain_len + j - 1, chain_len + j);  // within-chain producer
            const auto cross_tile = buf.slice(0, j, j + 1);                         // cross-chain producer (chain 0)
            CoreTaskArgs task;
            task.add_input(local_tile);
            task.add_input(cross_tile);
            task.add_output(out_tile);
            rt_submit_aiv_task(kAdd, task);
        } else {
            const uint32_t in_row = has_cross ? j : (chain_len + j - 1);
            const auto in_tile = buf.slice(0, in_row, in_row + 1);
            CoreTaskArgs task;
            task.add_input(in_tile);
            task.add_output(out_tile);
            task.add_scalar(one.u64);
            rt_submit_aiv_task(kAddScalar, task);
        }
    }
}

}  // extern "C"
