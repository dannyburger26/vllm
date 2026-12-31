# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python tests for the per-group KV cache pool planner.

No torch, vLLM runtime, or GPU is needed.  When the vLLM package is not
importable (e.g. a bare Python 3.9 environment), the planner module is loaded
directly from its source file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_planner():
    try:
        from vllm.v1.core import kv_cache_pool_planner

        return kv_cache_pool_planner
    except Exception:  # pragma: no cover - depends on environment
        path = (
            Path(__file__).resolve().parents[3]
            / "vllm"
            / "v1"
            / "core"
            / "kv_cache_pool_planner.py"
        )
        spec = importlib.util.spec_from_file_location(
            "kv_cache_pool_planner_standalone", path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        # Python 3.9 dataclasses look up the defining module in sys.modules.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


planner = _load_planner()
GroupProfile = planner.GroupProfile
PoolPlanPolicy = planner.PoolPlanPolicy


def _profiles(
    demands,
    pages,
    *,
    prefix_cacheable=None,
    max_demands=None,
    host_resident=None,
):
    n = len(demands)
    prefix_cacheable = prefix_cacheable or [False] * n
    max_demands = max_demands if max_demands is not None else list(demands)
    host_resident = host_resident or [False] * n
    return [
        GroupProfile(
            group_index=i,
            blocks_per_request=demands[i],
            page_bytes=pages[i],
            blocks_per_request_max_model_len=max_demands[i],
            prefix_cacheable=prefix_cacheable[i],
            host_resident=host_resident[i],
        )
        for i in range(n)
    ]


def _policy(**overrides):
    values = {
        "target_active_concurrency": 3,
        "fill_remainder": "cacheable",
    }
    values.update(overrides)
    return PoolPlanPolicy(**values)


def test_golden_two_groups_weights_and_headroom():
    profiles = _profiles(
        [2, 4],
        [100, 10],
        prefix_cacheable=[True, False],
        max_demands=[3, 5],
    )
    plan = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_weights=(1.0, 0.0)),
        max_model_len=1000,
        memory_budget_bytes=2000,
        max_num_seqs=32,
    )
    assert plan is not None
    # null blocks: (1, 1); active: 3*d = (6, 12); headroom: (11, 0).
    assert plan.pool_num_blocks == (18, 13)
    assert plan.usable_blocks == (17, 12)
    assert plan.blocks_per_request == (2, 4)
    assert plan.cache_headroom_blocks == (11, 0)
    assert plan.cache_headroom_requests[0] == pytest.approx(5.5)
    assert plan.cache_headroom_requests[1] == 0.0
    assert plan.memory_used_bytes == 18 * 100 + 13 * 10
    assert plan.memory_used_bytes + plan.memory_reserved_bytes <= 2000
    assert plan.supported_concurrency_at_working_set == pytest.approx(3.0)
    assert plan.supported_concurrency_at_max_model_len == pytest.approx(2.4)
    assert plan.working_set_len == 1000
    assert plan.target_active_concurrency == 3
    assert plan.active_concurrency == 3
    assert plan.warnings == ()


def test_request_equivalents_headroom_fills_remaining_cache():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_requests=(2.0, 0.0)),
        max_model_len=1000,
        memory_budget_bytes=1500,
    )
    assert plan is not None
    # mandatory 720 -> extra 670; requested 2 req-eq = 4 blocks (400 bytes);
    # the remaining 270 bytes fill the cacheable main pool with 2 more blocks.
    assert plan.cache_headroom_blocks == (6, 0)
    assert plan.cache_headroom_requests[0] == pytest.approx(3.0)
    assert plan.pool_num_blocks == (13, 13)
    assert plan.memory_used_bytes == 1430
    assert plan.supported_concurrency_at_working_set == pytest.approx(3.0)


def test_requested_headroom_is_scaled_down_when_over_budget():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_requests=(3.0, 0.0)),
        max_model_len=1000,
        memory_budget_bytes=1000,
    )
    assert plan is not None
    # extra 170 bytes < requested 6 blocks: scaled to 1 block (100 bytes),
    # 70 bytes left cannot fit a 100-byte main block.
    assert plan.cache_headroom_blocks == (1, 0)
    assert plan.pool_num_blocks == (8, 13)
    assert any("scaled down" in warning for warning in plan.warnings)
    assert plan.memory_used_bytes == 930


def test_insufficient_memory_error_reports_max_supported():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    policy = _policy(target_active_concurrency=3, insufficient_memory="error")
    with pytest.raises(planner.InsufficientKVMemory) as exc_info:
        planner.plan_group_pools(
            profiles, policy, max_model_len=1000, memory_budget_bytes=500
        )
    err = exc_info.value
    # usable budget = 500 - null(110) = 390; one concurrency unit = 240.
    assert err.requested_concurrency == 3
    assert err.max_supported_concurrency == 1
    assert err.required_bytes == 830
    assert err.budget_bytes == 500


def test_insufficient_memory_clamp_mode():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    policy = _policy(target_active_concurrency=3, insufficient_memory="clamp")
    plan = planner.plan_group_pools(
        profiles, policy, max_model_len=1000, memory_budget_bytes=500
    )
    assert plan is not None
    assert plan.active_concurrency == 1
    assert plan.supported_concurrency_at_working_set == pytest.approx(1.0)
    assert plan.cache_headroom_blocks == (1, 0)
    assert plan.pool_num_blocks == (4, 5)
    assert any("clamped active concurrency" in w for w in plan.warnings)


def test_budget_below_null_blocks_always_raises():
    profiles = _profiles([2, 4], [100, 10])
    with pytest.raises(planner.InsufficientKVMemory) as exc_info:
        planner.plan_group_pools(
            profiles,
            _policy(target_active_concurrency=1, insufficient_memory="clamp"),
            max_model_len=1000,
            memory_budget_bytes=100,
        )
    assert exc_info.value.max_supported_concurrency == 0
    assert exc_info.value.required_bytes == 110


def test_requested_headroom_scales_out_of_main_group_and_cacheable_fill():
    # With target C=3 and budget 2000, leftover 70 bytes cannot fit the
    # 100-byte main page; the non-cacheable draft pool gets no headroom.
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_weights=(1.0, 0.0), fill_remainder="none"),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan is not None
    assert plan.pool_num_blocks == (18, 13)
    assert plan.cache_headroom_blocks == (11, 0)


def test_smallest_page_fill_uses_draft_pool():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[False, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(
            target_active_concurrency=2,
            fill_remainder="smallest_page",
        ),
        max_model_len=1000,
        memory_budget_bytes=1000,
    )
    assert plan is not None
    # mandatory usable = 2*(2*100 + 4*10)=480; extra 410 bytes; smallest page
    # 10 gets 41 more blocks; total used == budget.
    assert plan.pool_num_blocks == (5, 50)
    assert plan.memory_used_bytes == 1000
    assert plan.cache_headroom_blocks == (0, 41)


def test_no_headroom_when_no_cacheable_and_fill_none():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[False, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(target_active_concurrency=2, fill_remainder="none"),
        max_model_len=1000,
        memory_budget_bytes=1000,
    )
    assert plan is not None
    assert plan.pool_num_blocks == (5, 9)
    assert plan.memory_used_bytes == 590
    assert plan.cache_headroom_blocks == (0, 0)


def test_default_headroom_only_prefix_cacheable():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan is not None
    assert plan.pool_num_blocks == (18, 13)
    assert plan.cache_headroom_blocks == (11, 0)


def test_dspark_default_headroom_is_byte_weighted_equal_request_equivalents():
    # Real DSpark 285B numbers (PROMPT_LEN=65536, C=32): the main group uses
    # 12.9 MB pages while the draft/SWA group uses 491 KB pages and both are
    # prefix-cacheable.  The old equal-byte 1.0 default handed the draft pool
    # 21843 headroom blocks (436.86 request-equivalents) against main's 830
    # (25.94); byte-weighted defaults give both ~equal request-equivalents.
    profiles = _profiles(
        [32, 50], [12926976, 491520], prefix_cacheable=[True, True]
    )
    plan = planner.plan_group_pools(
        profiles,
        _policy(target_active_concurrency=32),
        max_model_len=65536,
        memory_budget_bytes=35_502_735_360,
        max_num_seqs=32,
    )
    assert plan is not None
    assert (
        sum(b * p for b, p in zip(plan.pool_num_blocks, plan.page_bytes))
        + plan.memory_reserved_bytes
        <= 35_502_735_360
    )
    # Both cacheable groups land near the old ~2590 / ~4050 block sizes rather
    # than main=1855 / draft=23444.
    assert plan.pool_num_blocks == (2592, 4050)
    assert plan.cache_headroom_requests[0] == pytest.approx(48.97, abs=0.01)
    assert plan.cache_headroom_requests[1] == pytest.approx(48.98, abs=0.01)
    assert plan.cache_headroom_requests[0] == pytest.approx(
        plan.cache_headroom_requests[1], abs=1.0
    )
    assert plan.cache_headroom_requests[0] < 100.0
    assert plan.cache_headroom_requests[1] < 100.0
    # Both pools support ~81 concurrent requests; draft is no longer 468 vs
    # main 58.
    assert plan.supported_concurrency_at_working_set == pytest.approx(
        80.97, abs=1.5
    )


def test_dflash_steady_pool_demand_excludes_inflight_multiplier():
    params = type(
        "Params",
        (),
        {
            "tail_tokens": 4096 + 7 * 2,
            "extra_retained_tokens": 0,
            "num_lookahead_tokens": 8,
        },
    )()
    # Steady tail blocks: cdiv(4110 + 8, 128) + 1 == 34, not the 102-block
    # runtime admission cap (3 in-flight tails).
    assert planner.dflash_pool_demand_blocks(65536, 128, params) == 34
    assert planner.dflash_pool_demand_blocks(1024, 128, params) == 10


def test_dspark_pool_plan_clamps_without_changing_max_num_seqs():
    # 5-layer BF16 GQA draft next to FP8 MLA target: block pages after the
    # window fit (target block 2816, draft 128 padded to the target page).
    profiles = _profiles(
        [24, 34],
        [88_166_144, 8_110_080],
        prefix_cacheable=[True, True],
    )
    plan = planner.plan_group_pools(
        profiles,
        _policy(target_active_concurrency=64, insufficient_memory="clamp"),
        max_model_len=262_144,
        memory_budget_bytes=int(30.23 * 2**30),
        max_num_seqs=64,
    )
    assert plan is not None
    assert plan.active_concurrency == 13
    assert plan.pool_num_blocks == (325, 461)
    assert any("clamped active concurrency from 64 to 13" in w for w in plan.warnings)


def test_explicit_weights_override_default_byte_weighting():
    profiles = _profiles(
        [32, 50], [12926976, 491520], prefix_cacheable=[True, True]
    )
    plan = planner.plan_group_pools(
        profiles,
        _policy(
            target_active_concurrency=32,
            cache_headroom_weights=(1.0, 1.0),
        ),
        max_model_len=65536,
        memory_budget_bytes=35_502_735_360,
        max_num_seqs=32,
    )
    assert plan is not None
    # Explicit weights bypass byte weighting: equal 1.0 weights reproduce the
    # old equal-bytes split (main ~26 vs draft ~437 request-equivalents).
    assert plan.cache_headroom_requests[0] == pytest.approx(25.94, abs=0.01)
    assert plan.cache_headroom_requests[1] == pytest.approx(436.86, abs=0.01)


def test_prompt_length_validation_and_guarantee_flags():
    profiles = _profiles(
        [2, 4], [100, 10], max_demands=[5, 8], prefix_cacheable=[True, False]
    )
    with pytest.raises(planner.KVPlannerError):
        planner.plan_group_pools(
            profiles,
            _policy(working_set_len=500),
            max_model_len=1000,
            memory_budget_bytes=2000,
        )
    plan = planner.plan_group_pools(
        profiles,
        _policy(working_set_len=500, allow_below_max_model_len=True),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan is not None
    assert plan.working_set_len == 500
    assert plan.blocks_per_request == (2, 4)
    assert plan.blocks_per_request_max_model_len == (5, 8)
    assert plan.supported_concurrency_at_max_model_len < (
        plan.supported_concurrency_at_working_set
    )
    for bad_len in (0, -1, 1001):
        with pytest.raises(planner.KVPlannerError):
            planner.plan_group_pools(
                profiles,
                _policy(working_set_len=bad_len, allow_below_max_model_len=True),
                max_model_len=1000,
                memory_budget_bytes=2000,
            )


def test_default_working_set_len_is_max_model_len():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles, _policy(), max_model_len=1000, memory_budget_bytes=2000
    )
    assert plan is not None
    assert plan.working_set_len == 1000


def test_zero_demand_group_gets_only_null_block_and_no_division_error():
    profiles = _profiles([2, 0, 4], [100, 10, 50], prefix_cacheable=[True, False, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(target_active_concurrency=2),
        max_model_len=1000,
        memory_budget_bytes=3000,
    )
    assert plan is not None
    assert plan.pool_num_blocks[1] == 1
    assert plan.pool_num_blocks == (25, 1, 9)
    assert plan.supported_concurrency_at_working_set == pytest.approx(2.0)
    text = planner.format_pool_plan(plan)
    assert "d(ws)=0" in text
    assert "supported@ws=n/a" in text


def test_group_order_symmetry():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    swapped = _profiles([4, 2], [10, 100], prefix_cacheable=[False, True])
    plan_a = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_weights=(1.0, 0.0)),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    plan_b = planner.plan_group_pools(
        swapped,
        _policy(cache_headroom_weights=(0.0, 1.0)),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan_a is not None and plan_b is not None
    assert plan_a.pool_num_blocks == (18, 13)
    assert plan_b.pool_num_blocks == (13, 18)
    assert plan_a.memory_used_bytes == plan_b.memory_used_bytes
    assert plan_a.supported_concurrency_at_working_set == pytest.approx(
        plan_b.supported_concurrency_at_working_set
    )


def test_host_resident_profiles_are_ignored_and_single_device_returns_none():
    host_only = [
        _profiles([2], [100], host_resident=[False])[0],
        _profiles([4], [10], host_resident=[True])[0],
    ]
    assert (
        planner.plan_group_pools(
            host_only, _policy(), max_model_len=1000, memory_budget_bytes=2000
        )
        is None
    )
    mixed = _profiles([2, 4, 1], [100, 10, 20], host_resident=[False, False, True])
    plan = planner.plan_group_pools(
        mixed, _policy(), max_model_len=1000, memory_budget_bytes=2000
    )
    assert plan is not None
    assert plan.group_indices == (0, 1)
    assert len(plan.pool_num_blocks) == 2


def test_monotonicity_and_invariants_over_budgets():
    profiles = _profiles(
        [2, 4, 1],
        [100, 10, 50],
        prefix_cacheable=[True, False, True],
        max_demands=[3, 6, 2],
    )
    previous_blocks = None
    previous_supported = -1.0
    for budget in range(1000, 6001, 137):
        plan = planner.plan_group_pools(
            profiles,
            _policy(target_active_concurrency=2),
            max_model_len=1000,
            memory_budget_bytes=budget,
        )
        assert plan is not None
        assert sum(
            b * p for b, p in zip(plan.pool_num_blocks, plan.page_bytes)
        ) + plan.memory_reserved_bytes <= budget
        assert all(blocks >= 2 for blocks in plan.pool_num_blocks)
        assert plan.supported_concurrency_at_working_set >= 2.0
        assert plan.supported_concurrency_at_max_model_len is not None
        assert plan.supported_concurrency_at_max_model_len <= (
            plan.supported_concurrency_at_working_set
        )
        if previous_blocks is not None:
            assert all(
                new >= old
                for new, old in zip(plan.pool_num_blocks, previous_blocks)
            )
            assert plan.supported_concurrency_at_working_set >= previous_supported
        previous_blocks = plan.pool_num_blocks
        previous_supported = plan.supported_concurrency_at_working_set


def test_target_above_max_num_seqs_warns():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(target_active_concurrency=40),
        max_model_len=1000,
        memory_budget_bytes=20000,
        max_num_seqs=32,
    )
    assert plan is not None
    assert plan.target_active_concurrency == 40
    assert any("exceeds max_num_seqs=32" in w for w in plan.warnings)


def test_policy_validation_errors():
    profiles = _profiles([2, 4], [100, 10])
    bad_policies = [
        _policy(target_active_concurrency=0),
        _policy(insufficient_memory="shared"),  # type: ignore[arg-type]
        _policy(fill_remainder="all"),  # type: ignore[arg-type]
        _policy(reserved_bytes=-1),
        _policy(cache_headroom_weights=(1.0,)),
        _policy(cache_headroom_weights=(-1.0, 0.0)),
        _policy(cache_headroom_weights=(1.0, float("nan"))),
        _policy(cache_headroom_requests=(1.0, 0.0), cache_headroom_weights=(1.0, 0.0)),
    ]
    for policy in bad_policies:
        with pytest.raises(planner.KVPlannerError):
            planner.plan_group_pools(
                profiles, policy, max_model_len=1000, memory_budget_bytes=2000
            )


def test_non_positive_page_rejected():
    profiles = _profiles([2, 4], [0, 10])
    with pytest.raises(planner.KVPlannerError):
        planner.plan_group_pools(
            profiles, _policy(), max_model_len=1000, memory_budget_bytes=2000
        )


def test_reserved_bytes_are_accounted_for():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    plan = planner.plan_group_pools(
        profiles,
        _policy(reserved_bytes=200),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan is not None
    # Same as the golden plan minus 200 reserved bytes: extra 970 -> 9 blocks.
    assert plan.cache_headroom_blocks == (9, 0)
    assert plan.pool_num_blocks == (16, 13)
    assert plan.memory_reserved_bytes == 200
    assert plan.memory_used_bytes + 200 <= 2000


def test_unsupported_reason_is_explicit():
    assert (
        planner.unsupported_reason(
            num_pipeline_stages=1,
            has_hisparse=False,
            has_host_resident_group=False,
        )
        is None
    )
    assert "pipeline stages = 2" in planner.unsupported_reason(
        num_pipeline_stages=2,
        has_hisparse=False,
        has_host_resident_group=False,
    )
    assert "HiSparse" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=True,
        has_host_resident_group=False,
    )
    assert "host-resident" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=False,
        has_host_resident_group=True,
    )
    assert "extensible" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=False,
        has_host_resident_group=False,
        extensible_kv_cache=True,
    )
    assert "num_gpu_blocks_override" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=False,
        has_host_resident_group=False,
        num_gpu_blocks_override=0,
    )
    assert "zeroing" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=False,
        has_host_resident_group=False,
        needs_kv_cache_zeroing=True,
    )


def test_unsupported_reason_zeroing_gated_by_device_group_count():
    """Zeroing blocks private pools only when groups would actually split.

    The caller passes `needs_kv_cache_zeroing=False` for a single device group
    (a Mamba/mixed-precision model there keeps the shared pool anyway), and the
    real flag only when several device groups would be split.
    """
    # Single device group -> caller passes False -> no rejection.
    assert (
        planner.unsupported_reason(
            num_pipeline_stages=1,
            has_hisparse=False,
            has_host_resident_group=False,
            needs_kv_cache_zeroing=False,
        )
        is None
    )
    # Several device groups -> caller passes True -> explicit rejection.
    assert "zeroing" in planner.unsupported_reason(
        num_pipeline_stages=1,
        has_hisparse=False,
        has_host_resident_group=False,
        needs_kv_cache_zeroing=True,
    )


def test_format_pool_plan_reports_both_lengths_and_headroom():
    profiles = _profiles(
        [2, 4],
        [100, 10],
        prefix_cacheable=[True, False],
        max_demands=[3, 5],
    )
    plan = planner.plan_group_pools(
        profiles,
        _policy(cache_headroom_weights=(1.0, 0.0)),
        max_model_len=1000,
        memory_budget_bytes=2000,
    )
    assert plan is not None
    text = planner.format_pool_plan(plan)
    for expected in (
        "working_set_len=1000",
        "max_model_len=1000",
        "target_active_concurrency=3",
        "pool[0]",
        "pool[1]",
        "d(ws)=2",
        "d(max)=3",
        "cache_headroom_blocks=11",
        "cache_headroom_req_eq=5.50",
        "guaranteed_concurrency_at_working_set=3.00",
        "guaranteed_concurrency_at_max_model_len=2.40",
    ):
        assert expected in text


def test_format_pool_plan_handles_unknown_max_demand():
    profiles = _profiles([2, 4], [100, 10], max_demands=[None, None])
    plan = planner.plan_group_pools(
        profiles, _policy(), max_model_len=1000, memory_budget_bytes=2000
    )
    assert plan is not None
    assert plan.supported_concurrency_at_max_model_len is None
    text = planner.format_pool_plan(plan)
    assert "guaranteed_concurrency_at_max_model_len=n/a" in text


def test_single_device_group_still_validates_policy_before_returning_none():
    single = _profiles([2], [100], prefix_cacheable=[True])
    assert (
        planner.plan_group_pools(
            single,
            _policy(target_active_concurrency=2),
            max_model_len=1000,
            memory_budget_bytes=10000,
        )
        is None
    )
    for bad_policy in (
        _policy(target_active_concurrency=0),
        _policy(working_set_len=500),
        _policy(cache_headroom_weights=(1.0, 2.0)),
        _policy(cache_headroom_requests=(1.0, 0.0)),
        _policy(reserved_bytes=-1),
    ):
        with pytest.raises(planner.KVPlannerError):
            planner.plan_group_pools(
                single,
                bad_policy,
                max_model_len=1000,
                memory_budget_bytes=10000,
            )


def test_single_device_group_rejects_invalid_env_like_settings():
    # New working-set env below max_model_len without opt-in is invalid even
    # when there is only one device group (must not early-return as shared).
    with pytest.raises(planner.KVPlannerError):
        planner.resolve_pool_policy(
            planner.PoolEnvSettings(working_set_len=500),
            max_model_len=1000,
            max_num_seqs=32,
        )
    with pytest.raises(planner.KVPlannerError):
        planner.resolve_pool_policy(
            planner.PoolEnvSettings(cache_headroom_weights="1e308,0"),
            max_model_len=1000,
            max_num_seqs=32,
        )


def test_resolve_pool_policy_legacy_deprecated_and_new_settings():
    policy, notes = planner.resolve_pool_policy(
        planner.PoolEnvSettings(), max_model_len=1000, max_num_seqs=32
    )
    assert policy.target_active_concurrency == 32
    assert policy.insufficient_memory == "clamp"
    assert policy.working_set_len is None
    assert policy.allow_below_max_model_len is False
    assert notes == []

    # Deprecated PROMPT_LEN keeps sizing at that length with warning notes;
    # DEMAND_SCALE only warns and never touches the demand policy.
    policy, notes = planner.resolve_pool_policy(
        planner.PoolEnvSettings(prompt_len=500, demand_scale=0.5),
        max_model_len=1000,
        max_num_seqs=32,
    )
    assert policy.working_set_len == 500
    assert policy.allow_below_max_model_len is True
    assert any("PROMPT_LEN" in n and "deprecated" in n for n in notes)
    assert any("DEMAND_SCALE" in n and "ignored" in n for n in notes)

    policy, notes = planner.resolve_pool_policy(
        planner.PoolEnvSettings(
            working_set_len=500,
            allow_below_max_model_len=True,
        ),
        max_model_len=1000,
        max_num_seqs=32,
    )
    assert policy.working_set_len == 500
    assert policy.allow_below_max_model_len is True
    assert any("only guaranteed up to 500" in n for n in notes)

    policy, _ = planner.resolve_pool_policy(
        planner.PoolEnvSettings(
            active_headroom=2,
            cache_headroom_weights="1, 0",
        ),
        max_model_len=1000,
        max_num_seqs=32,
    )
    assert policy.target_active_concurrency == 34
    assert policy.cache_headroom_weights == (1.0, 0.0)
    assert policy.cache_headroom_requests is None

    policy, _ = planner.resolve_pool_policy(
        planner.PoolEnvSettings(cache_headroom_requests="2,0"),
        max_model_len=1000,
        max_num_seqs=32,
    )
    assert policy.cache_headroom_requests == (2.0, 0.0)
    assert policy.cache_headroom_weights is None


def test_resolve_pool_policy_invalid_settings_raise_kv_planner_error():
    bad_settings = [
        planner.PoolEnvSettings(working_set_len=0),
        planner.PoolEnvSettings(working_set_len=-1),
        planner.PoolEnvSettings(working_set_len=1001),
        planner.PoolEnvSettings(prompt_len=0),
        planner.PoolEnvSettings(active_headroom=-1),
        planner.PoolEnvSettings(demand_scale=float("nan")),
        planner.PoolEnvSettings(demand_scale=0.0),
        planner.PoolEnvSettings(demand_scale=-1.0),
        planner.PoolEnvSettings(cache_headroom_weights="1,abc"),
        planner.PoolEnvSettings(cache_headroom_weights="1,-2"),
        planner.PoolEnvSettings(cache_headroom_weights="nan,0"),
        planner.PoolEnvSettings(cache_headroom_weights="1e13,0"),
        planner.PoolEnvSettings(cache_headroom_requests="1e10,0"),
        planner.PoolEnvSettings(
            cache_headroom_weights="1,0", cache_headroom_requests="1,0"
        ),
    ]
    for settings in bad_settings:
        with pytest.raises(planner.KVPlannerError):
            planner.resolve_pool_policy(
                settings, max_model_len=1000, max_num_seqs=32
            )


def test_validate_pool_plan_policy_before_single_group_return():
    ws = planner.validate_pool_plan_policy(
        _policy(target_active_concurrency=2),
        max_model_len=1000,
        memory_budget_bytes=100,
        num_device_groups=1,
    )
    assert ws == 1000
    with pytest.raises(planner.KVPlannerError):
        planner.validate_pool_plan_policy(
            _policy(working_set_len=500),
            max_model_len=1000,
            memory_budget_bytes=100,
            num_device_groups=1,
        )


def test_huge_headroom_values_raise_kv_planner_error_not_overflow():
    profiles = _profiles([2, 4], [100, 10], prefix_cacheable=[True, False])
    bad_weights = [
        1e308,
        float("inf"),
        float("nan"),
        10**400,
        planner.MAX_CACHE_HEADROOM_WEIGHT * 10,
    ]
    for bad in bad_weights:
        with pytest.raises(planner.KVPlannerError):
            planner.plan_group_pools(
                profiles,
                _policy(cache_headroom_weights=(bad, 0.0)),
                max_model_len=1000,
                memory_budget_bytes=1_000_000,
            )
    bad_requests = [
        1e308,
        float("inf"),
        float("nan"),
        10**400,
        planner.MAX_CACHE_HEADROOM_REQUESTS * 10,
    ]
    for bad in bad_requests:
        with pytest.raises(planner.KVPlannerError):
            planner.plan_group_pools(
                profiles,
                _policy(cache_headroom_requests=(bad, 0.0)),
                max_model_len=1000,
                memory_budget_bytes=1_000_000,
            )
    # Finite per-entry bound, but demand * requests overflows float -> must be
    # KVPlannerError (not OverflowError from math.floor).
    huge_demand = _profiles([10**300, 4], [100, 10], prefix_cacheable=[True, False])
    with pytest.raises(planner.KVPlannerError):
        planner.plan_group_pools(
            huge_demand,
            _policy(
                cache_headroom_requests=(planner.MAX_CACHE_HEADROOM_REQUESTS, 0.0)
            ),
            max_model_len=1000,
            memory_budget_bytes=10**400,
        )
    # Huge budget * weight share also overflows -> KVPlannerError.
    with pytest.raises(planner.KVPlannerError):
        planner.plan_group_pools(
            profiles,
            _policy(cache_headroom_weights=(1.0, 0.0)),
            max_model_len=1000,
            memory_budget_bytes=10**400,
        )


def test_resolve_shared_fallback_fail_fast_by_default():
    error = planner.KVPlannerError("pool plan failed")
    with pytest.raises(planner.KVPlannerError) as exc_info:
        planner.resolve_shared_fallback(error, allow_shared_fallback=False)
    assert exc_info.value is error
    assert (
        planner.resolve_shared_fallback(error, allow_shared_fallback=True)
        == "pool plan failed"
    )
    memory_error = planner.InsufficientKVMemory(
        "memory short",
        requested_concurrency=3,
        max_supported_concurrency=1,
        required_bytes=10,
        budget_bytes=5,
    )
    with pytest.raises(planner.InsufficientKVMemory):
        planner.resolve_shared_fallback(
            memory_error, allow_shared_fallback=False
        )
    assert (
        planner.resolve_shared_fallback(
            memory_error, allow_shared_fallback=True
        )
        == "memory short"
    )
