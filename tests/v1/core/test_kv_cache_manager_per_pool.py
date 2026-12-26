# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for private per-group KV cache pools.

Covers the pool-aware accounting added on top of `KVCacheConfig.pool_num_blocks_list`:
config validation helpers, per-pool admission (including the full-sequence
gate and watermark), usage = max over pools, events drained from every pool,
pool-scoped eviction, prefix-cache hits across pools, and the split of prefix
lookup groups by owning pool.
"""

import pytest
import torch

from tests.v1.core.utils import (
    full_layer,
    new_kv_cache_group,
    new_kv_cache_spec,
)
from vllm.distributed.kv_events import AllBlocksCleared, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 8


def _spec():
    return new_kv_cache_spec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )


def _groups():
    # Same manager policy and block size, but private pools put them in
    # different pools. Without the pool split this would be ONE lookup group.
    spec = _spec()
    return [
        new_kv_cache_group(["layer_a"], full_layer(spec)),
        new_kv_cache_group(["layer_b"], full_layer(spec)),
    ]


def _config(
    pool_num_blocks_list: list[int] | None,
    *,
    num_blocks: int | None = None,
    tensors: list[KVCacheTensor] | None = None,
) -> KVCacheConfig:
    groups = _groups()
    if pool_num_blocks_list is not None and num_blocks is None:
        num_blocks = min(pool_num_blocks_list)
    return KVCacheConfig(
        num_blocks=num_blocks if num_blocks is not None else 8,
        pool_num_blocks_list=pool_num_blocks_list,
        kv_cache_tensors=tensors or [],
        kv_cache_groups=groups,
    )


def _make_manager(
    pool_num_blocks_list: list[int] | None,
    *,
    max_model_len: int = 64,
    max_in_flight_tokens: int | None = None,
    enable_caching: bool = False,
    enable_kv_cache_events: bool = False,
    watermark: float = 0.0,
) -> KVCacheManager:
    init_none_hash(sha256)
    return KVCacheManager(
        _config(pool_num_blocks_list),
        max_model_len=max_model_len,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        max_in_flight_tokens=max_in_flight_tokens,
        enable_caching=enable_caching,
        enable_kv_cache_events=enable_kv_cache_events,
        watermark=watermark,
    )


def _make_request(request_id: str, num_tokens: int, prefix: list[int] | None = None):
    prompt = list(prefix or []) + list(range(num_tokens - len(prefix or [])))
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


class TestKVCacheConfigPoolHelpers:
    def test_pool_ids_and_sizes(self):
        tensors = [
            KVCacheTensor(
                size=1,
                layers=["layer_a"],
                layer_stride=1,
                block_stride=1,
                offset=0,
                pool_id=0,
            ),
            KVCacheTensor(
                size=1,
                layers=["layer_b"],
                layer_stride=1,
                block_stride=1,
                offset=0,
                pool_id=1,
            ),
        ]
        config = _config([10, 20], tensors=tensors)
        assert config.block_pool_ids == (0, 1)
        assert config.pool_ids == (0, 1)
        assert config.num_blocks_by_pool() == {0: 10, 1: 20}
        assert config.num_blocks_of(tensors[0]) == 10
        assert config.num_blocks_of(tensors[1]) == 20
        assert config.num_blocks_by_layer() == {"layer_a": 10, "layer_b": 20}
        assert config.pool_id_by_layer() == {"layer_a": 0, "layer_b": 1}

    def test_tensor_without_pool_id_resolves_through_its_group(self):
        # A tensor built without pool_id must not silently fall back to pool 0
        # when private pools are active; its layer identifies the pool.
        tensor = KVCacheTensor(
            size=1,
            layers=["layer_b"],
            layer_stride=1,
            block_stride=1,
            offset=0,
        )
        config = _config([10, 20], tensors=[tensor])
        assert config.pool_id_for_tensor(tensor) == 1
        assert config.num_blocks_of(tensor) == 20
        assert config.num_blocks_by_layer() == {"layer_b": 20}

    def test_legacy_helpers_return_none(self):
        config = _config(None, num_blocks=7, tensors=[])
        assert config.block_pool_ids == (0, 0)
        assert config.num_blocks_by_layer() is None
        assert config.pool_id_by_layer() is None
        # Legacy pool0 cap still applies to shared-pool groups.
        assert config.num_blocks_per_group(5) == (5, 5)
        assert config.pool_num_blocks(0) == 7

    def test_pool_list_must_match_device_groups(self):
        with pytest.raises(ValueError, match="one pool per device KV cache group"):
            _config([10])

    def test_pool_sizes_must_be_positive(self):
        with pytest.raises(ValueError, match="positive block counts"):
            _config([0, 10])


class TestPerPoolAdmission:
    def test_each_pool_must_fit_instead_of_sum_against_pool0(self):
        # pool 1 has 4 blocks = 3 usable (one is the null block); a 32-token
        # request needs 4 blocks per group. The old sum-vs-pool0 check would
        # have passed (4 + 4 <= 19 usable in pool 0); the per-pool check must
        # reject it because pool 1 is short.
        short = _make_manager([20, 4])
        request = _make_request("req", 32)
        assert short.allocate_slots(request, 32) is None

        # Enlarging pool 1 to 5 blocks (4 usable) admits the request.
        fit = _make_manager([20, 5])
        blocks = fit.allocate_slots(request, 32)
        assert blocks is not None
        group0_ids, group1_ids = fit.get_block_ids(request.request_id)
        assert len(group0_ids) == 4
        assert len(group1_ids) == 4
        # Same block ids exist in both pools; only the pool scopes them.
        assert group0_ids[0] == group1_ids[0]

    def test_full_sequence_gate_is_per_pool(self):
        # Per-step demand for an 8-token chunk is 1 block per group and fits
        # pool 1 (3 usable); the full 32-token sequence needs 4 per group and
        # must fail the full-sequence gate against pool 1, not pool 0.
        manager = _make_manager([20, 4])
        request = _make_request("req", 32)
        assert manager.allocate_slots(request, 8) is not None

        manager2 = _make_manager([20, 4])
        request2 = _make_request("req2", 32)
        assert (
            manager2.allocate_slots(request2, 8, full_sequence_must_fit=True) is None
        )

    def test_watermark_is_per_pool(self):
        # watermark 0.5 on pool 1 (6 blocks, 5 usable) reserves 3 blocks; the
        # 32-token request needs 4, so 4 + 3 > 5 rejects. Pool 0 has room.
        manager = _make_manager([20, 6], watermark=0.5)
        assert manager.watermark_blocks_by_pool == {0: 10, 1: 3}
        request = _make_request("req", 32)
        assert manager.allocate_slots(request, 32) is None

        no_watermark = _make_manager([20, 6], watermark=0.0)
        assert no_watermark.allocate_slots(_make_request("req", 32), 32) is not None

    def test_reserved_blocks_mapping_is_per_pool(self):
        manager = _make_manager([20, 6])
        request = _make_request("req", 32)
        # pool 1 has 5 usable; reserve 2 leaves 3 < 4 required -> reject.
        assert manager.allocate_slots(request, 32, reserved_blocks={1: 2}) is None
        # pool 0 only reservation leaves pool 1 with 5 >= 4 -> accept.
        assert manager.allocate_slots(request, 32, reserved_blocks={0: 2}) is not None

    def test_coordinator_by_pool_matches_legacy_sum(self):
        manager = _make_manager([20, 20])
        request = _make_request("req", 32)
        empty = ((), ())
        by_pool = manager.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=request.request_id,
            num_tokens=32,
            new_computed_blocks=empty,
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
        )
        assert by_pool == {0: 4, 1: 4}
        assert manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=32,
            new_computed_blocks=empty,
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
        ) == sum(by_pool.values())

    def test_legacy_single_pool_admission_unchanged(self):
        manager = _make_manager(None)
        request = _make_request("req", 32)
        # Legacy single pool has num_blocks=8 (usable 7); 4 per group * 2 = 8
        # does not fit -> reject. With 10 blocks it fits.
        assert manager.allocate_slots(request, 32) is None
        manager2 = KVCacheManager(
            KVCacheConfig(
                num_blocks=10,
                kv_cache_tensors=[],
                kv_cache_groups=_groups(),
            ),
            max_model_len=64,
            scheduler_block_size=BLOCK_SIZE,
            hash_block_size=BLOCK_SIZE,
            enable_caching=False,
        )
        assert manager2.allocate_slots(_make_request("req", 32), 32) is not None


class TestPerPoolUsageEventsAndEviction:
    def _cached_manager(self) -> tuple[KVCacheManager, Request]:
        manager = _make_manager(
            [5, 6], enable_caching=True, enable_kv_cache_events=True
        )
        request = _make_request("req", 32)
        blocks = manager.allocate_slots(request, 32)
        assert blocks is not None
        return manager, request

    def test_usage_is_max_over_pools_and_per_pool_exposed(self):
        manager, _ = self._cached_manager()
        # pool0: 4 usable, 4 used -> 1.0; pool1: 5 usable, 4 used -> 0.8.
        usage = manager.usage_by_pool()
        assert usage[0] == pytest.approx(1.0)
        assert usage[1] == pytest.approx(0.8)
        assert manager.usage == pytest.approx(1.0)
        assert manager.get_num_free_blocks(0) == 0
        assert manager.get_num_free_blocks(1) == 1
        assert manager.get_num_free_blocks_by_pool() == {0: 0, 1: 1}

    def test_take_events_drains_every_pool(self):
        manager, _ = self._cached_manager()
        events = manager.take_events()
        stored = [event for event in events if isinstance(event, BlockStored)]
        assert {event.group_idx for event in stored} == {0, 1}
        assert all(event.group_idx in (0, 1) for event in stored)
        # Both queues are empty afterwards.
        assert manager.take_events() == []

    def test_reset_prefix_cache_emits_per_pool_clear_and_resets_all_pools(self):
        manager, request = self._cached_manager()
        manager.free(request)
        assert manager.reset_prefix_cache()
        events = manager.take_events()
        # Each pool keeps its own event stream; we do not drop a later pool's
        # AllBlocksCleared, which would move its earlier BlockStored past it.
        assert sum(isinstance(event, AllBlocksCleared) for event in events) == len(
            manager.block_pools
        )
        assert manager.usage == 0.0
        # Both pools empty; a fresh allocation gets fresh block ids again.
        assert manager.get_num_free_blocks(0) == 4
        assert manager.get_num_free_blocks(1) == 5

    def test_evict_blocks_by_pool_does_not_touch_other_pool(self):
        manager, request = self._cached_manager()
        group0_ids, group1_ids = manager.get_block_ids(request.request_id)
        assert group0_ids[0] == group1_ids[0]
        block_hash = request.block_hashes[0]

        pool0, pool1 = manager.block_pools[0], manager.block_pools[1]
        assert pool0.get_cached_block(block_hash, [0]) is not None
        assert pool1.get_cached_block(block_hash, [1]) is not None

        manager.evict_blocks({0: {group0_ids[0]}})
        assert pool0.get_cached_block(block_hash, [0]) is None
        assert pool1.get_cached_block(block_hash, [1]) is not None

        manager.evict_blocks({1: {group1_ids[0]}})
        assert pool1.get_cached_block(block_hash, [1]) is None

    def test_legacy_flat_evict_set_is_conservative_across_pools(self):
        manager, request = self._cached_manager()
        group0_ids, group1_ids = manager.get_block_ids(request.request_id)
        assert group0_ids[0] == group1_ids[0]
        # A flat set is ambiguous across private pools. It must not evict only
        # pool 0; every pool owning that id drops the cache entry.
        manager.evict_blocks({group0_ids[0]})
        block_hash = request.block_hashes[0]
        assert manager.block_pools[0].get_cached_block(block_hash, [0]) is None
        assert manager.block_pools[1].get_cached_block(block_hash, [1]) is None


class TestPrefixCacheAcrossPools:
    def test_lookup_groups_are_split_by_pool(self):
        manager = _make_manager([8, 8], enable_caching=True)
        lookup_groups = manager.coordinator.attention_groups
        assert len(lookup_groups) == 2
        assert all(len(group.group_ids) == 1 for group in lookup_groups)
        assert {group.group_ids[0] for group in lookup_groups} == {0, 1}

    def test_prefix_hit_and_extend_cached_prefix_use_each_pools_map(self):
        manager = _make_manager([8, 8], enable_caching=True)
        request_a = _make_request("a", 32)
        assert manager.allocate_slots(request_a, 32) is not None

        # Same first 32 tokens: every cached block is in both pools.
        request_b = _make_request("b", 40, prefix=list(range(32)))
        assert manager.extend_cached_prefix(request_b, 0) == 32
        blocks, num_hit, _ = manager.get_computed_blocks(request_b)
        assert num_hit == 32
        assert blocks.get_block_ids()[0] and blocks.get_block_ids()[1]

    def test_prefix_hit_needs_both_pools(self):
        manager = _make_manager([8, 8], enable_caching=True)
        request_a = _make_request("a", 32)
        assert manager.allocate_slots(request_a, 32) is not None
        # Drop the cached entry in pool 1 only; the hybrid hit must fall back
        # to zero instead of reading only pool 0's map.
        group0_ids, group1_ids = manager.get_block_ids(request_a.request_id)
        manager.evict_blocks({1: {group1_ids[0]}})
        request_b = _make_request("b", 32)
        assert manager.extend_cached_prefix(request_b, 0) == 0
        _, num_hit, _ = manager.get_computed_blocks(request_b)
        assert num_hit == 0


class TestLegacyHostPoolAccounting:
    """Host-resident groups in the legacy shared-pool layout.

    `block_pool_ids` reports the host sentinel as 1, but the coordinator owns
    only pool 0. Demand from every group (device and host) is charged to pool
    0, matching the historical scalar sum-vs-pool0 admission sentinel.
    """

    def _make_legacy_host_manager(self, num_blocks: int) -> KVCacheManager:
        init_none_hash(sha256)
        spec = _spec()
        config = KVCacheConfig(
            num_blocks=num_blocks,
            hisparse_host_num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["layer_h"], full_layer(spec), host_resident=True),
                new_kv_cache_group(["layer_d"], full_layer(spec)),
            ],
        )
        return KVCacheManager(
            config,
            max_model_len=64,
            scheduler_block_size=BLOCK_SIZE,
            hash_block_size=BLOCK_SIZE,
            enable_caching=False,
        )

    def test_host_demand_is_charged_to_pool0_and_sentinel_rejects(self):
        manager = self._make_legacy_host_manager(9)
        assert manager._pool_ids == (0,)
        assert set(manager.block_pools) == {0}
        # Raw group ids still expose the host sentinel, while admission
        # accounting maps every group to the only owned pool.
        assert manager.pool_id_by_group == (1, 0)
        assert manager.coordinator.pool_id_for_group(0) == 1
        assert manager.pool_id_for_group(0) == 0
        assert manager.pool_id_for_group(1) == 0
        request = _make_request("req", 32)
        by_pool = manager.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=request.request_id,
            num_tokens=32,
            new_computed_blocks=((), ()),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
        )
        assert by_pool == {0: 8}  # 4 from the host group + 4 from device group
        assert 1 not in by_pool

        # 9 blocks -> 8 usable; both groups' demands (8) fit exactly.
        assert manager.allocate_slots(_make_request("ok", 32), 32) is not None
        # 8 blocks -> 7 usable; the host group's demand is included in the
        # pool-0 sentinel, so the request must be rejected.
        short = self._make_legacy_host_manager(8)
        assert short.allocate_slots(_make_request("short", 32), 32) is None

    def test_reserved_host_key_folds_into_pool0_without_raising(self):
        # 10 blocks -> 9 usable; request needs 8. A raw host key (1) and a
        # pool-0 key are both accepted and summed against pool 0.
        fit = self._make_legacy_host_manager(10)
        assert (
            fit.allocate_slots(
                _make_request("fit", 32), 32, reserved_blocks={0: 0, 1: 1}
            )
            is not None
        )
        short = self._make_legacy_host_manager(10)
        assert (
            short.allocate_slots(
                _make_request("short", 32), 32, reserved_blocks={0: 1, 1: 1}
            )
            is None
        )


class TestBlockCopyAndZeroingMetadata:
    def test_cow_and_zeroing_fail_closed_for_private_pools(self):
        # Worker metadata is block-id only today (no pool/group tag), so a
        # layout that emits zeroing ids or CoW copies must not run with
        # private pools: the same id in another pool would be touched too.
        spec = _spec()
        groups = _groups()
        config = KVCacheConfig(
            num_blocks=8,
            pool_num_blocks_list=[8, 8],
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            needs_kv_cache_zeroing=True,
        )
        # needs_kv_cache_zeroing is resolved by planning; constructing the
        # manager with it set must fail closed rather than corrupt KV.
        init_none_hash(sha256)
        with pytest.raises(RuntimeError, match="not yet supported"):
            KVCacheManager(
                config,
                max_model_len=64,
                scheduler_block_size=BLOCK_SIZE,
                hash_block_size=BLOCK_SIZE,
                enable_caching=False,
            )
