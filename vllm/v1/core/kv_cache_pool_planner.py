# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python policy for sizing per-group private KV cache pools.

This module deliberately has no dependency on torch, vllm configs, or the
request/scheduler stack so it can be unit-tested anywhere and reused by the
KV cache planner.  The caller supplies, for every *device* KV cache group:

- ``blocks_per_request``: real per-request block demand at the chosen working
  set length (never scaled), evaluated through the group's manager;
- ``page_bytes``: real bytes one block of the group occupies in the device
  backing allocation (after layout padding/alignment);
- ``blocks_per_request_max_model_len``: the same demand at ``max_model_len``
  so the plan can report both the working-set and worst-case guarantees.

The policy is explicit: target active concurrency (``max_num_seqs`` plus a
small headroom), an optional working-set length, and an explicit per-group
prefix-cache headroom policy.  Memory is allocated in bytes:

1. one null block per pool is reserved;
2. every pool gets ``1 + active_concurrency * blocks_per_request`` blocks;
3. remaining bytes are handed to prefix-cache headroom according to the
   policy (weights or request-equivalents), optionally filled with leftover
   blocks according to ``fill_remainder``.

With no explicit headroom policy, cacheable groups are weighted by their
per-request working-set bytes so they share the headroom as roughly equal
request-equivalents rather than equal bytes (a small-page draft group must not
hoover up the budget a large-page main group needs).

Insufficient memory is reported with the maximum supported concurrency rather
than silently shrinking the target; callers choose whether to clamp or fail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

__all__ = [
    "GroupProfile",
    "InsufficientKVMemory",
    "KVPlannerError",
    "PoolPlan",
    "PoolEnvSettings",
    "PoolPlanPolicy",
    "format_pool_plan",
    "plan_group_pools",
    "resolve_pool_policy",
    "resolve_shared_fallback",
    "unsupported_reason",
    "validate_pool_plan_policy",
]

InsufficientMemoryMode = Literal["error", "clamp"]
FillRemainderMode = Literal["none", "cacheable", "smallest_page"]

MAX_CACHE_HEADROOM_WEIGHT = 1.0e12
MAX_CACHE_HEADROOM_REQUESTS = 1.0e9


class KVPlannerError(ValueError):
    """Invalid pool planning input or policy."""


class InsufficientKVMemory(KVPlannerError):
    """The budget cannot hold the requested active concurrency."""

    def __init__(
        self,
        message: str,
        *,
        requested_concurrency: int,
        max_supported_concurrency: int,
        required_bytes: int,
        budget_bytes: int,
    ) -> None:
        super().__init__(message)
        self.requested_concurrency = requested_concurrency
        self.max_supported_concurrency = max_supported_concurrency
        self.required_bytes = required_bytes
        self.budget_bytes = budget_bytes


@dataclass(frozen=True)
class GroupProfile:
    """One device KV cache group's real demand and block cost."""

    group_index: int
    blocks_per_request: int
    page_bytes: int
    blocks_per_request_max_model_len: Optional[int] = None
    prefix_cacheable: bool = False
    host_resident: bool = False


def dflash_pool_demand_blocks(prompt_len: int, block_size: int, params) -> int:
    """Steady per-request DFlash tail blocks for pool sizing.

    The runtime admission cap multiplies this tail by the in-flight step
    count; that is a reservation safety bound, not the pool working set.
    """
    tokens = (
        min(prompt_len, params.tail_tokens)
        + params.extra_retained_tokens
        + params.num_lookahead_tokens
    )
    return (tokens + block_size - 1) // block_size + 1


@dataclass(frozen=True)
class PoolPlanPolicy:
    """Explicit pool sizing policy.

    ``cache_headroom_weights`` and ``cache_headroom_requests`` are aligned
    with the device-group ``profiles`` passed to :func:`plan_group_pools` and
    are mutually exclusive.  When both are ``None``, prefix-cache headroom is
    weighted by each prefix-cacheable group's per-request working-set bytes
    (``blocks_per_request * page_bytes``) so cacheable groups receive roughly
    equal request-equivalents of headroom; non-prefix-cacheable groups get no
    headroom.
    """

    target_active_concurrency: int
    working_set_len: Optional[int] = None
    allow_below_max_model_len: bool = False
    cache_headroom_weights: Optional[tuple[float, ...]] = None
    cache_headroom_requests: Optional[tuple[float, ...]] = None
    insufficient_memory: InsufficientMemoryMode = "error"
    fill_remainder: FillRemainderMode = "cacheable"
    reserved_bytes: int = 0


@dataclass(frozen=True)
class PoolEnvSettings:
    """Environment settings captured explicitly for pure policy resolution."""

    per_group_pools: bool = False
    prompt_len: Optional[int] = None
    demand_scale: float = 1.0
    working_set_len: Optional[int] = None
    active_headroom: int = 0
    cache_headroom_weights: Optional[str] = None
    cache_headroom_requests: Optional[str] = None
    allow_below_max_model_len: bool = False
    allow_shared_fallback: bool = False


@dataclass(frozen=True)
class PoolPlan:
    """Resolved per-device-group pool sizes and transparent reporting data."""

    pool_num_blocks: tuple[int, ...]
    group_indices: tuple[int, ...]
    blocks_per_request: tuple[int, ...]
    blocks_per_request_max_model_len: tuple[Optional[int], ...]
    page_bytes: tuple[int, ...]
    working_set_len: int
    max_model_len: int
    target_active_concurrency: int
    active_concurrency: int
    cache_headroom_blocks: tuple[int, ...]
    cache_headroom_requests: tuple[float, ...]
    supported_concurrency_at_working_set: float
    supported_concurrency_at_max_model_len: Optional[float]
    memory_budget_bytes: int
    memory_reserved_bytes: int
    memory_used_bytes: int
    warnings: tuple[str, ...]

    @property
    def usable_blocks(self) -> tuple[int, ...]:
        """Blocks usable by requests in each pool (excludes the null block)."""
        return tuple(blocks - 1 for blocks in self.pool_num_blocks)


def _parse_float_tuple(
    name: str, raw: Optional[str], *, max_value: float
) -> Optional[tuple[float, ...]]:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)
    raw = raw.strip()
    if not raw:
        return None
    try:
        values = tuple(float(part.strip()) for part in raw.split(","))
    except ValueError as exc:
        raise KVPlannerError(
            f"{name} must be a comma-separated list of numbers, got {raw!r}"
        ) from exc
    for value in values:
        if not math.isfinite(value) or value < 0 or value > max_value:
            raise KVPlannerError(
                f"{name} entries must be finite and in [0, {max_value:g}], "
                f"got {raw!r}"
            )
    return values


def _as_finite_float(value, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise KVPlannerError(
            f"{context}: {value!r} is not a finite number"
        ) from exc
    if not math.isfinite(result):
        raise KVPlannerError(f"{context}: {value!r} is not finite")
    return result


def _validate_policy_common(policy: PoolPlanPolicy) -> None:
    if policy.target_active_concurrency < 1:
        raise KVPlannerError(
            "target_active_concurrency must be >= 1, got "
            f"{policy.target_active_concurrency}"
        )
    if policy.insufficient_memory not in ("error", "clamp"):
        raise KVPlannerError(
            "insufficient_memory must be 'error' or 'clamp', got "
            f"{policy.insufficient_memory!r}"
        )
    if policy.fill_remainder not in ("none", "cacheable", "smallest_page"):
        raise KVPlannerError(
            "fill_remainder must be 'none', 'cacheable' or 'smallest_page', got "
            f"{policy.fill_remainder!r}"
        )
    if policy.reserved_bytes < 0:
        raise KVPlannerError(
            f"reserved_bytes must be >= 0, got {policy.reserved_bytes}"
        )
    if (
        policy.cache_headroom_weights is not None
        and policy.cache_headroom_requests is not None
    ):
        raise KVPlannerError(
            "cache_headroom_weights and cache_headroom_requests are mutually "
            "exclusive"
        )
    for name, values in (
        ("cache_headroom_weights", policy.cache_headroom_weights),
        ("cache_headroom_requests", policy.cache_headroom_requests),
    ):
        if values is None:
            continue
        max_value = (
            MAX_CACHE_HEADROOM_WEIGHT
            if name == "cache_headroom_weights"
            else MAX_CACHE_HEADROOM_REQUESTS
        )
        total = 0.0
        for value in values:
            try:
                finite = _as_finite_float(value, name)
            except KVPlannerError:
                raise
            if finite < 0 or finite > max_value:
                raise KVPlannerError(
                    f"{name} entries must be finite and in [0, {max_value:g}], "
                    f"got {values!r}"
                )
            total += finite
            if not math.isfinite(total):
                raise KVPlannerError(f"sum of {name} is not finite: {values!r}")


def validate_pool_plan_policy(
    policy: PoolPlanPolicy,
    *,
    max_model_len: int,
    memory_budget_bytes: int,
    num_device_groups: int,
) -> int:
    """Validate a policy and inputs; return the effective working-set length.

    Validation is complete even when there are fewer than two device groups so
    that an enabled but misconfigured private-pool policy fails fast rather
    than being silently treated as the legacy shared pool.
    """
    if max_model_len <= 0:
        raise KVPlannerError(f"max_model_len must be > 0, got {max_model_len}")
    if memory_budget_bytes < 0:
        raise KVPlannerError(
            f"memory_budget_bytes must be >= 0, got {memory_budget_bytes}"
        )
    _validate_policy_common(policy)
    for name, values in (
        ("cache_headroom_weights", policy.cache_headroom_weights),
        ("cache_headroom_requests", policy.cache_headroom_requests),
    ):
        if values is not None and len(values) != num_device_groups:
            raise KVPlannerError(
                f"{name} must have one entry per device group "
                f"({num_device_groups}), got {len(values)}"
            )
    working_set_len = (
        policy.working_set_len
        if policy.working_set_len is not None
        else max_model_len
    )
    if working_set_len <= 0 or working_set_len > max_model_len:
        raise KVPlannerError(
            f"working_set_len must be in (0, max_model_len={max_model_len}], "
            f"got {working_set_len}"
        )
    if working_set_len < max_model_len and not policy.allow_below_max_model_len:
        raise KVPlannerError(
            f"working_set_len={working_set_len} < max_model_len={max_model_len}; "
            "set allow_below_max_model_len=True to explicitly accept that "
            "concurrency is only guaranteed up to working_set_len"
        )
    return working_set_len


def _legacy_working_set(
    value: int,
    source: str,
    max_model_len: int,
    notes: list[str],
) -> tuple[int, bool]:
    if value <= 0:
        raise KVPlannerError(f"{source} must be > 0, got {value}")
    if value > max_model_len:
        notes.append(
            f"{source}={value} exceeds max_model_len={max_model_len}; "
            "clamped to max_model_len"
        )
        value = max_model_len
    if value < max_model_len:
        notes.append(
            f"{source}={value} < max_model_len={max_model_len}: concurrency "
            f"is only guaranteed up to {value} tokens"
        )
    return value, True


def resolve_pool_policy(
    settings: PoolEnvSettings,
    *,
    max_model_len: int,
    max_num_seqs: int,
    working_set_len: Optional[int] = None,
) -> tuple[PoolPlanPolicy, list[str]]:
    """Resolve an explicit `PoolPlanPolicy` from env-like settings (pure).

    Raises :class:`KVPlannerError` for invalid settings. Real per-request
    demand is never scaled; deprecated ``DEMAND_SCALE`` only adds a warning
    note. Legacy ``PROMPT_LEN``/explicit working-set arguments keep working
    and allow a working set below ``max_model_len`` (with a warning note);
    the new explicit ``WORKING_SET_LEN`` requires
    ``ALLOW_BELOW_MAX_MODEL_LEN=True``.
    """
    if max_model_len <= 0:
        raise KVPlannerError(f"max_model_len must be > 0, got {max_model_len}")
    if max_num_seqs < 1:
        raise KVPlannerError(f"max_num_seqs must be >= 1, got {max_num_seqs}")

    notes: list[str] = []
    allow_below = False
    ws: Optional[int] = None
    if working_set_len is not None:
        ws, allow_below = _legacy_working_set(
            working_set_len, "target_prompt_len", max_model_len, notes
        )
    elif settings.working_set_len is not None:
        ws = settings.working_set_len
        if ws <= 0 or ws > max_model_len:
            raise KVPlannerError(
                "VLLM_PER_GROUP_KV_POOLS_WORKING_SET_LEN must be in "
                f"(0, max_model_len={max_model_len}], got {ws}"
            )
        allow_below = bool(settings.allow_below_max_model_len)
        if ws < max_model_len:
            if not allow_below:
                raise KVPlannerError(
                    f"VLLM_PER_GROUP_KV_POOLS_WORKING_SET_LEN={ws} < "
                    f"max_model_len={max_model_len}: concurrency is only "
                    "guaranteed up to that length. Set "
                    "VLLM_PER_GROUP_KV_POOLS_ALLOW_BELOW_MAX_MODEL_LEN=1 to "
                    "accept this explicitly, or drop the working-set override."
                )
            notes.append(
                f"working_set_len={ws} < max_model_len={max_model_len}: "
                f"concurrency is only guaranteed up to {ws} tokens"
            )
    elif settings.prompt_len is not None:
        notes.append(
            "VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN is deprecated; use "
            "VLLM_PER_GROUP_KV_POOLS_WORKING_SET_LEN instead. The old name "
            "keeps working but only guarantees concurrency at that length."
        )
        ws, allow_below = _legacy_working_set(
            settings.prompt_len,
            "VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN",
            max_model_len,
            notes,
        )

    demand_scale = _as_finite_float(
        settings.demand_scale, "VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE"
    )
    if demand_scale <= 0:
        raise KVPlannerError(
            "VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE must be > 0, got "
            f"{demand_scale!r}"
        )
    if demand_scale != 1.0:
        notes.append(
            f"deprecated VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE={demand_scale} "
            "ignored (demand is never scaled)"
        )

    try:
        headroom = int(settings.active_headroom)
    except (TypeError, ValueError) as exc:
        raise KVPlannerError(
            "VLLM_PER_GROUP_KV_POOLS_ACTIVE_HEADROOM must be an integer, got "
            f"{settings.active_headroom!r}"
        ) from exc
    if headroom < 0:
        raise KVPlannerError(
            "VLLM_PER_GROUP_KV_POOLS_ACTIVE_HEADROOM must be >= 0, got "
            f"{headroom}"
        )

    weights = _parse_float_tuple(
        "VLLM_PER_GROUP_KV_POOLS_CACHE_HEADROOM_WEIGHTS",
        settings.cache_headroom_weights,
        max_value=MAX_CACHE_HEADROOM_WEIGHT,
    )
    requests = _parse_float_tuple(
        "VLLM_PER_GROUP_KV_POOLS_CACHE_HEADROOM_REQUESTS",
        settings.cache_headroom_requests,
        max_value=MAX_CACHE_HEADROOM_REQUESTS,
    )
    if weights is not None and requests is not None:
        raise KVPlannerError(
            "VLLM_PER_GROUP_KV_POOLS_CACHE_HEADROOM_WEIGHTS and "
            "VLLM_PER_GROUP_KV_POOLS_CACHE_HEADROOM_REQUESTS are mutually "
            "exclusive"
        )
    policy = PoolPlanPolicy(
        target_active_concurrency=max_num_seqs + headroom,
        working_set_len=ws,
        allow_below_max_model_len=allow_below,
        cache_headroom_weights=weights,
        cache_headroom_requests=requests,
        # max_num_seqs is a scheduler admission cap, not a KV sizing target.
        # Size each private pool from the memory budget and clamp the active
        # concurrency instead of failing startup when it cannot fit them all.
        insufficient_memory="clamp",
    )
    _validate_policy_common(policy)
    return policy, notes


def resolve_shared_fallback(
    error: KVPlannerError, *, allow_shared_fallback: bool
) -> str:
    """Fail fast by default; only an explicit opt-in allows shared fallback.

    Returns the warning text when ``allow_shared_fallback`` is true, otherwise
    re-raises ``error`` unchanged.
    """
    if not allow_shared_fallback:
        raise error
    return str(error)


def _floor_mul(value: float, multiplier: int, context: str) -> int:
    finite_value = _as_finite_float(value, context)
    try:
        product = finite_value * multiplier
    except OverflowError as exc:
        raise KVPlannerError(
            f"{context}: {finite_value!r} * {multiplier} overflows"
        ) from exc
    if not math.isfinite(product):
        raise KVPlannerError(
            f"{context}: {finite_value!r} * {multiplier} is not finite"
        )
    return int(math.floor(product))


def _weighted_share(
    available: int, weight: float, total_weight: float, context: str
) -> float:
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise KVPlannerError(f"{context}: total weight must be finite and > 0")
    ratio = weight / total_weight
    if not math.isfinite(ratio):
        raise KVPlannerError(f"{context}: non-finite weight ratio")
    try:
        share = available * ratio
    except OverflowError as exc:
        raise KVPlannerError(f"{context}: weighted share overflows") from exc
    if not math.isfinite(share):
        raise KVPlannerError(f"{context}: weighted share is not finite")
    return share


def _floor_blocks_from_share(share: float, page_bytes: int, context: str) -> int:
    if not math.isfinite(share):
        raise KVPlannerError(f"{context}: share is not finite")
    return int(math.floor(share / page_bytes))


def _distribute_leftover(
    blocks: list[int],
    leftover_bytes: int,
    pages: Sequence[int],
    allowed: Sequence[int],
    weights: Optional[dict[int, float]],
) -> int:
    """Hand ``leftover_bytes`` to ``allowed`` groups; return bytes consumed.

    When ``weights`` carries positive entries, bytes are shared proportionally
    to weights first; whatever rounding leaves is then packed into the
    smallest-page eligible pools (the only blocks that can still fit).
    """
    if leftover_bytes <= 0 or not allowed:
        return 0
    allowed_list = [i for i in allowed if pages[i] > 0]
    if not allowed_list:
        return 0
    used = 0
    if weights:
        positive = [i for i in allowed_list if weights.get(i, 0.0) > 0]
        total_weight = sum(weights.get(i, 0.0) for i in positive)
        if not math.isfinite(total_weight):
            raise KVPlannerError(
                "cache_headroom_weights total weight is not finite"
            )
        if positive and total_weight > 0:
            for i in positive:
                share = _weighted_share(
                    leftover_bytes,
                    weights[i],
                    total_weight,
                    "cache_headroom_weights fill",
                )
                add = _floor_blocks_from_share(
                    share, pages[i], "cache_headroom_weights fill"
                )
                if add > 0:
                    blocks[i] += add
                    used += add * pages[i]
            eligible = positive
        else:
            eligible = allowed_list
    else:
        eligible = allowed_list
    remaining = leftover_bytes - used
    while remaining > 0:
        candidates = [i for i in eligible if pages[i] <= remaining]
        if not candidates:
            break
        i = min(candidates, key=lambda j: (pages[j], j))
        add = remaining // pages[i]
        blocks[i] += add
        remaining -= add * pages[i]
        used += add * pages[i]
    return used


def _supported_concurrency(
    blocks: Sequence[int], demands: Sequence[Optional[int]]
) -> Optional[float]:
    values = [
        (blocks[i] - 1) / demands[i]
        for i in range(len(blocks))
        if demands[i] is not None and demands[i] > 0
    ]
    return min(values) if values else None


def plan_group_pools(
    profiles: Sequence[GroupProfile],
    policy: PoolPlanPolicy,
    *,
    max_model_len: int,
    memory_budget_bytes: int,
    max_num_seqs: Optional[int] = None,
) -> Optional[PoolPlan]:
    """Split ``memory_budget_bytes`` into one private pool per device group.

    Returns ``None`` when there are fewer than two device groups: private
    pools then add nothing over the legacy shared pool and the caller keeps
    the shared layout.  Raises :class:`InsufficientKVMemory` when the budget
    cannot hold the requested target concurrency (unless ``clamp`` is set).
    """
    if max_num_seqs is not None and max_num_seqs < 1:
        raise KVPlannerError(f"max_num_seqs must be >= 1, got {max_num_seqs}")

    device = [profile for profile in profiles if not profile.host_resident]
    # Validate policy and working-set inputs before the single-group early
    # return, so an enabled but misconfigured policy fails fast instead of
    # silently looking like "nothing to split".
    working_set_len = validate_pool_plan_policy(
        policy,
        max_model_len=max_model_len,
        memory_budget_bytes=memory_budget_bytes,
        num_device_groups=len(device),
    )
    if len(device) <= 1:
        return None

    warnings: list[str] = []
    for index, profile in enumerate(device):
        if profile.page_bytes <= 0:
            raise KVPlannerError(
                f"group {profile.group_index} has non-positive page_bytes="
                f"{profile.page_bytes}"
            )
        if profile.blocks_per_request < 0:
            raise KVPlannerError(
                f"group {profile.group_index} has negative blocks_per_request="
                f"{profile.blocks_per_request}"
            )
        if (
            profile.blocks_per_request_max_model_len is not None
            and profile.blocks_per_request_max_model_len < 0
        ):
            raise KVPlannerError(
                f"group {profile.group_index} has negative "
                "blocks_per_request_max_model_len="
                f"{profile.blocks_per_request_max_model_len}"
            )

    demand = [profile.blocks_per_request for profile in device]
    pages = [profile.page_bytes for profile in device]
    max_demand = [profile.blocks_per_request_max_model_len for profile in device]
    num_groups = len(device)

    target_c = policy.target_active_concurrency
    if max_num_seqs is not None and target_c > max_num_seqs:
        warnings.append(
            f"target_active_concurrency={target_c} exceeds max_num_seqs="
            f"{max_num_seqs}; the scheduler cannot use the extra concurrency"
        )

    # Each pool keeps one null block (BlockPool pops one on construction).
    null_bytes = sum(pages)
    fixed_bytes = policy.reserved_bytes + null_bytes
    if memory_budget_bytes < fixed_bytes:
        raise InsufficientKVMemory(
            "KV cache memory budget cannot hold the per-pool null blocks: "
            f"need {fixed_bytes} bytes, budget {memory_budget_bytes} bytes",
            requested_concurrency=target_c,
            max_supported_concurrency=0,
            required_bytes=fixed_bytes,
            budget_bytes=memory_budget_bytes,
        )
    usable_budget = memory_budget_bytes - fixed_bytes
    bytes_per_concurrency = sum(
        demand[i] * pages[i] for i in range(num_groups)
    )

    if bytes_per_concurrency <= 0:
        # Every device group has zero demand; any positive budget is enough.
        active_c = target_c
        max_supported: Optional[int] = None
    else:
        max_supported = usable_budget // bytes_per_concurrency
        if target_c * bytes_per_concurrency > usable_budget:
            required = fixed_bytes + target_c * bytes_per_concurrency
            if policy.insufficient_memory == "error":
                raise InsufficientKVMemory(
                    "insufficient KV cache memory for "
                    f"target_active_concurrency={target_c} at "
                    f"working_set_len={working_set_len}: need {required} bytes "
                    f"(budget {memory_budget_bytes} bytes); "
                    f"max_supported_concurrency={max_supported}",
                    requested_concurrency=target_c,
                    max_supported_concurrency=max_supported,
                    required_bytes=required,
                    budget_bytes=memory_budget_bytes,
                )
            active_c = min(target_c, max_supported)
            if active_c < 1:
                raise InsufficientKVMemory(
                    "insufficient KV cache memory for even one active request "
                    f"at working_set_len={working_set_len}: need at least "
                    f"{fixed_bytes + bytes_per_concurrency} bytes, budget "
                    f"{memory_budget_bytes} bytes",
                    requested_concurrency=target_c,
                    max_supported_concurrency=0,
                    required_bytes=fixed_bytes + bytes_per_concurrency,
                    budget_bytes=memory_budget_bytes,
                )
            warnings.append(
                f"clamped active concurrency from {target_c} to {active_c} to "
                "fit the KV cache memory budget"
            )
        else:
            active_c = target_c

    # Mandatory blocks: null block + active concurrency * real demand.
    blocks = [1 + active_c * demand[i] for i in range(num_groups)]
    mandatory_usable_bytes = sum(
        active_c * demand[i] * pages[i] for i in range(num_groups)
    )
    extra_bytes = usable_budget - mandatory_usable_bytes

    # Prefix-cache headroom.
    if extra_bytes > 0:
        if policy.cache_headroom_requests is not None:
            requested = [
                _floor_mul(
                    req, demand[i], "cache_headroom_requests"
                )
                for i, req in enumerate(policy.cache_headroom_requests)
            ]
            requested_bytes = sum(requested[i] * pages[i] for i in range(num_groups))
            headroom = list(requested)
            if requested_bytes > extra_bytes:
                try:
                    scale = extra_bytes / requested_bytes
                except OverflowError as exc:
                    raise KVPlannerError(
                        "cache_headroom_requests scaling overflows"
                    ) from exc
                if not math.isfinite(scale):
                    raise KVPlannerError(
                        "cache_headroom_requests scaling is not finite"
                    )
                scaled: list[int] = []
                for value in requested:
                    try:
                        product = value * scale
                    except OverflowError as exc:
                        raise KVPlannerError(
                            "scaled cache_headroom_requests overflows"
                        ) from exc
                    if not math.isfinite(product):
                        raise KVPlannerError(
                            "scaled cache_headroom_requests is not finite"
                        )
                    scaled.append(int(math.floor(product)))
                headroom = scaled
                warnings.append(
                    "requested prefix-cache headroom was scaled down to fit "
                    "the memory budget"
                )
            leftover = extra_bytes - sum(
                headroom[i] * pages[i] for i in range(num_groups)
            )
            if leftover > 0 and policy.fill_remainder != "none":
                if policy.fill_remainder == "cacheable":
                    allowed = [
                        i for i in range(num_groups) if device[i].prefix_cacheable
                    ]
                else:
                    allowed = list(range(num_groups))
                weights = (
                    {i: policy.cache_headroom_weights[i] for i in allowed}
                    if policy.cache_headroom_weights is not None
                    else None
                )
                used = _distribute_leftover(
                    headroom, leftover, pages, allowed, weights
                )
                leftover -= used
            for i in range(num_groups):
                blocks[i] += headroom[i]
        else:
            default_weights = policy.cache_headroom_weights is None
            weights = (
                list(policy.cache_headroom_weights)
                if not default_weights
                else [
                    float(demand[i] * pages[i])
                    if device[i].prefix_cacheable
                    else 0.0
                    for i in range(num_groups)
                ]
            )
            total_weight = sum(weights)
            if not math.isfinite(total_weight):
                raise KVPlannerError(
                    "cache_headroom_weights total weight is not finite"
                )
            headroom = [0] * num_groups
            if total_weight > 0:
                for i in range(num_groups):
                    if weights[i] > 0:
                        share = _weighted_share(
                            extra_bytes,
                            weights[i],
                            total_weight,
                            "cache_headroom_weights",
                        )
                        headroom[i] = _floor_blocks_from_share(
                            share, pages[i], "cache_headroom_weights"
                        )
            leftover = extra_bytes - sum(
                headroom[i] * pages[i] for i in range(num_groups)
            )
            # Default byte weighting already yields equal request-equivalents;
            # its sub-one-block-per-group rounding remainder is left unused so
            # the plan stays monotonic in budget instead of dumping the whole
            # remainder into the smallest-page cacheable group.
            if (
                leftover > 0
                and policy.fill_remainder != "none"
                and not (default_weights and policy.fill_remainder == "cacheable")
            ):
                if policy.fill_remainder == "cacheable":
                    allowed = [
                        i
                        for i in range(num_groups)
                        if device[i].prefix_cacheable and weights[i] > 0
                    ]
                    weight_map = {i: weights[i] for i in allowed}
                else:
                    allowed = list(range(num_groups))
                    weight_map = None
                used = _distribute_leftover(
                    headroom, leftover, pages, allowed, weight_map
                )
                leftover -= used
            for i in range(num_groups):
                blocks[i] += headroom[i]

    used_bytes = sum(blocks[i] * pages[i] for i in range(num_groups))
    if used_bytes + policy.reserved_bytes > memory_budget_bytes:
        raise KVPlannerError(
            "internal planner error: allocated "
            f"{used_bytes + policy.reserved_bytes} bytes exceeds budget "
            f"{memory_budget_bytes} bytes"
        )

    cache_headroom_blocks = tuple(
        blocks[i] - 1 - active_c * demand[i] for i in range(num_groups)
    )
    cache_headroom_requests = tuple(
        (
            cache_headroom_blocks[i] / demand[i]
            if demand[i] > 0
            else 0.0
        )
        for i in range(num_groups)
    )

    supported_ws = _supported_concurrency(blocks, demand)
    if supported_ws is None:
        supported_ws = math.inf
    supported_max = (
        _supported_concurrency(blocks, max_demand)
        if all(value is not None for value in max_demand)
        else None
    )

    return PoolPlan(
        pool_num_blocks=tuple(blocks),
        group_indices=tuple(profile.group_index for profile in device),
        blocks_per_request=tuple(demand),
        blocks_per_request_max_model_len=tuple(max_demand),
        page_bytes=tuple(pages),
        working_set_len=working_set_len,
        max_model_len=max_model_len,
        target_active_concurrency=target_c,
        active_concurrency=active_c,
        cache_headroom_blocks=cache_headroom_blocks,
        cache_headroom_requests=cache_headroom_requests,
        supported_concurrency_at_working_set=supported_ws,
        supported_concurrency_at_max_model_len=supported_max,
        memory_budget_bytes=memory_budget_bytes,
        memory_reserved_bytes=policy.reserved_bytes,
        memory_used_bytes=used_bytes,
        warnings=tuple(warnings),
    )


def format_pool_plan(plan: PoolPlan) -> str:
    """Human-readable, explicit report of a plan (never a bare 'concurrency')."""
    lines = [
        (
            f"working_set_len={plan.working_set_len} "
            f"max_model_len={plan.max_model_len} "
            f"target_active_concurrency={plan.target_active_concurrency} "
            f"active_concurrency={plan.active_concurrency} "
            f"memory={plan.memory_used_bytes}/{plan.memory_budget_bytes} bytes "
            f"reserved={plan.memory_reserved_bytes} bytes"
        )
    ]
    for i in range(len(plan.pool_num_blocks)):
        dmax = plan.blocks_per_request_max_model_len[i]
        d_ws = plan.blocks_per_request[i]
        supported_ws = (
            f"{(plan.pool_num_blocks[i] - 1) / d_ws:.2f}" if d_ws > 0 else "n/a"
        )
        supported = (
            f"{(plan.pool_num_blocks[i] - 1) / dmax:.2f}"
            if dmax is not None and dmax > 0
            else "n/a"
        )
        lines.append(
            f"  pool[{i}] group={plan.group_indices[i]} "
            f"blocks={plan.pool_num_blocks[i]} "
            f"usable={plan.pool_num_blocks[i] - 1} "
            f"page_bytes={plan.page_bytes[i]} "
            f"d(ws)={d_ws} "
            f"d(max)={dmax if dmax is not None else 'n/a'} "
            f"supported@ws={supported_ws} "
            f"supported@max={supported} "
            f"cache_headroom_blocks={plan.cache_headroom_blocks[i]} "
            f"cache_headroom_req_eq={plan.cache_headroom_requests[i]:.2f}"
        )
    supported_max = plan.supported_concurrency_at_max_model_len
    max_text = f"{supported_max:.2f}" if supported_max is not None else "n/a"
    lines.append(
        "  guaranteed_concurrency_at_working_set="
        f"{plan.supported_concurrency_at_working_set:.2f} "
        f"guaranteed_concurrency_at_max_model_len={max_text}"
    )
    for warning in plan.warnings:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines)


def unsupported_reason(
    *,
    num_pipeline_stages: int,
    has_hisparse: bool,
    has_host_resident_group: bool,
    extensible_kv_cache: bool = False,
    num_gpu_blocks_override: Optional[int] = None,
    needs_kv_cache_zeroing: bool = False,
) -> Optional[str]:
    """Return why per-group private pools cannot be used, or ``None``.

    ``needs_kv_cache_zeroing`` covers every layout whose worker-side block
    metadata is block-id-only and not yet pool-tagged: Mamba layers,
    mixed-precision KV caches, and the partial hash hits / CoW copies that
    imply a Mamba group.
    """
    if num_pipeline_stages != 1:
        return (
            f"pipeline stages = {num_pipeline_stages} (only a single stage is "
            "supported)"
        )
    if has_hisparse:
        return "HiSparse is enabled"
    if has_host_resident_group:
        return "a host-resident KV cache group is present"
    if extensible_kv_cache:
        return "extensible KV cache is enabled"
    if num_gpu_blocks_override is not None:
        return "num_gpu_blocks_override is set"
    if needs_kv_cache_zeroing:
        return (
            "the model needs worker-side KV cache zeroing (Mamba layers, "
            "mixed-precision KV cache, or partial hash hits)"
        )
    return None
