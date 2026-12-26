"""Global concurrency cap (default 2400) & priority-based teacher allocator.

Prevents HTTP 429 rate-limit errors (e.g., against DeepSeek Direct's 2,500
concurrency cap) by enforcing a single hard ceiling across all teachers and
allocating slots in priority order:

  - strict_priority (default): finish highest-priority teachers first, then
    pass any leftover slots down to the next priority tier, and so on.
  - weighted: split available slots proportionally to each active teacher's
    priority index (redistributing unused slots if a teacher has less demand).
"""

from __future__ import annotations

import json
from typing import Any, Literal

DEFAULT_MAX_TOTAL_CONCURRENCY = 2400
HARD_CAP_MAX_CONCURRENCY = 2400
DEFAULT_CONCURRENCY_MODE: Literal["strict_priority", "weighted"] = "strict_priority"
CONCURRENCY_STATE_KEY = "concurrency_settings"


def _read_settings(store) -> dict[str, Any]:
    if not hasattr(store, "get_system_state"):
        return {
            "max_total_concurrency": DEFAULT_MAX_TOTAL_CONCURRENCY,
            "mode": DEFAULT_CONCURRENCY_MODE,
        }
    raw = store.get_system_state(CONCURRENCY_STATE_KEY)
    if not raw:
        return {
            "max_total_concurrency": DEFAULT_MAX_TOTAL_CONCURRENCY,
            "mode": DEFAULT_CONCURRENCY_MODE,
        }
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        data = {}
    cap = int(data.get("max_total_concurrency", DEFAULT_MAX_TOTAL_CONCURRENCY))
    cap = max(1, min(HARD_CAP_MAX_CONCURRENCY, cap))
    mode = data.get("mode", DEFAULT_CONCURRENCY_MODE)
    if mode not in ("strict_priority", "weighted"):
        mode = DEFAULT_CONCURRENCY_MODE
    return {"max_total_concurrency": cap, "mode": mode}


def get_concurrency_settings(store) -> dict[str, Any]:
    cfg = _read_settings(store)
    cfg["hard_cap"] = HARD_CAP_MAX_CONCURRENCY
    return cfg


def set_concurrency_settings(
    store,
    *,
    max_total_concurrency: int | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    current = _read_settings(store)
    if max_total_concurrency is not None:
        val = int(max_total_concurrency)
        if not 1 <= val <= HARD_CAP_MAX_CONCURRENCY:
            raise ValueError(
                f"max_total_concurrency must be between 1 and {HARD_CAP_MAX_CONCURRENCY}, got {val}"
            )
        current["max_total_concurrency"] = val
    if mode is not None:
        if mode not in ("strict_priority", "weighted"):
            raise ValueError("mode must be 'strict_priority' or 'weighted'")
        current["mode"] = mode
    if hasattr(store, "set_system_state"):
        store.set_system_state(CONCURRENCY_STATE_KEY, json.dumps(current))
    current["hard_cap"] = HARD_CAP_MAX_CONCURRENCY
    return current


def allocate_concurrency(
    demands: dict[str, int],
    priorities: dict[str, int],
    *,
    max_total: int = DEFAULT_MAX_TOTAL_CONCURRENCY,
    mode: str = DEFAULT_CONCURRENCY_MODE,
) -> dict[str, int]:
    """Split up to ``max_total`` concurrency slots across active tenants/teachers.

    Parameters
    ----------
    demands:
        Mapping of tenant_id (or teacher_id) -> pending submission count.
    priorities:
        Mapping of tenant_id (or teacher_id) -> priority index (higher = first).
    max_total:
        Maximum total concurrent slots across the whole system (capped at 2400).
    mode:
        ``"strict_priority"`` (finish highest-priority first, then next) or
        ``"weighted"`` (proportional share by priority index).
    """
    cap = max(0, min(HARD_CAP_MAX_CONCURRENCY, int(max_total)))
    active = {k: int(v) for k, v in demands.items() if int(v) > 0}
    if not active or cap == 0:
        return {}

    def _sort_key(tid: str) -> tuple[int, int, str]:
        p = int(priorities.get(tid, 100))
        if p == -1:
            return (0, 0, tid)
        return (1, -p, tid)

    # Deterministic order: priority == -1 ALWAYS first (exclusive), then highest >= 0.
    ordered_ids = sorted(active.keys(), key=_sort_key)
    allocations: dict[str, int] = {k: 0 for k in ordered_ids}

    # Phase 1: exclusive priority == -1 teachers consume up to the full cap (2400)
    # before any non-(-1) teacher receives a slot.
    vip_ids = [tid for tid in ordered_ids if int(priorities.get(tid, 100)) == -1]
    remaining = cap
    if vip_ids:
        if mode == "strict_priority" or len(vip_ids) == 1:
            for tid in vip_ids:
                if remaining <= 0:
                    break
                give = min(active[tid], remaining)
                allocations[tid] = give
                remaining -= give
        else:
            # Multiple active -1 teachers share the cap evenly (water-filling).
            vip_pool = set(vip_ids)
            while remaining > 0 and vip_pool:
                even = max(1, remaining // len(vip_pool))
                assigned_any = 0
                saturated: list[str] = []
                for tid in sorted(vip_pool):
                    if remaining <= 0:
                        break
                    need = active[tid] - allocations[tid]
                    give = min(need, even, remaining)
                    if give > 0:
                        allocations[tid] += give
                        remaining -= give
                        assigned_any += give
                    if allocations[tid] >= active[tid]:
                        saturated.append(tid)
                for tid in saturated:
                    vip_pool.discard(tid)
                if assigned_any == 0:
                    break

    normal_ids = [tid for tid in ordered_ids if int(priorities.get(tid, 100)) != -1]
    if remaining <= 0 or not normal_ids:
        return allocations

    if mode == "strict_priority":
        for tid in normal_ids:
            if remaining <= 0:
                break
            give = min(active[tid], remaining)
            allocations[tid] = give
            remaining -= give
        return allocations

    # Weighted mode with iterative water-filling so no slots are wasted.
    pool = set(normal_ids)
    while remaining > 0 and pool:
        weights = {tid: max(1, int(priorities.get(tid, 100))) for tid in pool}
        total_weight = sum(weights.values())
        assigned_any = 0
        saturated = []
        shares: dict[str, int] = {}
        for tid in sorted(pool, key=lambda k: (-weights[k], k)):
            need = active[tid] - allocations[tid]
            raw_share = int((remaining * weights[tid]) // total_weight)
            give = min(need, raw_share)
            if give > 0:
                shares[tid] = give
        # Distribute rounding remainder in priority order.
        leftover = remaining - sum(shares.values())
        for tid in sorted(pool, key=lambda k: (-weights[k], k)):
            if leftover <= 0:
                break
            need = active[tid] - allocations[tid] - shares.get(tid, 0)
            if need > 0:
                shares[tid] = shares.get(tid, 0) + 1
                leftover -= 1
        for tid, give in shares.items():
            allocations[tid] += give
            assigned_any += give
            if allocations[tid] >= active[tid]:
                saturated.append(tid)
        remaining -= assigned_any
        for tid in saturated:
            pool.discard(tid)
        if assigned_any == 0:
            break
    return allocations


def compute_live_allocation_plan(
    store,
    demands: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a snapshot of concurrency settings, teacher priorities, and slot split."""
    from .teachers import list_teachers, teacher_priority_map

    cfg = get_concurrency_settings(store)
    teachers = list_teachers(store)
    prio_map = teacher_priority_map(store)
    active_demands = dict(demands) if demands is not None else {}

    if demands is None and hasattr(store, "queue_health_summary"):
        try:
            qh = store.queue_health_summary()
            by_tenant = qh.get("pending_by_tenant") or {}
            if isinstance(by_tenant, dict):
                active_demands = {str(k): int(v) for k, v in by_tenant.items() if int(v) > 0}
        except Exception:
            active_demands = {}

    allocations = allocate_concurrency(
        active_demands,
        prio_map,
        max_total=cfg["max_total_concurrency"],
        mode=cfg["mode"],
    )
    return {
        "max_total_concurrency": cfg["max_total_concurrency"],
        "hard_cap": cfg["hard_cap"],
        "mode": cfg["mode"],
        "total_pending": sum(active_demands.values()),
        "total_allocated": sum(allocations.values()),
        "allocations": allocations,
        "demands": active_demands,
        "teachers": [
            {
                "teacher_id": t["teacher_id"],
                "name": t["name"],
                "tenant_id": t["tenant_id"],
                "priority": t["priority"],
                "pending": active_demands.get(t["tenant_id"], 0),
                "allocated": allocations.get(t["tenant_id"], 0),
            }
            for t in teachers
        ],
    }
