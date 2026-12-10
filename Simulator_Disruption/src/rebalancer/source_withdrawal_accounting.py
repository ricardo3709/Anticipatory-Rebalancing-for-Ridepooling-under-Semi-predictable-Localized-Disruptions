"""Audit shortage-inducing anticipatory withdrawals.

The functions in this module are deliberately independent of the optimizer.
They consume the source-balance state already used by the overall-balance
model and the assignments returned by either anticipatory policy.  Keeping
the accounting pure prevents the diagnostic from changing the optimization
problem or consuming additional random numbers.
"""

from __future__ import annotations

import math
from collections import Counter


def shortage_inducing_withdrawal(supply, normal_requirement, withdrawals):
    """Return pre/post shortage and the increment caused by withdrawals."""
    supply = float(supply)
    normal_requirement = float(normal_requirement)
    withdrawal_value = float(withdrawals)
    if not all(math.isfinite(value) for value in (
        supply,
        normal_requirement,
        withdrawal_value,
    )):
        raise ValueError("Supply, requirement, and withdrawals must be finite")
    if supply < 0 or normal_requirement < 0:
        raise ValueError("Supply and normal requirement must be non-negative")
    if not withdrawal_value.is_integer():
        raise ValueError(
            f"withdrawals must be an integer count, got {withdrawals}"
        )
    withdrawals = int(withdrawal_value)
    if withdrawals < 0:
        raise ValueError(f"withdrawals must be non-negative, got {withdrawals}")

    shortage_before = max(normal_requirement - supply, 0.0)
    shortage_after = max(
        normal_requirement - supply + withdrawals,
        0.0,
    )
    increment = shortage_after - shortage_before
    equivalent_increment = max(
        withdrawals - max(supply - normal_requirement, 0.0),
        0.0,
    )

    if not math.isclose(increment, equivalent_increment, abs_tol=1e-9):
        raise AssertionError(
            "Shortage-increment identities disagree: "
            f"difference={increment}, surplus_form={equivalent_increment}"
        )
    if increment < -1e-9 or increment > withdrawals + 1e-9:
        raise AssertionError(
            f"Shortage increment {increment} is outside [0, {withdrawals}]"
        )

    return {
        "shortage_before": shortage_before,
        "shortage_after": shortage_after,
        "shortage_increment": increment,
        "available_surplus": max(supply - normal_requirement, 0.0),
    }


def _status_name(vehicle):
    status = getattr(vehicle, "status", None)
    return str(getattr(status, "name", status))


def _assignment_fields(assignment):
    if len(assignment) < 4:
        raise ValueError(
            "Expected assignment=(vehicle, disruption, wave, target_node)"
        )
    vehicle, disruption, wave_idx, target_node = assignment[:4]
    return vehicle, disruption, wave_idx, target_node


def build_shortage_inducing_withdrawal_record(
    assignments,
    source_context,
    system_time,
    policy,
    formulation=None,
):
    """Build one decision-epoch SIW record for DP or OB.

    A vehicle is attributed to the source zone containing its predicted
    available node.  Only zones whose metadata kind is ``non_disruption``
    contribute to the SIW numerator and denominator.  Assignments from a
    disruption-source zone or from an unmapped node are retained as explicit
    diagnostics but excluded from the defined metric.
    """
    assignments = list(assignments or [])
    source_context = source_context or {}
    source_node_to_zone = source_context.get("source_node_to_zone", {}) or {}
    source_zone_meta = source_context.get("balance_zone_meta", []) or []
    source_system_info = source_context.get("source_system_info", {}) or {}
    terminal_cache = source_context.get("terminal_cache", {}) or {}
    partition_excluded_nodes = source_context.get(
        "partition_excluded_node_to_disruption",
        {},
    ) or {}

    q_by_source = Counter()
    withdrawal_records = []
    disrupted_source_withdrawals = 0
    partition_excluded_source_withdrawals = 0
    unmapped_source_withdrawals = 0

    for assignment in assignments:
        vehicle, disruption, wave_idx, target_node = _assignment_fields(
            assignment
        )
        vehicle_id = getattr(vehicle, "id", None)
        available_time, available_node = terminal_cache.get(
            vehicle_id,
            (math.inf, None),
        )

        source_zone_idx = None
        if available_node is not None and math.isfinite(float(available_time)):
            source_zone_idx = source_node_to_zone.get(int(available_node))

        source_type = "unmapped"
        source_disruption_id = None
        if source_zone_idx is not None:
            source_zone_idx = int(source_zone_idx)
            if not 0 <= source_zone_idx < len(source_zone_meta):
                raise AssertionError(
                    f"Invalid source zone index {source_zone_idx} for "
                    f"{len(source_zone_meta)} source zones"
                )
            meta = source_zone_meta[source_zone_idx]
            source_type = str(meta.get("kind", "unmapped"))
            source_disruption_id = meta.get("disruption_id")
        elif (
            available_node is not None
            and int(available_node) in partition_excluded_nodes
        ):
            # The node belongs to a relevant-but-not-visible disruption that
            # the platform excluded from its non-disruption partition.  It is
            # a disruption source, not an unclassified source, and therefore
            # remains outside the SIW denominator by definition.
            source_type = "disruption"
            source_disruption_id = int(
                partition_excluded_nodes[int(available_node)]
            )
            partition_excluded_source_withdrawals += 1

        if source_type == "non_disruption":
            q_by_source[source_zone_idx] += 1
        elif source_type == "disruption":
            disrupted_source_withdrawals += 1
        else:
            unmapped_source_withdrawals += 1

        withdrawal_records.append({
            "veh_id": vehicle_id,
            "available_time": (
                float(available_time)
                if math.isfinite(float(available_time)) else None
            ),
            "available_node": (
                int(available_node) if available_node is not None else None
            ),
            "source_zone_idx": source_zone_idx,
            "source_type": source_type,
            "source_disruption_id": source_disruption_id,
            "target_disruption_id": int(disruption.Disruption_ID),
            "wave_idx": wave_idx,
            "target_node": int(target_node),
            "source_status": _status_name(vehicle),
        })

    source_records = []
    for source_zone_idx, meta in enumerate(source_zone_meta):
        if meta.get("kind") != "non_disruption":
            continue
        info = source_system_info.get(source_zone_idx)
        if info is None:
            raise AssertionError(
                f"Missing source_system_info for source zone {source_zone_idx}"
            )

        supply = float(info["S_exp"])
        normal_requirement = float(info["opp_base"])
        withdrawals = int(q_by_source.get(source_zone_idx, 0))
        shortage = shortage_inducing_withdrawal(
            supply,
            normal_requirement,
            withdrawals,
        )
        source_records.append({
            "source_zone_idx": int(source_zone_idx),
            "source_node_count": len(meta.get("nodes", [])),
            "S_exp": supply,
            "n_normal": normal_requirement,
            "Q_out": withdrawals,
            **shortage,
        })

    numerator = sum(
        float(record["shortage_increment"])
        for record in source_records
    )
    denominator = sum(int(record["Q_out"]) for record in source_records)
    if denominator != sum(q_by_source.values()):
        raise AssertionError(
            "Source-level withdrawals do not match attributed assignments"
        )
    if len(assignments) != (
        denominator
        + disrupted_source_withdrawals
        + unmapped_source_withdrawals
    ):
        raise AssertionError("Assignment source categories do not add up")

    source_horizon = source_context.get("source_horizon")
    if source_horizon is None and source_system_info:
        source_horizon = next(iter(source_system_info.values())).get("horizon")

    return {
        "system_time": float(system_time),
        "policy": str(policy),
        "formulation": None if formulation is None else str(formulation),
        "visible_disruption_ids": [
            int(disruption_id)
            for disruption_id in source_context.get(
                "visible_disruption_ids",
                [],
            )
        ],
        "source_horizon": (
            None if source_horizon is None else float(source_horizon)
        ),
        "total_new_assignments": len(assignments),
        "non_disrupted_source_withdrawals": denominator,
        "disrupted_source_withdrawals": disrupted_source_withdrawals,
        "partition_excluded_source_withdrawals": (
            partition_excluded_source_withdrawals
        ),
        "unmapped_source_withdrawals": unmapped_source_withdrawals,
        "siw_numerator": numerator,
        "siw_denominator": denominator,
        "source_records": source_records,
        "withdrawal_records": withdrawal_records,
    }
