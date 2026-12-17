"""Planning versus inference tradeoff (Stage 3 deeparcade DA5).

Raw score does not compare an 80-simulation MCTS move with a single
greedy or learned inference step fairly: they spend different compute
per decision. This module is the measurement contract for that
comparison. Every arm plays the same fixed episode keys on the same
board, and the document recomputes every summary from the stored
per-episode rows, so a stored number that no longer matches its rows
is rejected instead of quoted.

Arms are judged against a p95 move-latency budget first and score
second, the same rule the playable game uses: a slower arm that
scores more is not automatically the better configuration.
``select_under_latency_budget`` is that verdict, applied at several
budgets so the tradeoff curve, not one operating point, is the
result.

Provenance: rows are measured play on the stated board and seeds.
Latencies are wall-clock on the measuring machine and are labeled as
such in the document; scores, simulation counts and node counts are
exact for the recorded seeds, except deadline-truncated arms, whose
completed simulation count depends on machine load by design and is
reported per decision rather than assumed.
"""

from __future__ import annotations

import math
import statistics

SCHEMA_VERSION = 1
STUDY_ID = "DA5"

_ROW_FIELDS = (
    "index", "env_key", "policy_key", "score", "steps", "decisions",
    "decision_seconds", "simulations_completed", "nodes_created_total",
    "nodes_created_max", "deadline_hits", "node_budget_hits",
    "value_evaluations",
)


class PlanningTradeoffError(ValueError):
    """A tradeoff row or document failed validation."""


def percentile(values, q):
    """q-th percentile of a non-empty list, nearest-rank style.

    Sorted ascending, index min(n - 1, int(q * n)), the same rule
    the search frontier study uses, so a stored p95 recomputes
    exactly from the stored latencies.
    """
    if not values:
        raise PlanningTradeoffError(
            "percentile of an empty list is undefined")
    if not 0.0 <= q <= 1.0:
        raise PlanningTradeoffError(
            f"percentile q must be in [0, 1], got {q!r}")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _validate_row(row, where):
    if not isinstance(row, dict):
        raise PlanningTradeoffError(f"{where}: row must be an object")
    for field in _ROW_FIELDS:
        if field not in row:
            raise PlanningTradeoffError(f"{where}: missing {field!r}")
    latencies = row["decision_seconds"]
    if not isinstance(latencies, list) or not latencies:
        raise PlanningTradeoffError(
            f"{where}: decision_seconds must be a non-empty list")
    if row["decisions"] != len(latencies):
        raise PlanningTradeoffError(
            f"{where}: decisions {row['decisions']} does not match "
            f"{len(latencies)} recorded latencies")
    if any(not math.isfinite(x) or x < 0 for x in latencies):
        raise PlanningTradeoffError(
            f"{where}: latencies must be finite and non-negative")
    for field in ("score", "steps", "simulations_completed",
                  "nodes_created_total", "nodes_created_max",
                  "deadline_hits", "node_budget_hits",
                  "value_evaluations"):
        if not isinstance(row[field], int) or row[field] < 0:
            raise PlanningTradeoffError(
                f"{where}: {field} must be a non-negative int, "
                f"got {row[field]!r}")


def summarize_arm_rows(rows):
    """Recompute one arm's summary from its per-episode rows."""
    if not rows:
        raise PlanningTradeoffError("arm has no episode rows")
    for i, row in enumerate(rows):
        _validate_row(row, f"row {i}")
    latencies = [x for row in rows for x in row["decision_seconds"]]
    decisions = sum(row["decisions"] for row in rows)
    return {
        "episodes": len(rows),
        "mean_score": statistics.mean(row["score"] for row in rows),
        "mean_steps": statistics.mean(row["steps"] for row in rows),
        "decisions": decisions,
        "mean_seconds": statistics.mean(latencies),
        "p50_seconds": percentile(latencies, 0.5),
        "p95_seconds": percentile(latencies, 0.95),
        "simulations_per_decision":
            sum(row["simulations_completed"] for row in rows) / decisions,
        "nodes_per_decision":
            sum(row["nodes_created_total"] for row in rows) / decisions,
        "nodes_max": max(row["nodes_created_max"] for row in rows),
        "deadline_hit_rate":
            sum(row["deadline_hits"] for row in rows) / decisions,
        "node_budget_hit_rate":
            sum(row["node_budget_hits"] for row in rows) / decisions,
        "value_evaluations_per_decision":
            sum(row["value_evaluations"] for row in rows) / decisions,
    }


def select_under_latency_budget(summaries, p95_budget_seconds):
    """Latency-constrained action selection across measured arms.

    Among arms whose p95 move latency fits the budget (boundary
    included), select the highest mean score; ties break by lower
    p95, then arm name, so the verdict is deterministic. When no arm
    fits, nothing is selected: exceeding a stated latency budget is
    a decision for the owner, not a silent default.
    """
    if not math.isfinite(p95_budget_seconds) or p95_budget_seconds <= 0:
        raise PlanningTradeoffError(
            f"p95 budget must be positive and finite, "
            f"got {p95_budget_seconds!r}")
    eligible = sorted(
        arm for arm, summary in summaries.items()
        if summary["p95_seconds"] <= p95_budget_seconds)
    if not eligible:
        return {"p95_budget_seconds": p95_budget_seconds,
                "eligible": [], "selected": None}
    selected = min(
        eligible,
        key=lambda arm: (-summaries[arm]["mean_score"],
                         summaries[arm]["p95_seconds"], arm))
    return {"p95_budget_seconds": p95_budget_seconds,
            "eligible": eligible, "selected": selected}


def paired_difference(rows_a, rows_b):
    """Paired per-episode score difference, arm A minus arm B.

    Episodes pair by index; both arms must have played exactly the
    same indices, so a difference can never mix paired and unpaired
    episodes.
    """
    by_index_a = {row["index"]: row["score"] for row in rows_a}
    by_index_b = {row["index"]: row["score"] for row in rows_b}
    if set(by_index_a) != set(by_index_b):
        raise PlanningTradeoffError(
            "paired difference needs identical episode indices, got "
            f"{sorted(by_index_a)} and {sorted(by_index_b)}")
    diffs = [by_index_a[i] - by_index_b[i] for i in sorted(by_index_a)]
    return {
        "episodes": len(diffs),
        "mean_difference": statistics.mean(diffs),
        "ahead": sum(1 for d in diffs if d > 0),
        "tied": sum(1 for d in diffs if d == 0),
        "behind": sum(1 for d in diffs if d < 0),
        "differences": diffs,
    }


def build_tradeoff_document(arm_rows, *, config, latency_budgets_seconds,
                            paired_pairs=(), notes=(), platform=None,
                            code_commit=None, estimator=None):
    """Assemble the DA5 document from measured rows.

    Summaries, selections and paired differences are computed here,
    from the rows, never transcribed. ``config`` records the board,
    step cap, split and arm definitions the rows were measured
    under.
    """
    if not arm_rows:
        raise PlanningTradeoffError("document needs at least one arm")
    summaries = {arm: summarize_arm_rows(rows)
                 for arm, rows in arm_rows.items()}
    selections = {}
    for budget in latency_budgets_seconds:
        selections[str(budget)] = select_under_latency_budget(
            summaries, budget)
    differences = {}
    for arm_a, arm_b in paired_pairs:
        differences[f"{arm_a}_minus_{arm_b}"] = paired_difference(
            arm_rows[arm_a], arm_rows[arm_b])
    return {
        "schema_version": SCHEMA_VERSION,
        "study": STUDY_ID,
        "provenance": "measured",
        "config": config,
        "arms": arm_rows,
        "summaries": summaries,
        "selections": selections,
        "paired_differences": differences,
        "estimator": estimator,
        "platform": platform,
        "code_commit": code_commit,
        "notes": list(notes),
    }


def _require_close(stored, recomputed, where):
    if isinstance(recomputed, float):
        ok = isinstance(stored, (int, float)) and math.isclose(
            stored, recomputed, rel_tol=0.0, abs_tol=1e-12)
    else:
        ok = stored == recomputed
    if not ok:
        raise PlanningTradeoffError(
            f"{where}: stored {stored!r} does not recompute from the "
            f"rows ({recomputed!r}); the document is corrupt or "
            "tampered")


def validate_tradeoff_document(doc):
    """Reject a document whose summaries do not recompute from rows."""
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise PlanningTradeoffError(
            f"unsupported schema_version {doc.get('schema_version')!r}")
    if doc.get("study") != STUDY_ID:
        raise PlanningTradeoffError(f"unknown study {doc.get('study')!r}")
    arm_rows = doc.get("arms") or {}
    if not arm_rows:
        raise PlanningTradeoffError("document has no arms")
    summaries = {arm: summarize_arm_rows(rows)
                 for arm, rows in arm_rows.items()}
    if set(doc.get("summaries") or {}) != set(summaries):
        raise PlanningTradeoffError("summary arms do not match row arms")
    for arm, summary in summaries.items():
        stored = doc["summaries"][arm]
        if set(stored) != set(summary):
            raise PlanningTradeoffError(
                f"summaries.{arm}: fields do not match recomputation")
        for field, value in summary.items():
            _require_close(stored[field], value, f"summaries.{arm}.{field}")
    for key, selection in (doc.get("selections") or {}).items():
        recomputed = select_under_latency_budget(
            summaries, selection["p95_budget_seconds"])
        if recomputed != selection:
            raise PlanningTradeoffError(
                f"selections.{key}: stored selection does not "
                "recompute from the summaries")
    for key, stored in (doc.get("paired_differences") or {}).items():
        arm_a, _, arm_b = key.partition("_minus_")
        if arm_a not in arm_rows or arm_b not in arm_rows:
            raise PlanningTradeoffError(
                f"paired_differences.{key}: unknown arm")
        recomputed = paired_difference(arm_rows[arm_a], arm_rows[arm_b])
        if set(stored) != set(recomputed):
            raise PlanningTradeoffError(
                f"paired_differences.{key}: fields do not match")
        for field, value in recomputed.items():
            _require_close(stored[field], value,
                           f"paired_differences.{key}.{field}")
    # Every arm played the same episode indices: the comparison is
    # paired by construction, and a document that breaks that is
    # rejected rather than averaged over.
    index_sets = {arm: tuple(sorted(row["index"] for row in rows))
                  for arm, rows in arm_rows.items()}
    if len(set(index_sets.values())) != 1:
        raise PlanningTradeoffError(
            f"arms played different episode indices: {index_sets}")
    return doc
