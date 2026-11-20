"""Scenario matrix, analytical queueing references, and statistical summaries.

Implements the 26-scenario experimental matrix (Table 8.1), closed-form
steady-state reference metrics, two-sided 95% Student-t confidence intervals,
and Little's-law consistency diagnostics from the CO3007 Phase 1 specification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple


METRIC_NAMES: Tuple[str, ...] = (
    "Lq",
    "L",
    "Wq",
    "W",
    "X",
    "U",
    "Pblock",
    "lambda_eff",
    "mean_busy_servers",
)


@dataclass(frozen=True)
class QueueScenario:
    """One scenario entry from the 26-scenario queueing design matrix."""

    scenario_id: str
    model: str
    arrival_rate: float
    service_rate: float
    servers: Optional[int]
    capacity: Optional[int]
    load: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.arrival_rate)
            or not math.isfinite(self.service_rate)
            or not math.isfinite(self.load)
            or self.arrival_rate <= 0
            or self.service_rate <= 0
            or self.load <= 0
        ):
            raise ValueError("rates and load must be positive and finite")
        if self.servers is not None and (
            isinstance(self.servers, bool)
            or not isinstance(self.servers, int)
            or self.servers <= 0
        ):
            raise ValueError("servers must be a positive integer or None")
        if self.capacity is not None and (
            isinstance(self.capacity, bool)
            or not isinstance(self.capacity, int)
            or self.servers is None
            or self.capacity < self.servers
        ):
            raise ValueError("finite capacity must be at least the finite server count")
        if self.model in {"M/M/1", "M/M/c"}:
            if self.servers is None or self.capacity is not None:
                raise ValueError(
                    f"{self.model} requires finite servers and infinite capacity"
                )
            if self.model == "M/M/1" and self.servers != 1:
                raise ValueError("M/M/1 requires exactly one server")
            if self.arrival_rate >= self.servers * self.service_rate:
                raise ValueError(f"{self.model} requires offered load below one")
        elif self.model == "M/M/1/K":
            if self.servers != 1 or self.capacity is None:
                raise ValueError("M/M/1/K requires one server and finite capacity")
        elif self.model == "M/M/c/K":
            if self.servers is None or self.capacity is None:
                raise ValueError("M/M/c/K requires finite servers and capacity")
        elif self.model == "M/M/n/n":
            if self.servers is None or self.capacity != self.servers:
                raise ValueError("M/M/n/n requires capacity equal to server count")
        elif self.model == "M/M/inf":
            if self.servers is not None or self.capacity is not None:
                raise ValueError("M/M/inf requires unlimited servers and capacity")
        else:
            raise ValueError(f"Unknown queue model: {self.model}")


def _scenario(
    index: int,
    model: str,
    arrival_rate: float,
    servers: Optional[int],
    capacity: Optional[int],
    service_rate: float = 1.0,
) -> QueueScenario:
    if model in {"M/M/inf", "M/M/n/n"}:
        load = arrival_rate / service_rate
    else:
        assert servers is not None
        load = arrival_rate / (servers * service_rate)
    return QueueScenario(
        f"S{index:02d}",
        model,
        arrival_rate,
        service_rate,
        servers,
        capacity,
        load,
    )


def _build_scenarios() -> Tuple[QueueScenario, ...]:
    scenarios: List[QueueScenario] = [
        _scenario(i, "M/M/1", rate, 1, None)
        for i, rate in enumerate((0.3, 0.6, 0.9), start=1)
    ]
    for capacity in (5, 20):
        for load in (0.6, 1.2):
            scenarios.append(
                _scenario(len(scenarios) + 1, "M/M/1/K", load, 1, capacity)
            )
    for rate in (0.5, 2.0, 4.0):
        scenarios.append(_scenario(len(scenarios) + 1, "M/M/inf", rate, None, None))
    for servers in (2, 4):
        for traffic in (1.0, 3.0):
            scenarios.append(
                _scenario(len(scenarios) + 1, "M/M/n/n", traffic, servers, servers)
            )
    for servers in (2, 4):
        for load in (0.6, 0.9):
            scenarios.append(
                _scenario(len(scenarios) + 1, "M/M/c", load * servers, servers, None)
            )
    for servers in (2, 4):
        for buffer_size in (2, 10):
            for load in (0.6, 1.2):
                scenarios.append(
                    _scenario(
                        len(scenarios) + 1,
                        "M/M/c/K",
                        load * servers,
                        servers,
                        servers + buffer_size,
                    )
                )
    return tuple(scenarios)


SCENARIOS: Tuple[QueueScenario, ...] = _build_scenarios()
SCENARIOS_BY_ID: Dict[str, QueueScenario] = {
    scenario.scenario_id: scenario for scenario in SCENARIOS
}


def theoretical_metrics(scenario: QueueScenario) -> Dict[str, Optional[float]]:
    """Return closed-form steady-state reference metrics for the six M/M models."""
    lam = scenario.arrival_rate
    mu = scenario.service_rate
    servers = scenario.servers
    capacity = scenario.capacity

    if scenario.model == "M/M/inf":
        return {
            "Lq": 0.0,
            "L": lam / mu,
            "Wq": 0.0,
            "W": 1.0 / mu,
            "X": lam,
            "U": None,
            "Pblock": 0.0,
            "lambda_eff": lam,
            "mean_busy_servers": lam / mu,
        }

    if scenario.model in {"M/M/1", "M/M/c"}:
        assert servers is not None
        load = lam / (servers * mu)
        if scenario.model == "M/M/1":
            lq = load * load / (1.0 - load)
            wait = lq / lam
        else:
            offered = lam / mu
            terms = [offered**n / math.factorial(n) for n in range(servers)]
            tail = offered**servers / (math.factorial(servers) * (1.0 - load))
            p_wait = tail / (sum(terms) + tail)
            lq = p_wait * load / (1.0 - load)
            wait = lq / lam
        response = wait + 1.0 / mu
        return {
            "Lq": lq,
            "L": lam * response,
            "Wq": wait,
            "W": response,
            "X": lam,
            "U": load,
            "Pblock": 0.0,
            "lambda_eff": lam,
            "mean_busy_servers": lam / mu,
        }

    assert servers is not None and capacity is not None
    weights = [1.0]
    for n in range(1, capacity + 1):
        departure_rate = min(n, servers) * mu
        weights.append(weights[-1] * lam / departure_rate)
    normalizer = sum(weights)
    probabilities = [weight / normalizer for weight in weights]
    p_block = probabilities[capacity]
    mean_system = sum(n * probabilities[n] for n in range(capacity + 1))
    mean_busy = sum(min(n, servers) * probabilities[n] for n in range(capacity + 1))
    mean_queue = mean_system - mean_busy
    effective_rate = lam * (1.0 - p_block)
    wait = mean_queue / effective_rate if effective_rate else None
    response = mean_system / effective_rate if effective_rate else None
    return {
        "Lq": mean_queue,
        "L": mean_system,
        "Wq": wait,
        "W": response,
        "X": effective_rate,
        "U": mean_busy / servers,
        "Pblock": p_block,
        "lambda_eff": effective_rate,
        "mean_busy_servers": mean_busy,
    }


def _relative_gap(observed: float, reference: Optional[float]) -> Optional[float]:
    if reference is None:
        return None
    scale = max(abs(observed), abs(reference))
    return abs(observed - reference) / scale if scale else 0.0


def little_law_gaps(metrics: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Compute relative Little's-law gaps for L vs lambda_eff*W and Lq vs lambda_eff*Wq."""
    effective_rate = metrics.get("lambda_eff")
    mean_system = metrics.get("L")
    mean_queue = metrics.get("Lq")
    mean_response = metrics.get("W")
    mean_wait = metrics.get("Wq")
    return {
        "little_law_L_gap": (
            _relative_gap(mean_system, effective_rate * mean_response)
            if effective_rate is not None
            and mean_system is not None
            and mean_response is not None
            else None
        ),
        "little_law_Lq_gap": (
            _relative_gap(mean_queue, effective_rate * mean_wait)
            if effective_rate is not None
            and mean_queue is not None
            and mean_wait is not None
            else None
        ),
    }


_T_CRITICAL_95: Dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def confidence_intervals(
    values_by_metric: Dict[str, Iterable[Optional[float]]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute replication means and two-sided 95% Student-t intervals."""
    results: Dict[str, Dict[str, Optional[float]]] = {}
    for name, source in values_by_metric.items():
        values = [value for value in source if value is not None]
        if not values:
            results[name] = {"mean": None, "low": None, "high": None}
            continue
        mean = sum(values) / len(values)
        if len(values) < 2:
            results[name] = {"mean": mean, "low": None, "high": None}
            continue
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        half_width = _T_CRITICAL_95.get(len(values) - 1, 1.96) * math.sqrt(
            variance / len(values)
        )
        results[name] = {
            "mean": mean,
            "low": mean - half_width,
            "high": mean + half_width,
        }
    return results


def summarize_replications(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate run-level rows by scenario with 95% CIs and analytical references."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["scenario_id"], []).append(row)

    summary: List[Dict[str, Any]] = []
    for scenario_id, replications in grouped.items():
        scenario = SCENARIOS_BY_ID[scenario_id]
        intervals = confidence_intervals(
            {
                name: [replication[name] for replication in replications]
                for name in METRIC_NAMES
            }
        )
        theoretical = theoretical_metrics(scenario)
        row: Dict[str, Any] = {
            "scenario_id": scenario_id,
            "model": scenario.model,
            "replications": len(replications),
            "arrival_rate": scenario.arrival_rate,
            "service_rate": scenario.service_rate,
            "servers": scenario.servers,
            "capacity": scenario.capacity,
            "load": scenario.load,
        }
        for metric, interval in intervals.items():
            estimate = interval["mean"]
            low, high = interval["low"], interval["high"]
            reference = theoretical[metric]
            row[f"{metric}_mean"] = estimate
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
            row[f"{metric}_theory"] = reference
            row[f"{metric}_theory_in_95_ci"] = (
                low <= reference <= high
                if reference is not None and low is not None and high is not None
                else None
            )
            row[f"{metric}_relative_error_percent"] = (
                abs(estimate - reference) / abs(reference) * 100.0
                if estimate is not None and reference not in (None, 0)
                else None
            )
            row[f"{metric}_absolute_error"] = (
                abs(estimate - reference)
                if estimate is not None and reference is not None
                else None
            )
            half_width = (
                (high - low) / 2.0 if low is not None and high is not None else None
            )
            row[f"{metric}_ci_half_width"] = half_width
            row[f"{metric}_relative_ci_half_width_percent"] = (
                half_width / abs(estimate) * 100.0
                if half_width is not None and estimate not in (None, 0)
                else None
            )
        for diagnostic in ("little_law_L_gap", "little_law_Lq_gap"):
            values = [
                replication[diagnostic]
                for replication in replications
                if replication.get(diagnostic) is not None
            ]
            row[f"{diagnostic}_mean"] = sum(values) / len(values) if values else None
        summary.append(row)
    return summary
