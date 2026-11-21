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


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_critical_95(df: int) -> float:
    """Return the exact two-sided 95% Student-t critical value t_{0.975, df}."""
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError("df must be a positive integer")
    if df == 1:
        return math.tan(0.475 * math.pi)
    if df == 2:
        return math.sqrt(2.0 * 0.95 * 0.95 / (1.0 - 0.95 * 0.95))
    a = 0.5 * df
    b = 0.5
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _regularized_incomplete_beta(a, b, mid) < 0.05:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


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
        half_width = student_t_critical_95(len(values) - 1) * math.sqrt(
            variance / len(values)
        )
        results[name] = {
            "mean": mean,
            "low": mean - half_width,
            "high": mean + half_width,
        }
    return results


def _scenario_from_row(row: Dict[str, Any]) -> Tuple[Tuple[Any, ...], QueueScenario]:
    """Build and validate a QueueScenario directly from a run-level row."""
    scenario_id = row.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise ValueError("row must contain a non-empty scenario_id")

    base = SCENARIOS_BY_ID.get(scenario_id)
    if "model" in row:
        model = row["model"]
    elif base is not None:
        model = base.model
    else:
        raise ValueError(f"Unknown scenario_id {scenario_id!r} requires 'model'")

    if "arrival_rate" in row:
        arrival_rate = row["arrival_rate"]
    elif base is not None:
        arrival_rate = base.arrival_rate
    else:
        raise ValueError(f"Scenario {scenario_id!r} requires 'arrival_rate'")

    if "service_rate" in row:
        service_rate = row["service_rate"]
    elif base is not None:
        service_rate = base.service_rate
    else:
        raise ValueError(f"Scenario {scenario_id!r} requires 'service_rate'")

    if "servers" in row:
        servers = row["servers"]
    elif base is not None and model == base.model:
        servers = base.servers
    else:
        servers = None

    if "capacity" in row:
        capacity = row["capacity"]
    elif base is not None and model == base.model:
        capacity = base.capacity
    else:
        capacity = None

    if isinstance(arrival_rate, bool) or isinstance(service_rate, bool):
        raise ValueError("arrival_rate and service_rate must be real numbers")
    arrival_rate_f = float(arrival_rate)
    service_rate_f = float(service_rate)

    if model in {"M/M/inf", "M/M/n/n"}:
        computed_load = arrival_rate_f / service_rate_f
    else:
        if isinstance(servers, bool) or not isinstance(servers, int) or servers <= 0:
            raise ValueError("servers must be a positive integer for finite-server models")
        computed_load = arrival_rate_f / (servers * service_rate_f)

    if "load" in row and row["load"] is not None:
        provided_load = row["load"]
        if isinstance(provided_load, bool) or not math.isfinite(float(provided_load)):
            raise ValueError("load must be positive and finite")
        if not math.isclose(float(provided_load), computed_load, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"Inconsistent load {provided_load!r} for parameters "
                f"(expected {computed_load!r})"
            )

    scenario = QueueScenario(
        scenario_id=scenario_id,
        model=model,
        arrival_rate=arrival_rate_f,
        service_rate=service_rate_f,
        servers=servers,
        capacity=capacity,
        load=computed_load,
    )
    key = (
        scenario.scenario_id,
        scenario.model,
        scenario.arrival_rate,
        scenario.service_rate,
        scenario.servers,
        scenario.capacity,
    )
    return key, scenario


def summarize_replications(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate run-level rows by actual configuration with 95% CIs and theory."""
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    scenarios_by_group: Dict[Tuple[Any, ...], QueueScenario] = {}
    for row in rows:
        key, scenario = _scenario_from_row(row)
        grouped.setdefault(key, []).append(row)
        scenarios_by_group[key] = scenario

    summary: List[Dict[str, Any]] = []
    for key, replications in grouped.items():
        scenario = scenarios_by_group[key]
        intervals = confidence_intervals(
            {
                name: [replication[name] for replication in replications]
                for name in METRIC_NAMES
            }
        )
        theoretical = theoretical_metrics(scenario)
        row: Dict[str, Any] = {
            "scenario_id": scenario.scenario_id,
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
