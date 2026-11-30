# BkSys - BkiTevSim Simulation Framework

**BkiTevSim - System Performance Evaluation Simulation for Course CO3007**

---

## Overview

BkitEvsim is a simulation framework designed for system performance evaluation and simulation. Built for HCMC University of Technology (VNU-HCM) Course CO3007, this framework provides both synchronous and coroutine-based simulation capabilities with multiple dispatcher options.

### Build Targets
```bash
# Run all sample apps
make samples

# Run unit tests
make test

# Run the unified 26-scenario queueing experiment matrix (warm-up + drain + CSV)
make queueing-experiment

# Run coroutine network simulation
make scenario-coroutine

# Run distributed sequential dispatcher app
make app-distributed

# Run simple synchronous app (no asyncio)
make app-synchronous
```

### Individual Example & Simulation Commands
```bash
# Network simulation (coroutine-based)
python -m scenarios.coroutine_network_sim

# Distributed sequential dispatcher (coroutine)
python -m apps.distributed_sequential_app

# Synchronous sequential dispatcher (sync)
python -m apps.synchronous_sequential_app

# Single-server finite-horizon models (M/M/1, M/M/1/K, M/M/infinity)
python -m scenarios.singleserver.cli --model mm1 --lambda-rate 0.6 --mu 1.0 --end-time 20 --seed 42
python -m scenarios.singleserver.cli --model mm1k --lambda-rate 1.2 --mu 1.0 --k 5 --end-time 20 --seed 42 --trace

# Multi-server models (M/M/c, M/M/c/K, M/M/n/n)
python -m scenarios.multiserver_sim mmc --arrival-rate 1.2 --service-rate 1.0 --servers 2 --horizon 1000 --seed 42
python -m scenarios.multiserver_sim mmck --arrival-rate 2.4 --service-rate 1.0 --servers 2 --capacity 4 --horizon 1000 --seed 42

# Unified 26-scenario Phase 2 experiment runner (primary benchmark: warm-up=1000, observation=10000, drain, CSV output)
python -m scenarios.queueing_experiment --scenario S02 --scenario S15 --replications 2 --warmup 100 --observation 1000 --seed 261000 --output results/pilot.csv
python -m scenarios.queueing_experiment --replications 10 --adaptive-target 0.10 --max-replications 30 --warmup 1000 --observation 10000 --seed 261000 --output results/phase2_runs.csv

# Generate Phase 2 figures (R1-R8, Welch bias plot) and summary bundle (requires matplotlib)
python -m scenarios.phase2_report_artifacts --runs-csv results/phase2_runs.csv --fig-dir Spe-Ass-Spec-CC001/graphics

# Two-stage open tandem M/M/1 -> M/M/1 queueing network (Jackson/Burke comparison)
python -m scenarios.tandem_queue_network --arrival-rate 0.6 --mu1 1.0 --mu2 1.2 --replications 10

# Async request/ACK scheduler demo and 6-model queue-integrated async fixture
python -m scenarios.async_task_demo --trace
python -m scenarios.queue_async_demo --model mmck

# Run full unittest suite
python -m unittest discover -s tests -p "test_*.py" -v
```

### Project Structure
- `bkitevsim/core/` — Core DES primitives (`Event`, `BkSysLogicalProcess`, `BkSysCoEventLoop`, `BkSysCoLogicalProcess`, `Simulation`)
- `bkitevsim/queues/` — Timestamp-ordered `LadderQueue` and `PriorityQueue`
- `bkitevsim/dispatchers/` — `SequentialEventDispatcher` and `DistributedEventDispatcher`
- `bkitevsim/models/` — Shared `QueueingLogicalProcess`, single-server (`MM1Queue`, `MM1KQueue`, `MMInfQueue`), multi-server (`MMcQueue`, `MMcKQueue`, `MMnnQueue`) with unified `maxServer`/`K` parameters, and arrival/service helpers (`PoissonArrivalLP`, `ExponentialServiceSampler`)
- `bkitevsim/metrics/` — `MetricsCollector`, 26-scenario matrix (`SCENARIOS`), closed-form `theoretical_metrics`, exact 95% Student-t `confidence_intervals`, and `summarize_replications`
- `bkitevsim/coordination/` — `AsyncTaskScheduler` (request-ID `Future` / `TaskGroup` / `as_completed` coordination) and `QueueServiceLP` (coroutine service adapter for all six queue models)
- `scenarios/` — Primary Phase 2 runners (`queueing_experiment.py`, `phase2_report_artifacts.py`, `tandem_queue_network.py`, `queue_async_demo.py`, `async_task_demo.py`) plus module-level CLI demos (`singleserver/`, `multiserver_sim.py`, `coroutine_network_sim.py`)
- `apps/` — Framework sample applications
- `tests/` — Unit and simulation invariant tests

## Usage Examples

### Creating a Synchronous LP
```python
from bkitevsim.core import Event, BkSysLogicalProcess, BkSysLogicalProcessState

class MyLP(BkSysLogicalProcess):
    def initialize(self):
        event = Event(timestamp=0.0, sender_id=self.lp_id, 
                     receiver_id=self.lp_id, event_type="COMPUTE", payload={"step": 0})
        self.send_event(event)
    
    def handle_event(self, event):
        self.local_virt_time = event.timestamp
        # Process event...
```

### Creating a Coroutine LP
```python
from bkitevsim.core import Event, BkSysCoLogicalProcess, BkSysLogicalProcessState

class MyCoLP(BkSysCoLogicalProcess):
    async def coroutine_run(self):
        event = Event(timestamp=0.0, sender_id=self.lp_id, 
                     receiver_id=self.lp_id, event_type="START", payload={})
        self.send_event(event)
        
        while self._event_loop and self._event_loop.current_time < self._event_loop.end_time:
            event = await self.wait_for("COMPUTE")
            # Process event...
            await self.advance_time(0.1)
```

## License

This project is licensed under the terms specified in [LICENSE](LICENSE) - educational use only for course CO3007 at HCMC University of Technology.

---

**Copyright (C) 2026 pdnguyen of HCMC University of Technology VNU-HCM**

*BkitEvsim - System Performance Evaluation Simulation for Course CO3007*