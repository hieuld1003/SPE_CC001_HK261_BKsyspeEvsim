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

# Async request/ACK scheduler demo (simulation-time deadlines)
python -m scenarios.async_task_demo --trace

# Run full unittest suite
python -m unittest discover -s tests -p "test_*.py" -v
```

### Project Structure
- `bkitevsim/core/` — Core DES primitives (`Event`, `BkSysLogicalProcess`, `BkSysCoEventLoop`, `BkSysCoLogicalProcess`, `Simulation`)
- `bkitevsim/queues/` — Timestamp-ordered `LadderQueue` and `PriorityQueue`
- `bkitevsim/dispatchers/` — `SequentialEventDispatcher` and `DistributedEventDispatcher`
- `bkitevsim/models/` — Shared `QueueingLogicalProcess`, single-server (`MM1`, `MM1K`, `MMInfinity`), multi-server (`MMcQueue`, `MMcKQueue`, `MMnnQueue`), and arrival/service helpers (`PoissonArrivalLP`, `ExponentialServiceSampler`)
- `bkitevsim/metrics/` — `MetricsCollector` (time-weighted occupancy/utilization and cohort delay tracking over `[observation_start, observation_end)`)
- `bkitevsim/coordination/` — `AsyncTaskScheduler` (request-ID `Future` / `TaskGroup` / `as_completed` coordination)
- `scenarios/` — Simulation scenarios and CLIs (`singleserver/`, `multiserver_sim.py`, `async_task_demo.py`, `coroutine_network_sim.py`)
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