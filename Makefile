# Copyright (C) 2026 pdnguyen of HCMC University of Technology VNU-HCM
#
# BKsyspeEvsim release
# Source Code License Grant: The authors hereby grant to Licensee
# personal permission to use and modify the Licensed Source Code
# for the sole purpose of studying while attending the course CO3007.
#
# Makefile for BkSys - BkiTevSim Simulation Framework
#

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

.PHONY: install samples test test-verbose queueing-experiment tandem-network phase2-artifacts scenario-coroutine app-distributed app-synchronous run-apps clean help

# Default target
help:
	@echo "BkSys - BkiTevSim Simulation Framework"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "  samples             - Run all sample apps"
	@echo "  test                - Run the complete unittest suite"
	@echo "  queueing-experiment - Run the 26-scenario queueing experiment matrix"
	@echo "  tandem-network      - Run the two-stage tandem M/M/1 -> M/M/1 network"
	@echo "  phase2-artifacts    - Run 26 scenarios (adaptive CI), Welch check, and R1-R8 plots"
	@echo "  scenario-coroutine  - Run coroutine network simulation scenario"
	@echo "  app-distributed     - Run distributed sequential dispatcher app"
	@echo "  app-synchronous     - Run simple synchronous app (no asyncio)"
	@echo "  run-apps            - Run a specific app (EXAMPLE=module_name)"
	@echo "  clean               - Clean build artifacts"


# Run samples
samples: scenario-coroutine app-distributed app-synchronous

test test-verbose:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

queueing-experiment:
	$(PYTHON) -m scenarios.queueing_experiment $(ARGS)

tandem-network:
	$(PYTHON) -m scenarios.tandem_queue_network $(ARGS)

phase2-artifacts:
	$(PYTHON) -m scenarios.phase2_report_artifacts $(ARGS)

# Run coroutine event loop example (network simulation)
scenario-coroutine:
	@echo "Running coroutine network simulation example..."
	timeout 10 $(PYTHON) -m scenarios.coroutine_network_sim || true

# Run distributed sequential dispatcher app
app-distributed:
	@echo "Running distributed sequential dispatcher app..."
	timeout 30 $(PYTHON) -m apps.distributed_sequential_app || true

# Run simple synchronous app (no asyncio)
app-synchronous:
	@echo "Running simple synchronous app..."
	timeout 10 $(PYTHON) -m apps.synchronous_sequential_app || true

# Run a specific example by module name (e.g., make run-apps EXAMPLE=coroutine_network_sim)
run-apps:
	@if [ -z "$(EXAMPLE)" ]; then \
		echo "Usage: make run-apps EXAMPLE=<module_name>"; \
		echo "Available apps: scenarios.queueing_experiment, scenarios.tandem_queue_network, scenarios.queue_async_demo, scenarios.async_task_demo, scenarios.phase2_report_artifacts, scenarios.coroutine_network_sim, scenarios.singleserver.cli, scenarios.multiserver_sim, apps.distributed_sequential_app, apps.synchronous_sequential_app"; \
		exit 1; \
	fi
	@echo "Running example: $(EXAMPLE)..."
	$(PYTHON) -m $(EXAMPLE)


# Clean build artifacts
clean:
	rm -rf .pytest_cache/
	rm -rf __pycache__/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
