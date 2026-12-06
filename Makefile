IMAGE ?= yubi-bond-engine
PY    ?= python3.12
VENV  ?= .venv

.PHONY: run run-local build test test-deep bench serve oos clean

run: build            ## ONE COMMAND: build container + tests + pricing run + OOS + benchmark
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

$(VENV)/ok: requirements.lock
	$(PY) -m venv $(VENV) && $(VENV)/bin/pip install -q --require-hashes --no-deps -r requirements.lock && touch $@

run-local: $(VENV)/ok  ## same routine without Docker (needs python3.11-3.13)
	PATH=$(CURDIR)/$(VENV)/bin:$$PATH PYTHONPATH=src:tests bash scripts/run_all.sh

test: $(VENV)/ok
	PYTHONPATH=src:tests $(VENV)/bin/python -m pytest -q

test-deep: $(VENV)/ok  ## 2000 random examples per property instead of 120
	HYPOTHESIS_PROFILE=deep PYTHONPATH=src:tests $(VENV)/bin/python -m pytest -q

bench: $(VENV)/ok
	PYTHONPATH=src $(VENV)/bin/python -m bondengine bench --bonds 10000

serve: $(VENV)/ok     ## calculator UI + JSON API on http://localhost:8080
	PYTHONPATH=src $(VENV)/bin/python -m bondengine run --input data/sample --out out/run >/dev/null
	PYTHONPATH=src $(VENV)/bin/python -m bondengine serve --port 8080 --summary out/run/summary.json

oos: $(VENV)/ok       ## price a brand-new random market: make oos SEED=123
	PYTHONPATH=src $(VENV)/bin/python -m bondengine generate --out out/oos_$(SEED) --seed $(SEED)
	PYTHONPATH=src $(VENV)/bin/python -m bondengine run --input out/oos_$(SEED) --out out/oos_$(SEED)_run

clean:
	rm -rf out $(VENV) .pytest_cache .hypothesis
