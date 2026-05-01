.PHONY: setup data train eval test lint format clean all

PY ?= python
CONFIG ?= configs/default.yaml

setup:
	./setup.sh

data:
	$(PY) scripts/download_data.py --config $(CONFIG)

train:
	$(PY) scripts/train.py --config $(CONFIG)

eval:
	$(PY) scripts/evaluate.py --config $(CONFIG)

test:
	$(PY) -m pytest tests/ -v

lint:
	$(PY) -m ruff check src/ scripts/ tests/

format:
	$(PY) -m ruff format src/ scripts/ tests/

clean:
	rm -rf results/checkpoints/*.pkl results/metrics/*.csv results/metrics/*.json results/plots/*.png results/logs/*.log

all: data train eval
