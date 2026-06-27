.PHONY: help install install-all test lint data train evaluate analyze demo serve report slides autopilot grade docker clean

PY ?= python

help:
	@echo "Financial News Sentiment + Market Correlation (finsent) — common targets:"
	@echo "  install      core deps + package (no torch)"
	@echo "  install-all  package with [all] extras (ml+market+api+report)"
	@echo "  test         run the offline pytest suite"
	@echo "  data         prefetch/sanity-check (classifier + corpus + synthetic)"
	@echo "  train        fine-tune the FinBERT classifier (needs a GPU + network)"
	@echo "  evaluate     Accuracy/Macro-F1/ECE vs baselines + correlation (--fast = offline)"
	@echo "  analyze      run the agent on a synthetic news batch (--control = beta=0)"
	@echo "  demo         run the agent + print decisions + correlation"
	@echo "  serve        run the FastAPI server + Gradio dashboard"
	@echo "  autopilot    one-button: train->eval->analysis->report+slides+grade+bundle"
	@echo "  grade        rubric completeness self-check"

install:
	$(PY) -m pip install -e .

install-all:
	$(PY) -m pip install -e ".[all]"

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests

data:
	finsent data

train:
	finsent train-classifier

evaluate:
	finsent evaluate --fast

analyze:
	finsent analyze --fast

demo:
	finsent demo-agent --fast

serve:
	finsent serve --ui

report:
	finsent generate-report

slides:
	finsent generate-slides

autopilot:
	finsent autopilot

grade:
	finsent grade

docker:
	docker build -t finsent:latest .

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
