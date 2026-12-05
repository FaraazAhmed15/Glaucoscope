.PHONY: setup gpu-check test lint format
setup:
	pip install -r requirements.txt -r requirements-dev.txt
gpu-check:
	python scripts/check_gpu.py
test:
	pytest -q -m "not gpu"
lint:
	ruff check . && mypy src
format:
	ruff format .
