.PHONY: install lint test demo clean

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check ragkit tests

test:
	pytest -q

demo:
	python examples/quickstart.py "What problem does RAG solve?"

clean:
	rm -rf .pytest_cache .ruff_cache *.egg-info build dist .ragstore *.npz
	find . -type d -name __pycache__ -exec rm -rf {} +
