# Contributing

Thanks for taking a look! `ragkit` is small on purpose, so contributions that keep
it readable and well-tested are very welcome.

## Development setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a PR

```bash
ruff check ragkit tests   # lint
pytest -q                 # tests (run fully offline — no API key needed)
```

The test suite must pass without an `ANTHROPIC_API_KEY`: the offline hashing
embedder keeps retrieval deterministic, and LLM calls are stubbed in tests. If you
add a feature, add a test for it.

## Guidelines

- Keep modules single-responsibility; the data flow is
  `loaders → chunking → embeddings → vectorstore → retriever → prompts → llm`.
- Prefer standard library + NumPy. New runtime dependencies need a good reason.
- Public API changes should be reflected in the README and `CHANGELOG.md`.
- Match the existing docstring style — explain *why*, not just *what*.
