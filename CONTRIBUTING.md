# Contributing

1. `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`
2. Make your change and add a test. Physics features should come with a sanity check: a limit case,
   a conservation law, a textbook value, or a comparison against finite differences.
3. `ruff check . && ruff format . && mypy src && pytest`
4. Open a pull request. CI runs lint and type checks, tests on Python 3.10–3.12, the examples, and
   the dashboard build.

Keep the core dependencies to numpy, scipy and matplotlib. UI and web dependencies belong in the
optional extras (`[web]`, `[app]`).
