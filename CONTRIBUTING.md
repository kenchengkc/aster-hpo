# Contributing to Aster

Use Python 3.11+ in a virtual environment. From the repository root, run
the same checks as [CI](.github/workflows/ci.yml).

```bash
python -m pip install -e '.[dev,benchmark]'
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

See the [native tests](.github/workflows/native.yml) for C++ changes and
the [CUDA guide](docs/CUDA_WORKFLOW.md) for GPU setup.

## Pull requests

Open an issue before a large API change. Small fixes and regression tests
can go directly to a pull request. Describe the problem, test the new
behavior and update any affected examples or documentation. Keep unrelated
changes separate and preserve backward compatibility where practical.

The [roadmap](ROADMAP.md) lists open research and engineering questions.

## Research results

Separate search from audit data. State assumptions, identify heuristic
methods, and report cases where they fail. Compare methods on matched
budgets and multiple seeds. Include the command, revision, hardware, thread
settings, seeds, dependencies and raw results. Follow the
[reproduction guide](docs/BENCHMARKING.md). Keep credentials and private
financial data out of the repository.

## Licensing

The maintainer reviews API and research changes. Submit only material you
have the right to share under the [MIT License](LICENSE). By submitting,
you agree to distribution under those terms. No contributor license
agreement is required.
