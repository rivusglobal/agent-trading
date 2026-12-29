# Contributing

## Set up

Python 3.13 on macOS or Linux. The checks run on Ubuntu for every pull request.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

## Check a change

```bash
make test       # offline test suite
make examples   # the deterministic demos
make lint       # ruff
```

Tests run offline and need no accounts or keys. A test of a numerical transform
asserts computed values, not only shapes. Backtest price data must be real
market data; synthetic data belongs in tests and clearly labelled demos.

[AGENTS.md](AGENTS.md) explains how to add a formula or a strategy.

## Pull requests

Keep a change to one topic and say what you ran and what it printed. Never
include keys, tokens, account numbers or data you may not redistribute.
Report security problems as described in [SECURITY.md](SECURITY.md), not in an issue.

## Sign off your commits

This repository is source-available under the
[PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`,
personal and non-commercial research use only). Inbound contributions are
licensed under Apache-2.0 (while the repository itself remains distributed
under [LICENSE](LICENSE)). Sign off each commit with `git commit -s` to certify
the [Developer Certificate of Origin](https://developercertificate.org/). There
is no separate contributor license agreement to sign.

## How outside changes are handled

A maintainer reads every outside change before any private test runs it. The
public checks run without secrets.
