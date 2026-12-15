# Contributing to Topotrack

Thank you for helping. Please read this page before you open a pull request.

## Contributor License Agreement

Outside contributions are accepted only under the [Contributor License Agreement](CLA.md).
Add the agreement line from that page to the description of your first pull request.
Pull requests without it cannot be merged.

## License rules for dependencies

Topotrack is released under the Apache License 2.0 and must stay usable in
commercial products. For that reason:

- New dependencies must use a permissive license (Apache-2.0, MIT, BSD, ISC, PSF).
- GPL, LGPL and AGPL packages are not accepted, directly or as a transitive dependency.
- The `ultralytics` package must never appear in the dependency tree.
- Code must not be copied from GPL projects (for example PnLCalib or sn-gamestate).
  If you reimplement a published method, cite the paper.

The CI runs `tools/check_licenses.py` on a clean environment with all extras
installed. If a package has missing or unclear metadata, add it to
`tools/license_overrides.toml` with the license you checked at its source and a
short reason.

## Data rules

See [DATA.md](DATA.md). Datasets are never committed to the repository.
Research-only datasets may be used for evaluation, never for training weights that
are shipped with Topotrack.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

Code, comments, docs and commit messages are written in English.
