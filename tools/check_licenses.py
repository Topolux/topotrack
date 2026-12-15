#!/usr/bin/env python3
"""Fail if any installed distribution has a license outside the permissive allowlist.

Run it with the interpreter of the environment to check, for example::

    python tools/check_licenses.py --overrides tools/license_overrides.toml

The license of each distribution is read, in this order, from the PEP 639
``License-Expression`` field, the ``License :: OSI Approved`` classifiers and the
short ``License`` field. Packages whose metadata is missing or unclear must be listed
in the overrides file with a license that was checked by hand at the source.

Copyleft licenses (GPL, LGPL, AGPL) and unknown licenses fail the check. Some
packages are denied by name whatever their metadata says. A package whose license
is outside the allowlist but was reviewed and accepted (for example an unmodified
MPL-2.0 dependency) must be listed in the overrides file with
``accepted_exception = true`` and a reason.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    tomllib = None  # type: ignore[assignment]

ALLOWED = {
    "Apache-2.0",
    "MIT",
    "MIT-0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "PSF-2.0",
    "Python-2.0",
    "Unlicense",
    "0BSD",
    "Zlib",
    "HPND",
    "MIT-CMU",
    "BSL-1.0",
    "CC0-1.0",
}

# Distributions that must never be installed, whatever their metadata says.
DENIED_PACKAGES = {
    "ultralytics": "AGPL-3.0 detector library; trained weights inherit AGPL terms",
    "ultralytics-thop": "part of the Ultralytics stack (AGPL-3.0)",
    "yolov5": "AGPL-3.0",
    "pnlcalib": "GPL-2.0-or-later",
}

COPYLEFT = re.compile(r"\b(A?GPL|LGPL|GNU)\b|General Public License", re.IGNORECASE)

# Trove classifier name -> SPDX identifier.
CLASSIFIERS = {
    "Apache Software License": "Apache-2.0",
    "MIT License": "MIT",
    "MIT No Attribution License (MIT-0)": "MIT-0",
    "BSD License": "BSD-3-Clause",
    "ISC License (ISCL)": "ISC",
    "Python Software Foundation License": "PSF-2.0",
    "The Unlicense (Unlicense)": "Unlicense",
    "zlib/libpng License": "Zlib",
    "Historical Permission Notice and Disclaimer (HPND)": "HPND",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
}

# Free-text License field -> SPDX identifier (case-insensitive, whole field).
FREE_TEXT = {
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "apache 2": "Apache-2.0",
    "mit": "MIT",
    "mit license": "MIT",
    "bsd": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "3-clause bsd": "BSD-3-Clause",
    "new bsd": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "isc": "ISC",
    "isc license": "ISC",
    "psf": "PSF-2.0",
    "psf-2.0": "PSF-2.0",
}

# Tooling that ships with every virtual environment and is not part of the product.
IGNORED = {"pip", "setuptools", "wheel"}


@dataclass
class Result:
    name: str
    version: str
    license: str
    source: str
    ok: bool
    reason: str = ""


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def split_expression(expr: str) -> list[list[str]]:
    """Split an SPDX expression into OR-alternatives of AND-terms (no nesting needed)."""
    expr = expr.replace("(", " ").replace(")", " ")
    alternatives = re.split(r"\s+OR\s+", expr.strip(), flags=re.IGNORECASE)
    return [
        [t.strip() for t in re.split(r"\s+AND\s+", alt, flags=re.IGNORECASE) if t.strip()]
        for alt in alternatives
    ]


def expression_allowed(expr: str, allowed: set[str]) -> bool:
    for terms in split_expression(expr):
        ids = [t.split(" WITH ")[0].strip() for t in terms]
        if ids and all(i in allowed for i in ids):
            return True
    return False


def detect_license(dist: metadata.Distribution) -> tuple[str, str]:
    meta = dist.metadata
    expr = meta.get("License-Expression")
    if expr:
        return expr.strip(), "License-Expression"
    found = []
    for classifier in meta.get_all("Classifier") or []:
        if classifier.startswith("License :: "):
            leaf = classifier.split(" :: ")[-1].strip()
            if leaf in CLASSIFIERS:
                found.append(CLASSIFIERS[leaf])
            elif leaf not in ("OSI Approved",):
                found.append(leaf)
    if found:
        # Several classifiers mean the user may pick any of them.
        return " OR ".join(dict.fromkeys(found)), "classifier"
    text = (meta.get("License") or "").strip()
    if text and "\n" not in text and len(text) < 80:
        mapped = FREE_TEXT.get(text.lower())
        return (mapped or text), "License field"
    if text:
        return text.splitlines()[0][:80], "License field (long text)"
    return "UNKNOWN", "none"


def load_overrides(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    if tomllib is None:
        raise SystemExit("Reading overrides needs Python 3.11 or newer.")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, str]] = {}
    for name, entry in data.get("package", {}).items():
        if "license" not in entry or "reason" not in entry:
            raise SystemExit(f"Override for {name!r} needs 'license' and 'reason'.")
        out[normalize(name)] = entry
    return out


def check(overrides: dict[str, dict[str, str]], extra_allowed: set[str]) -> list[Result]:
    allowed = ALLOWED | extra_allowed
    results = []
    seen = set()
    for dist in metadata.distributions():
        raw_name = dist.metadata.get("Name") or ""
        name = normalize(raw_name)
        if not name or name in seen or name in IGNORED:
            continue
        seen.add(name)
        version = dist.version or "?"
        if name in DENIED_PACKAGES:
            results.append(Result(raw_name, version, "-", "denylist", False, DENIED_PACKAGES[name]))
            continue
        accepted = False
        if name in overrides:
            lic = overrides[name]["license"]
            source = "override"
            accepted = bool(overrides[name].get("accepted_exception", False))
        else:
            lic, source = detect_license(dist)
        if accepted:
            results.append(Result(raw_name, version, lic, "reviewed exception", True))
        elif expression_allowed(lic, allowed):
            results.append(Result(raw_name, version, lic, source, True))
        elif COPYLEFT.search(lic):
            results.append(Result(raw_name, version, lic, source, False, "copyleft license"))
        else:
            results.append(
                Result(raw_name, version, lic, source, False, "license not on the allowlist")
            )
    return sorted(results, key=lambda r: r.name.lower())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overrides", type=Path, help="TOML file with checked licenses")
    parser.add_argument("--exclude", action="append", default=[], help="distribution to skip")
    parser.add_argument("--verbose", action="store_true", help="list every distribution")
    args = parser.parse_args(argv)

    overrides = load_overrides(args.overrides)
    excluded = {normalize(n) for n in args.exclude}
    results = [r for r in check(overrides, set()) if normalize(r.name) not in excluded]
    failures = [r for r in results if not r.ok]

    if args.verbose or failures:
        width = max((len(r.name) for r in results), default=10)
        for r in results:
            mark = "ok  " if r.ok else "FAIL"
            line = f"{mark} {r.name:<{width}} {r.version:<12} {r.license} [{r.source}]"
            print(line + (f"  <- {r.reason}" if r.reason else ""))
    print(f"\nChecked {len(results)} distributions, {len(failures)} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
