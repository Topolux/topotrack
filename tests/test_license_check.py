import importlib.util
import sys
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_licenses", ROOT / "tools/check_licenses.py")
check_licenses = importlib.util.module_from_spec(spec)
sys.modules["check_licenses"] = check_licenses
spec.loader.exec_module(check_licenses)


class FakeDist:
    def __init__(self, **fields):
        self.metadata = Message()
        for key, value in fields.items():
            if isinstance(value, list):
                for v in value:
                    self.metadata[key.replace("_", "-")] = v
            else:
                self.metadata[key.replace("_", "-")] = value


@pytest.mark.parametrize(
    "expr, ok",
    [
        ("MIT", True),
        ("Apache-2.0 OR GPL-3.0", True),
        ("GPL-3.0-or-later", False),
        ("AGPL-3.0", False),
        ("BSD-3-Clause AND LGPL-2.1", False),
        ("Apache-2.0 WITH LLVM-exception AND MIT", True),
        ("(MIT OR Apache-2.0) AND BSD-3-Clause", True),
        ("UNKNOWN", False),
    ],
)
def test_expression_allowed(expr, ok):
    assert check_licenses.expression_allowed(expr, check_licenses.ALLOWED) is ok


def test_detect_prefers_license_expression():
    dist = FakeDist(License_Expression="MIT", License="GPL")
    assert check_licenses.detect_license(dist) == ("MIT", "License-Expression")


def test_detect_from_classifiers():
    dist = FakeDist(
        Classifier=[
            "License :: OSI Approved :: BSD License",
            "Programming Language :: Python",
        ]
    )
    assert check_licenses.detect_license(dist) == ("BSD-3-Clause", "classifier")


def test_detect_free_text():
    assert check_licenses.detect_license(FakeDist(License="Apache 2.0"))[0] == "Apache-2.0"
    assert check_licenses.detect_license(FakeDist())[0] == "UNKNOWN"


def test_copyleft_pattern():
    assert check_licenses.COPYLEFT.search("GNU General Public License v3")
    assert check_licenses.COPYLEFT.search("LGPL-2.1")
    assert not check_licenses.COPYLEFT.search("MIT")


def test_ultralytics_is_denied():
    assert "ultralytics" in check_licenses.DENIED_PACKAGES


def test_overrides_file_is_valid():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "tools/license_overrides.toml").read_text())
    for entry in data["package"].values():
        assert entry["license"] and entry["reason"]
        assert not check_licenses.COPYLEFT.search(entry["license"])
