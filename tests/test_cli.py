import subprocess
import sys

import pytest

from topotrack import __version__
from topotrack.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_module_entry_point():
    out = subprocess.run(
        [sys.executable, "-m", "topotrack", "--version"], capture_output=True, text=True, check=True
    )
    assert __version__ in out.stdout
