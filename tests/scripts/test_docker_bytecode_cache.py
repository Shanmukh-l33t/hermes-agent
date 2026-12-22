"""The Docker image must let the launcher's bytecode cache warm (#174359).

The image used to export ``PYTHONDONTWRITEBYTECODE=1`` while the minted POSIX
launcher points ``PYTHONPYCACHEPREFIX`` at ``$HOME/.cache/hermes-pycache``, so
every short-lived ``hermes`` CLI process recompiled its whole import closure
from source. Rebuild the image's bytecode environment from the Dockerfile's
ENV lines and run a minted launcher with it.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build.launchers import posix_launcher

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
_BYTECODE_ENV = ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "XDG_CACHE_HOME")


def _image_bytecode_env() -> dict[str, str]:
    """The bytecode-related ENV assignments the Dockerfile puts in the image."""
    env: dict[str, str] = {}
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ENV "):
            continue
        for assignment in shlex.split(line[len("ENV "):]):
            key, sep, value = assignment.partition("=")
            if sep and key in _BYTECODE_ENV:
                env[key] = value
    return env


@pytest.mark.platforms("posix")
def test_image_bytecode_env_lets_the_launcher_warm_its_cache(tmp_path):
    payload = tmp_path / "payload"
    repo = payload / "hermes-agent"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "mod.py").write_text("def main():\n    print('ok')\n    return 0\n", encoding="utf-8")
    (payload / "venv" / "lib" / "site-packages").mkdir(parents=True)
    launcher = payload / "bin" / "hermes"
    launcher.parent.mkdir()
    launcher.write_text(
        posix_launcher("hermes", "pkg.mod:main", python=sys.executable,
                       repo="hermes-agent", site="venv/lib/site-packages", target="linux-x64"),
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": os.environ["PATH"], **_image_bytecode_env()}
    result = subprocess.run([str(launcher)], env=env, capture_output=True, text=True,
                            timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    cache = home / ".cache" / "hermes-pycache"
    assert list(cache.rglob("*.pyc")), (
        f"image bytecode env {_image_bytecode_env()!r} wrote no .pyc under the launcher's "
        f"{cache}; every CLI call recompiles its import closure from source"
    )
    assert not list(repo.rglob("__pycache__")), "bytecode must not be written into the install tree"
