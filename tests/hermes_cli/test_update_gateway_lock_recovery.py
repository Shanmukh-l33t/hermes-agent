"""A gateway launch must not take the update lock for an owed product tail, and a stalled
completion child must not keep the checkout locked with no progress escape (#173819).

A long-lived runtime host that claims ``.hermes-update-in-progress`` for the launch-time
completion tail owns the update marker for as long as the gateway lives: ``hermes update``
refuses until the gateway is killed, and ``gateway ensure`` refuses to start another gateway
because a live update owns the install. A completion child that stops producing output has no
bound either, so a wedged build holds the checkout lock forever.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from hermes_cli import update_completion, venv_sync

REPO = Path(__file__).resolve().parents[2]

_GATEWAY_LAUNCH = """
import os, sys, time
from pathlib import Path
for name in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD", "HERMES_DISABLE_LAZY_INSTALLS"):
    os.environ.pop(name, None)
sys.path.insert(0, sys.argv[1])
import pm
import pm.environments
from hermes_cli import _launchers, update_custody, venv_sync
root = Path(sys.argv[2])
started = Path(sys.argv[3])
pm.venv_is_current = lambda **kw: True
_launchers.resolve_store_python = lambda *_a, **_k: Path(sys.executable)
pm.environments.activation_environment = lambda root: None

def blocked(command, **kwargs):
    started.write_text("started")
    time.sleep(120)
    return 0

update_custody.run = blocked
print(repr(venv_sync.prepare_launch(root, ["gateway", "run"])), flush=True)
"""

_HOLD_UPDATE = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from hermes_cli.update_lock import UpdateLock
lock = UpdateLock(path=Path(sys.argv[3]), install_root=sys.argv[2])
assert lock.acquire()
print("held", flush=True)
time.sleep(120)
"""


def _checkout_owing_tail(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='example'\n", encoding="utf-8")
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    pending = venv_sync.completion_pending_path(root)
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text("owed\n", encoding="utf-8")
    return root, home


def _launch_gateway(root: Path, home: Path, started: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "HERMES_HOME": str(home)}
    env.pop("PYTHONPATH", None)
    child = subprocess.Popen(
        [sys.executable, "-c", _GATEWAY_LAUNCH, str(REPO), str(root), str(started)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    deadline = time.monotonic() + 30
    while child.poll() is None and not started.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if child.poll() is None:
        child.kill()
    out, err = child.communicate()
    return subprocess.CompletedProcess(child.args, child.returncode, out, err)


def test_gateway_launch_leaves_the_owed_tail_to_hermes_update(tmp_path, monkeypatch):
    """The gateway must not run the product tail (or own the update marker) at startup."""
    root, home = _checkout_owing_tail(tmp_path, monkeypatch)
    from hermes_cli.update_lock import update_marker_path

    started = tmp_path / "tail-started"
    result = _launch_gateway(root, home, started)
    assert not started.exists(), "a gateway launch ran the owed product tail and claimed the update lock"
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None", (result.stdout, result.stderr)
    assert not update_marker_path().exists(), "the gateway launch owned the update marker"


def test_gateway_launch_boots_while_a_live_update_holds_the_install(tmp_path, monkeypatch):
    """The controlled relaunch path must not deadlock on the update's own live claim."""
    root, home = _checkout_owing_tail(tmp_path, monkeypatch)
    from hermes_cli.update_lock import UpdateLock, update_marker_path

    marker = update_marker_path()
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_UPDATE, str(REPO), str(root), str(marker)],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        result = _launch_gateway(root, home, tmp_path / "tail-started")
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "None", (result.stdout, result.stderr)
        lock = UpdateLock(path=marker, install_root=root)
        assert lock.acquire() is False, "the gateway displaced the running update's lock"
        assert lock.holder is not None and lock.holder.pid == holder.pid
    finally:
        holder.kill()
        holder.wait()


def test_stalled_completion_child_is_stopped_without_output(tmp_path, monkeypatch):
    """A completion child that stops printing is stopped so its checkout lock is released."""
    root = tmp_path / "checkout"
    (root / "hermes_cli").mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    pidfile = tmp_path / "child.pid"
    script = root / "hermes_cli" / "update_completion.py"
    script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "Path(os.environ['COMPLETION_TEST_PIDFILE']).write_text(str(os.getpid()))\n"
        "time.sleep(4)\n",
        encoding="utf-8",
    )
    request = {"source": str(root), "home": str(home), "receipt": {"update_id": "u1"}}
    monkeypatch.setenv("COMPLETION_TEST_PIDFILE", str(pidfile))
    monkeypatch.setattr(update_completion, "COMPLETION_IDLE_TIMEOUT_SECONDS", 0.5)

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="no output"):
        update_completion.run_completion(request)
    assert time.monotonic() - started < 3.0, "the stalled completion ran to its own exit"

    deadline = time.monotonic() + 5
    while pidfile.is_file() and time.monotonic() < deadline:
        from hermes_cli._early_recovery import _pid_is_running

        if not _pid_is_running(int(pidfile.read_text())):
            break
        time.sleep(0.05)
    else:
        if pidfile.is_file():
            pytest.fail("the stalled completion child is still running")
