"""Every cache cleanup the gateway housekeeping loop iterates accepts the loop's call shape.

The loop calls each entry as ``fn(max_age_hours=24)``; a cleanup renamed to another kwarg
raised ``TypeError`` inside housekeeping on every tick (the terminal temp sweep did, once).
"""
import inspect
import os
import time


def test_every_housekeeping_cache_cleanup_accepts_max_age_hours(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from terminal_backends.local import cleanup_terminal_temp_cache
    from bots.dm_delivery import cleanup_bot_dm_cache
    from bots.relay import cleanup_bot_relay_artifacts
    from tools.results import cleanup_spillover_cache
    from tools.code_execution_tool import cleanup_exec_cache
    from tools.web_result_cache import cleanup_web_cache
    from gateway.platforms.base import (
        cleanup_audio_cache, cleanup_document_cache, cleanup_image_cache,
        cleanup_screenshot_cache, cleanup_video_cache,
    )
    cleanups = (cleanup_image_cache, cleanup_document_cache, cleanup_audio_cache, cleanup_video_cache,
                cleanup_screenshot_cache, cleanup_spillover_cache, cleanup_exec_cache, cleanup_web_cache,
                cleanup_terminal_temp_cache, cleanup_bot_dm_cache, cleanup_bot_relay_artifacts)
    for fn in cleanups:
        inspect.signature(fn).bind(max_age_hours=24)
        assert isinstance(fn(max_age_hours=24), int), fn.__name__


def test_housekeeping_reaps_stale_exec_and_web_cache_files(tmp_path, monkeypatch):
    """The gateway tick is what bounds cache/exec and cache/web: both are wired into it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.run_housekeeping_disk import housekeeping_media_caches
    from tools.code_execution_tool import EXEC_CACHE_MAX_AGE_HOURS
    from tools.web_result_cache import WEB_CACHE_MAX_AGE_HOURS

    stale_files = [tmp_path / "cache" / "exec" / "stdout-abc123.txt",
                   tmp_path / "cache" / "web" / "example.com-abc123.md"]
    fresh_files = [tmp_path / "cache" / "exec" / "stdout-def456.txt",
                   tmp_path / "cache" / "web" / "example.com-def456.md"]
    for path in stale_files + fresh_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cached", encoding="utf-8")
    old = time.time() - (max(EXEC_CACHE_MAX_AGE_HOURS, WEB_CACHE_MAX_AGE_HOURS) + 1) * 3600
    for path in stale_files:
        os.utime(path, (old, old))

    housekeeping_media_caches()

    assert not any(path.exists() for path in stale_files)
    assert all(path.exists() for path in fresh_files)
