# MIT License. Expansion-limit regression tests for docx_read.py.
"""Refuse .docx packages that expand past the zip size limits."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tracemalloc
import zipfile
import zlib
from pathlib import Path

import pytest
from docx import Document

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import docx_read


def run_script(script: str, *args) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True, env=env, check=False)


def make_png(path: Path) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 2 for _ in range(2))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def expandable_zip(path: Path, member: str, mb: int,
                   compress_type: int = zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(path, "w", compress_type) as zf, \
            zf.open(member, "w") as f:
        for _ in range(mb):
            f.write(b" " * 2**20)


def valid_docx_with_big_document(path: Path, mb: int) -> None:
    base = path.with_name("base.docx")
    doc = Document()
    doc.add_paragraph("placeholder")
    doc.save(base)
    with zipfile.ZipFile(base) as zin, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename == "word/document.xml":
                head, tail = zin.read(info).split(b"<w:body>", 1)
                with zout.open(info.filename, "w") as f:
                    f.write(head + b"<w:body><w:p><w:r><w:t>")
                    for _ in range(mb):
                        f.write(b" " * 2**20)
                    f.write(b"</w:t></w:r></w:p>" + tail)
            else:
                zout.writestr(info, zin.read(info.filename))


def test_normal_document_still_reads(tmp_path):
    png = tmp_path / "pic.png"
    make_png(png)
    path = tmp_path / "normal.docx"
    doc = Document()
    doc.add_paragraph("Hello normal document")
    doc.add_picture(str(png))
    doc.save(path)

    proc = run_script("docx_read.py", path, "--text")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    out = json.loads(proc.stdout.decode("utf-8"))
    assert out["body"][0] == "Hello normal document"

    proc = run_script("docx_read.py", path, "--revisions")
    assert proc.returncode == 0
    rev = json.loads(proc.stdout.decode("utf-8"))
    assert rev["has_tracked_changes"] is False

    images_dir = tmp_path / "images"
    proc = run_script("docx_read.py", path, "--images", images_dir)
    assert proc.returncode == 0
    extracted = json.loads(proc.stdout.decode("utf-8"))["images"]
    assert len(extracted) == 1
    assert Path(extracted[0]).read_bytes() == png.read_bytes()


def test_revisions_refuses_oversized_part_with_small_memory(tmp_path):
    path = tmp_path / "big.docx"
    expandable_zip(path, "word/document.xml", 300)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="expands past the size limit"):
            docx_read.detect_revisions(str(path))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 32 * 2**20


def test_images_refuses_oversized_part(tmp_path):
    path = tmp_path / "big-image.docx"
    expandable_zip(path, "word/media/image1.png", 101)
    outdir = tmp_path / "images"
    with pytest.raises(ValueError, match="word/media/image1.png"):
        docx_read.extract_images(str(path), str(outdir))
    assert not list(outdir.iterdir())


def test_revisions_finds_marker_across_chunk_boundary(tmp_path):
    path = tmp_path / "boundary.docx"
    marker = b"<w:ins "
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf, \
            zf.open("word/document.xml", "w") as f:
        f.write(b" " * (2**20 - len(marker) + 1))
        f.write(marker)
    assert docx_read.detect_revisions(str(path))["insertions"] is True


def test_refuses_package_total_expansion(tmp_path, monkeypatch):
    import docx_common

    path = tmp_path / "total.docx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("word/a.xml", "word/b.xml"):
            with zf.open(name, "w") as f:
                f.write(b" " * 2**20)
    monkeypatch.setattr(docx_common, "MAX_ZIP_TOTAL_BYTES", 2**20)
    with pytest.raises(ValueError, match="word/b.xml"):
        docx_read.detect_revisions(str(path))


def test_rejects_unsupported_compression(tmp_path):
    path = tmp_path / "bzip2.docx"
    expandable_zip(path, "word/document.xml", 1, zipfile.ZIP_BZIP2)
    with pytest.raises(ValueError, match="unsupported compression"):
        docx_read.detect_revisions(str(path))


def test_python_docx_callers_refuse_oversized_package(tmp_path):
    path = tmp_path / "big-valid.docx"
    valid_docx_with_big_document(path, 101)

    proc = run_script("docx_read.py", path, "--text")
    assert proc.returncode != 0
    assert "expands past the size limit" in proc.stderr.decode(
        "utf-8", "replace")

    proc = run_script("docx_validate.py", path)
    assert proc.returncode != 0
    report = json.loads(proc.stdout.decode("utf-8"))
    assert report["ok"] is False
    assert any(i["code"] == "package-limit" for i in report["issues"])
