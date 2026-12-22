#!/usr/bin/env python3
# MIT License. Shared helpers for the docx skill scripts.
"""Shared helpers: paragraph iteration and run-preserving text replacement."""
from __future__ import annotations

import zipfile

# A tiny .docx can inflate to gigabytes; cap expanded parts before reading.
MAX_ZIP_PARTS = 10_000
MAX_ZIP_MEMBER_BYTES = 100 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 500 * 1024 * 1024
ZIP_CHUNK_BYTES = 1024 * 1024


def check_zip_limits(zf: zipfile.ZipFile) -> None:
    """Refuse declared part count, compression, or sizes past the limits."""
    infos = zf.infolist()
    if len(infos) > MAX_ZIP_PARTS:
        raise ValueError("the package has too many parts")
    total = 0
    for info in infos:
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            # zipfile inflates bzip2/LZMA members in one step.
            raise ValueError(f"{info.filename}: unsupported compression")
        if info.file_size > MAX_ZIP_MEMBER_BYTES:
            raise ValueError(
                f"{info.filename}: the package expands past the size limit")
        total += info.file_size
        if total > MAX_ZIP_TOTAL_BYTES:
            raise ValueError(
                f"{info.filename}: the package expands past the size limit")


def check_package_limits(path: str) -> None:
    """Refuse a .docx package whose declared contents exceed the limits."""
    with zipfile.ZipFile(path) as zf:
        check_zip_limits(zf)


def iter_zip_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo,
                    limit: int = MAX_ZIP_MEMBER_BYTES):
    """Yield one member in chunks, refusing more than `limit` expanded bytes.

    Central-directory sizes can lie, so count the bytes actually inflated.
    """
    remaining = limit
    with zf.open(info) as src:
        while True:
            chunk = src.read(min(ZIP_CHUNK_BYTES, remaining + 1))
            if not chunk:
                return
            if len(chunk) > remaining:
                raise ValueError(
                    f"{info.filename}: the package expands past the size limit")
            remaining -= len(chunk)
            yield chunk


def iter_all_paragraphs(doc, include_headers_footers: bool = True):
    """Yield every paragraph in body, tables (recursively), headers, footers."""
    yield from _iter_container(doc)
    if include_headers_footers:
        for section in doc.sections:
            for part in (
                section.header, section.footer,
                section.first_page_header, section.first_page_footer,
                section.even_page_header, section.even_page_footer,
            ):
                if part is not None:
                    yield from _iter_container(part)


def _iter_container(container):
    yield from container.paragraphs
    for table in container.tables:
        yield from _iter_table(table)


def _iter_table(table):
    for row in table.rows:
        for cell in row.cells:
            yield from cell.paragraphs
            for nested in cell.tables:
                yield from _iter_table(nested)


def iter_part_roots(doc):
    """Yield the XML root of the body plus every header/footer part."""
    yield doc.element.body
    seen = set()
    for section in doc.sections:
        for part in (
            section.header, section.footer,
            section.first_page_header, section.first_page_footer,
            section.even_page_header, section.even_page_footer,
        ):
            if part is not None and id(part._element) not in seen:
                seen.add(id(part._element))
                yield part._element


def replace_in_paragraph(para, old: str, new: str) -> int:
    """Replace `old` with `new` in a paragraph, preserving run formatting.

    Strategy: first replace occurrences fully contained in a single run
    (formatting fully preserved). If the needle spans multiple runs, the
    matched runs are collapsed: the replacement inherits the formatting of
    the run where the match starts. Returns number of replacements made.
    """
    if not old or old not in para.text:
        return 0
    count = 0
    # Pass 1: within-run replacements.
    for run in para.runs:
        if old in run.text:
            count += run.text.count(old)
            run.text = run.text.replace(old, new)
    # Pass 2: cross-run occurrences.
    while old in para.text:
        runs = para.runs
        # Map paragraph text offsets to (run_index, offset_in_run).
        full = "".join(r.text for r in runs)
        start = full.find(old)
        if start < 0:
            break
        end = start + len(old)
        pos = 0
        spans = []  # (run_idx, cut_start, cut_end) portions inside the match
        for i, r in enumerate(runs):
            r_start, r_end = pos, pos + len(r.text)
            if r_end > start and r_start < end:
                spans.append((i, max(start, r_start) - r_start,
                              min(end, r_end) - r_start))
            pos = r_end
        first = True
        for i, cs, ce in spans:
            t = runs[i].text
            if first:
                runs[i].text = t[:cs] + new + t[ce:]
                first = False
            else:
                runs[i].text = t[:cs] + t[ce:]
        count += 1
    return count
