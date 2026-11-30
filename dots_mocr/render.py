#!/usr/bin/env python

"""Render consumable views from a dots.mocr manifest and structured page results.

This is a pure reader.  It never calls a model:

    manifest.jsonl  -> latest run + page index
    page_N.json     -> structured page result (cells / instances / text / svg)
    page_N.raw.txt  -> exact model output (fallback and debugging)

It writes per-page Markdown and combined Markdown/JSON into the selected
output directory.  The parser writes only structured artifacts (JSON, raw text,
and the layout JPG); all Markdown comes from this renderer.

The combined JSON is mode-aware:

    layout modes   [{"page_no": N, "cells": [...]}, ...]
    scene spotting [{"page_no": N, "text_instances": [...]}, ...]
    SVG            [{"page_no": N, "svg": "..."}, ...]
    text modes     [{"page_no": N, "text": "..."}, ...]

Usage:
    python -m dots_mocr.render <doc_dir> [--output-dir DIR] [--pages 0,3-5]
        [--picture-images embed|link]

Page numbers are the zero-based `page_no` values recorded in the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

import pymupdf
from PIL import Image

from dots_mocr.utils.consts import image_extensions
from dots_mocr.utils.doc_utils import fitz_doc_to_image
from dots_mocr.utils.format_transformer import layoutjson2md
from dots_mocr.utils.layout_utils import format_scene_text_to_markdown
from dots_mocr.watermarks import mark_watermarks, cleaned_cells


LAYOUT_MODES = {
    "prompt_layout_all_en",
    "prompt_grounding_ocr",
    "prompt_web_parsing",
}
LAYOUT_ONLY_MODE = "prompt_layout_only_en"
SCENE_MODE = "prompt_scene_spotting"
SVG_MODE = "prompt_image_to_svg"


def load_latest_run(doc_dir: str):
    """Return (run, pages, complete, manifest_path) for the last run in doc_dir."""
    manifest_path = os.path.join(doc_dir, "manifest.jsonl")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"{manifest_path}: not found")

    records = []
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{manifest_path}:{line_no}: malformed record: {exc}")

    run_positions = [i for i, rec in enumerate(records) if rec.get("type") == "run"]
    if not run_positions:
        raise SystemExit(f"{manifest_path}: no run header found")

    run = records[run_positions[-1]]
    pages = {}
    complete = False
    for rec in records[run_positions[-1] + 1:]:
        if rec.get("type") == "run":
            break
        if rec.get("type") == "page" and "page_no" in rec:
            pages[rec["page_no"]] = rec
        elif rec.get("type") == "run_end" and rec.get("run_id") == run.get("run_id"):
            complete = True

    return run, [pages[k] for k in sorted(pages)], complete, manifest_path


def parse_page_selection(spec: str):
    selected = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            selected.update(range(int(start), int(end) + 1))
        else:
            selected.add(int(part))
    return selected


def _read_text(path):
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{uuid.uuid4().hex}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_json(path: str, value) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def _document_stem(run: dict, doc_dir: str) -> str:
    input_path = run.get("input") or ""
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if stem:
        return stem
    return os.path.basename(os.path.normpath(doc_dir))


def render_document(
    doc_dir: str,
    output_dir: str | None = None,
    pages=None,
    picture_images: str = "embed",
):
    """Render views for the latest run.  Returns a small summary dict."""
    doc_dir = os.path.abspath(doc_dir)
    output_dir = os.path.abspath(output_dir or doc_dir)
    run, page_records, complete, manifest_path = load_latest_run(doc_dir)

    if pages is not None:
        page_records = [rec for rec in page_records if rec["page_no"] in pages]

    prompt_mode = run.get("prompt_mode")
    dpi = run.get("dpi", 200)
    describe_images = bool(run.get("describe_images", False))
    stem = _document_stem(run, doc_dir)
    input_path = run.get("input")
    input_ext = os.path.splitext(input_path or "")[1].lower()
    is_image_run = run.get("input_type") == "image" or (
        not run.get("input_type") and input_ext in image_extensions
    )

    doc = None
    source_image = None
    if prompt_mode in LAYOUT_MODES:
        if not input_path or not os.path.exists(input_path):
            raise SystemExit(
                f"layout rendering needs the source document, not found: {input_path!r}"
            )
        if is_image_run:
            try:
                source_image = Image.open(input_path)
            except OSError as exc:
                raise SystemExit(f"cannot open source image {input_path!r}: {exc}")
        else:
            doc = pymupdf.open(input_path)

    rendered = []
    skipped = []
    try:
        for rec in page_records:
            page_no = rec["page_no"]
            status = rec.get("status")
            artifacts = rec.get("artifacts") or {}
            json_path = artifacts.get("json")
            cleaned_json_path = artifacts.get("cleaned_json")
            raw_path = artifacts.get("raw")

            if status != "ok":
                skipped.append((page_no, status or "unknown"))
                continue
            if not json_path or not os.path.exists(json_path):
                skipped.append((page_no, "missing structured JSON"))
                continue
            if prompt_mode == LAYOUT_ONLY_MODE:
                skipped.append((page_no, "layout-only mode has no markdown"))
                continue

            if is_image_run:
                if page_no != 0:
                    skipped.append((page_no, "single-image run has only page 0"))
                    continue
                base = os.path.join(output_dir, stem)
            else:
                base = os.path.join(output_dir, f"{stem}_page_{page_no}")
            try:
                data = _read_json(json_path)
            except (OSError, json.JSONDecodeError) as exc:
                skipped.append((page_no, f"unreadable structured JSON: {exc}"))
                continue

            if prompt_mode in LAYOUT_MODES:
                if not isinstance(data, list):
                    skipped.append((page_no, "structured JSON is not a cell list"))
                    continue
                if is_image_run:
                    origin_image = source_image
                elif doc is not None:
                    origin_image = fitz_doc_to_image(doc[page_no], target_dpi=dpi)
                else:
                    skipped.append((page_no, "no source document"))
                    continue
                if origin_image is None:
                    skipped.append((page_no, "source page could not be rendered"))
                    continue

                if cleaned_json_path and os.path.exists(cleaned_json_path):
                    try:
                        cleaned_data = _read_json(cleaned_json_path)
                    except (OSError, json.JSONDecodeError) as exc:
                        skipped.append((page_no, f"unreadable cleaned JSON: {exc}"))
                        continue
                else:
                    # Older manifests have no cleaned projection; derive it.
                    width = rec.get("input_width") or origin_image.width
                    height = rec.get("input_height") or origin_image.height
                    marked, _ = mark_watermarks(data, width, height)
                    cleaned_data = cleaned_cells(marked)

                picture_prefix = os.path.basename(base)
                md = layoutjson2md(
                    origin_image, data, text_key="text",
                    describe_images=describe_images,
                    picture_images=picture_images,
                    picture_image_dir=output_dir,
                    picture_image_prefix=picture_prefix,
                )
                md_cleaned = layoutjson2md(
                    origin_image, cleaned_data, text_key="text",
                    describe_images=describe_images,
                    picture_images=picture_images,
                    picture_image_dir=output_dir,
                    picture_image_prefix=picture_prefix,
                )
                _write_text(base + ".md", md)
                _write_text(base + "_cleaned.md", md_cleaned)
                rendered.append({
                    "page_no": page_no,
                    "md": base + ".md",
                    "md_cleaned": base + "_cleaned.md",
                    "content": {"cells": cleaned_data},
                })

            elif prompt_mode == SCENE_MODE:
                if not isinstance(data, list):
                    skipped.append((page_no, "structured JSON is not an instance list"))
                    continue
                md = format_scene_text_to_markdown(data)
                _write_text(base + ".md", md)
                rendered.append({
                    "page_no": page_no,
                    "md": base + ".md",
                    "content": {"text_instances": data},
                })

            elif prompt_mode == SVG_MODE:
                svg = data.get("svg") if isinstance(data, dict) else None
                if svg:
                    md = f"# Generated SVG Code\n\n```xml\n{svg}\n```\n"
                else:
                    md = _read_text(raw_path)
                _write_text(base + ".md", md)
                rendered.append({
                    "page_no": page_no,
                    "md": base + ".md",
                    "content": {"svg": svg},
                })

            else:
                if isinstance(data, dict):
                    text = data.get("text")
                else:
                    text = data
                if text is None:
                    text = _read_text(raw_path)
                _write_text(base + ".md", text or "")
                rendered.append({
                    "page_no": page_no,
                    "md": base + ".md",
                    "content": {"text": text or ""},
                })
    finally:
        if doc is not None:
            doc.close()
        if source_image is not None:
            source_image.close()

    # Combined views over the pages actually rendered.
    combined_md_path = None
    combined_json_path = None
    if rendered:
        combined_md = []
        for item in rendered:
            md_path = item.get("md_cleaned") or item.get("md")
            content = _read_text(md_path).strip()
            if content:
                combined_md.append(content)
        combined_md_path = os.path.join(output_dir, f"{stem}_combined.md")
        combined_text = "\n\n---\n\n".join(combined_md)
        if combined_text:
            combined_text += "\n"
        _write_text(combined_md_path, combined_text)

        combined_json = []
        for item in rendered:
            combined_json.append({"page_no": item["page_no"], **item["content"]})
        combined_json_path = os.path.join(output_dir, f"{stem}_combined.json")
        _write_json(combined_json_path, combined_json)

    return {
        "run_id": run.get("run_id"),
        "manifest": manifest_path,
        "complete": complete,
        "prompt_mode": prompt_mode,
        "output_dir": output_dir,
        "picture_images": picture_images,
        "rendered": rendered,
        "skipped": skipped,
        "combined_md": combined_md_path,
        "combined_json": combined_json_path,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Render per-page and combined views from a dots.mocr manifest."
    )
    parser.add_argument("doc_dir", help="Directory containing manifest.jsonl and page artifacts.")
    parser.add_argument("--output-dir", default=None,
                        help="Where to write views (default: the document directory).")
    parser.add_argument("--pages", default=None,
                        help="Zero-based page numbers/ranges to render, e.g. 0,3-5 (default: all).")
    parser.add_argument("--picture-images", choices=("embed", "link"), default="embed",
                        help="For Picture cells without a description, embed a JPEG data "
                             "URI or save a JPEG crop and link it (default: embed).")
    args = parser.parse_args(argv)

    selected = parse_page_selection(args.pages) if args.pages else None
    summary = render_document(
        args.doc_dir, args.output_dir, selected,
        picture_images=args.picture_images,
    )

    if not summary["complete"]:
        print("warning: latest run has no run_end; rendering the recorded pages",
              file=sys.stderr)
    print(f"run {summary['run_id']} ({summary['prompt_mode']}): "
          f"rendered {len(summary['rendered'])}, skipped {len(summary['skipped'])}")
    for page_no, reason in summary["skipped"]:
        print(f"  skipped page {page_no}: {reason}")
    if summary["combined_md"]:
        print(f"combined markdown: {summary['combined_md']}")
        print(f"combined json:     {summary['combined_json']}")
    else:
        print("no combined view written (nothing rendered)")
    return 0 if summary["rendered"] else 1


if __name__ == "__main__":
    sys.exit(main())
