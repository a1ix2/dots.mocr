#!/usr/bin/env python

"""Retry degraded/error pages and append a complete run revision.

Usage:
    python -m dots_mocr.retry <doc_dir> [--pages 106,572] [--attempts 2]

The retry reads the latest run from ``manifest.jsonl``, re-renders only the
selected pages from the recorded source document, and writes a new complete
run: untouched page records are copied forward and the selected pages are
replaced.  The renderer can therefore keep using the latest run as the whole
document.
"""

from __future__ import annotations

import argparse
import os
import sys

from dots_mocr.manifest import load_latest_run
from dots_mocr.parser import DotsMOCRParser


def parse_pages(spec: str):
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


def _model_names(value):
    if not value:
        return None
    if isinstance(value, str):
        return [name.strip() for name in value.split(",") if name.strip()]
    return list(value)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Retry failed pages and append a complete run revision.",
    )
    parser.add_argument("doc_dir", help="Directory containing manifest.jsonl and page artifacts.")
    parser.add_argument("--pages", default=None,
                        help="Pages/ranges to retry, e.g. 106,572 (default: all non-ok pages).")
    parser.add_argument("--attempts", type=int, default=None,
                        help="Attempts per retried page (default: the run's value, usually 2).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base sampling seed for this retry (default: a fresh random seed).")
    parser.add_argument("--num-threads", type=int, default=8,
                        help="Concurrent retried pages (default: 8).")
    parser.add_argument("--protocol", choices=("http", "https"), default="http")
    parser.add_argument("--ip", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-names", default=None,
                        help="Override OCR model names (comma-separated).")
    parser.add_argument("--input", default=None,
                        help="Override the source document path recorded in the manifest.")
    parser.add_argument("--picture-images", choices=("embed", "link"), default="embed",
                        help="How to render Picture cells after the retry (default: embed).")
    parser.add_argument("--no-render", action="store_true",
                        help="Only update the manifest/artifacts; do not render Markdown.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show which pages would be retried and exit.")
    args = parser.parse_args(argv)

    doc_dir = os.path.abspath(args.doc_dir)
    run, page_records, _, _ = load_latest_run(doc_dir)
    if args.pages:
        selected = sorted(parse_pages(args.pages))
    else:
        selected = [rec["page_no"] for rec in page_records if rec.get("status") != "ok"]

    if not selected:
        print("no degraded or error pages to retry")
        return 0
    if args.dry_run:
        print("would retry pages:", ", ".join(str(page) for page in selected))
        return 0

    model_names = _model_names(args.model_names) or run.get("model_names")
    if not model_names:
        raise SystemExit("the manifest has no model_names; pass --model-names")

    attempts = args.attempts if args.attempts is not None else int(run.get("attempts") or 2)
    dots_parser = DotsMOCRParser(
        protocol=args.protocol,
        ip=args.ip,
        port=args.port,
        model_name=model_names[0],
        model_names=model_names,
        temperature=run.get("temperature", 0.1),
        top_p=run.get("top_p", 1.0),
        max_completion_tokens=run.get("max_completion_tokens", 16384),
        num_thread=args.num_threads,
        dpi=run.get("dpi", 200),
        output_dir=doc_dir,
        min_pixels=run.get("min_pixels"),
        max_pixels=run.get("max_pixels"),
        describe_images=bool(run.get("describe_images", False)),
        describe_model_names=run.get("describe_model_names"),
        describe_max_tokens=run.get("describe_max_tokens", 512),
        describe_num_thread=run.get("describe_num_thread"),
        keep_raw_output=bool(run.get("raw_output", True)),
        watermark_llm=bool(run.get("watermark_llm", False)),
        watermark_model_name=run.get("watermark_model"),
        watermark_max_tokens=run.get("watermark_max_tokens") or 512,
        watermark_batch_size=run.get("watermark_batch_size") or 8,
        attempts=attempts,
        seed=args.seed,
    )

    print(f"retrying {len(selected)} page(s) from run {run.get('run_id')}")
    summary = dots_parser.retry_pages(
        doc_dir,
        selected,
        input_path=args.input,
        prompt_mode=run.get("prompt_mode"),
    )

    print(f"retry run: {summary['retry_run']}")
    for status in ("ok", "degraded", "error"):
        pages = summary[status]
        if pages:
            print(f"  {status}: {', '.join(str(page) for page in pages)}")

    if not args.no_render:
        from dots_mocr.render import render_document
        render_summary = render_document(doc_dir, picture_images=args.picture_images)
        print(f"rendered {len(render_summary['rendered'])} page(s)")

    return 0 if not summary["degraded"] and not summary["error"] else 1


if __name__ == "__main__":
    sys.exit(main())
