"""Cell-level publisher-watermark detection and cleaning.

The parser keeps the full structured page (all cells, original text) as the
audit record.  This module marks watermarks on those cells and produces a
projection for the cleaned view:

    mark_watermarks(cells, page_width, page_height) -> (marked_cells, stats)
    cleaned_cells(marked_cells)                      -> cells for _cleaned.*

Marks are advisory data, never deletions:

    is_watermark          whole cell is publisher boilerplate
    has_watermark         content cell had watermark material removed
    watermark_ambiguous   weak signals only; kept in the cleaned view
    watermark_reason      short machine-readable reason
    watermark_source      "rule" (later: "llm" / "repeated")
    watermark_confidence  1.0 strong rule, 0.5 weak/ambiguous
    text_clean            content with the watermark material removed

Deliberate gating choice for the optional LLM pass (`watermark_llm.py`): only
cells with unresolved rule marks are sent to it.  Ambiguous cells are sent by
definition.  A content cell is sent only if it still has a strong publisher
signal after the rule cleaner ran.  A cell the rules already cleaned (like an
abstract with a trailing copyright line) must not be paraphrased; the LLM pass
is for the residue, not a second full cleanup.
"""

import re


HEADER_FOOTER_CATEGORIES = {"Page-header", "Page-footer"}
CONTENT_CATEGORIES = {"Title", "Section-header", "Caption", "Table", "Formula", "List-item"}

STRONG_PATTERNS = [
    re.compile(r"\bdownloaded\s+(?:from|for)\b", re.I),
    re.compile(r"\ball rights reserved\b", re.I),
    re.compile(r"©\s*\d{4}"),
    re.compile(r"\bcopyright\s*(?:©|\(c\))?\s*\d{4}\b", re.I),
    re.compile(r"\blicensed to\b", re.I),
    re.compile(r"\bprepared on\b", re.I),
    re.compile(r"\bfor personal use only\b", re.I),
    re.compile(r"\bthis article is protected by copyright\b", re.I),
    re.compile(r"\bterms and conditions\b", re.I),
    re.compile(r"\bpii:\s*s\d", re.I),
    re.compile(r"\bdoi:\s*10\.\d{4,9}/", re.I),
]

WEAK_PATTERNS = [
    re.compile(r"\bvol\.?\s*\d", re.I),
    re.compile(r"\bno\.?\s*\d", re.I),
    re.compile(r"\bpp?\.\s*\d", re.I),
    re.compile(r"\bdoi\b", re.I),
    re.compile(r"\bissn\b", re.I),
    re.compile(r"\bisbn\b", re.I),
    re.compile(r"\bjournal\b", re.I),
    re.compile(r"\belsevier\b", re.I),
    re.compile(r"\bwiley\b", re.I),
    re.compile(r"\bspringer\b", re.I),
    re.compile(r"\btaylor\s*&\s*francis\b", re.I),
    re.compile(r"\breceived\b", re.I),
    re.compile(r"\baccepted\b", re.I),
    re.compile(r"\bpublished\b", re.I),
    re.compile(r"\bcorresponding author\b", re.I),
    re.compile(r"\be-?mail\b", re.I),
    re.compile(r"\btel\.?\s*[:+]", re.I),
    re.compile(r"\bfax\b", re.I),
]

PAGE_NUMBER_RE = re.compile(r"^(?:[IVXLCDM]+|\d{1,4}|p\.?\s*\d+)$")
SENTENCE_RE = re.compile(r"[.!?](?:\s|$)")
COPYRIGHT_TAIL = re.compile(
    r"(?is)\s*(?:©|\(c\)|copyright)\s*\d{4}.{0,200}?all rights reserved\.?\s*$"
)
ALL_RIGHTS_TAIL = re.compile(r"(?is)\s*all rights reserved\.?\s*$")
DOWNLOAD_LINE = re.compile(
    r"(?im)^\s*(?:downloaded from|downloaded for|prepared on|licensed to)\b.*$"
)


def _has_strong(text):
    return any(p.search(text) for p in STRONG_PATTERNS)


def has_strong_watermark_signal(text):
    """Public form of the strong publisher check, used by the LLM gate."""
    return _has_strong(text or "")


def _has_weak(text):
    return any(p.search(text) for p in WEAK_PATTERNS)


def _sentence_count(text):
    return len(SENTENCE_RE.findall(text))


def _word_count(text):
    return len(text.split())


def _is_margin(bbox, page_width, page_height):
    if not bbox or len(bbox) != 4 or page_width <= 0 or page_height <= 0:
        return False
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    top_bottom = (
        (y1 < 0.12 * page_height and height < 0.15 * page_height)
        or (y2 > 0.88 * page_height and height < 0.15 * page_height)
    )
    side = (
        (x1 < 0.06 * page_width and width < 0.25 * page_width)
        or (x2 > 0.94 * page_width and width < 0.25 * page_width)
    )
    return top_bottom or side


def strip_publisher_watermarks(text, category=""):
    """Remove known publisher material from a body cell without dropping it.

    Header/footer cells that look like watermarks return an empty string.
    Body cells lose a trailing copyright sentence or a standalone
    "Downloaded from ..." line, and keep everything else.
    """
    if not text:
        return ""
    lower = text.lower()
    if category in HEADER_FOOTER_CATEGORIES and any(p.search(text) for p in STRONG_PATTERNS):
        return ""
    text = COPYRIGHT_TAIL.sub("", text)
    text = ALL_RIGHTS_TAIL.sub("", text)
    text = DOWNLOAD_LINE.sub("", text)
    return text.strip()


def mark_watermarks(cells, page_width, page_height):
    """Return (marked cells, stats).  Does not delete or mutate the input."""
    out = []
    stats = {"watermark": 0, "content_with_watermark": 0, "ambiguous": 0, "content": 0}

    for cell in cells:
        marked = dict(cell)
        text = (marked.get("text") or "").strip()
        category = marked.get("category", "")
        bbox = marked.get("bbox") or []
        margin = _is_margin(bbox, page_width, page_height)
        strong = _has_strong(text)
        weak = _has_weak(text)
        sentences = _sentence_count(text)
        words = _word_count(text)

        content_signal = (
            category == "Picture"
            or (category in CONTENT_CATEGORIES and len(text) >= 3 and not strong)
            or (len(text) >= 200 and sentences >= 2 and not margin)
        )

        is_watermark = False
        has_watermark = False
        ambiguous = False
        reason = None
        text_clean = None

        if category in HEADER_FOOTER_CATEGORIES:
            is_watermark = True
            reason = "header_footer"
        elif PAGE_NUMBER_RE.match(text):
            is_watermark = True
            reason = "page_number"
        elif strong:
            if content_signal:
                reason = "publisher_line"
                cleaned = strip_publisher_watermarks(text, category)
                removed = bool(cleaned and cleaned != text)
                if removed:
                    text_clean = cleaned
                    has_watermark = True
                # A strong signal inside real content (a DOI in a reference,
                # for example) is not a removal.  Leave it ambiguous rather
                # than claiming watermark material was stripped.
                if not removed or _has_strong(cleaned):
                    ambiguous = True
            else:
                is_watermark = True
                reason = "publisher_line"
        elif content_signal:
            pass
        elif weak or (margin and (len(text) <= 120 or words <= 20)):
            ambiguous = True
            reason = "weak_watermark_signal"

        marked["is_watermark"] = is_watermark
        marked["has_watermark"] = has_watermark
        marked["watermark_ambiguous"] = ambiguous
        if reason:
            marked["watermark_reason"] = reason
        if is_watermark or has_watermark or ambiguous:
            marked["watermark_source"] = "rule"
            marked["watermark_confidence"] = 1.0 if (is_watermark or has_watermark) else 0.5
        if text_clean is not None:
            marked["text_clean"] = text_clean

        if is_watermark:
            stats["watermark"] += 1
        elif has_watermark:
            stats["content_with_watermark"] += 1
        elif ambiguous:
            stats["ambiguous"] += 1
        else:
            stats["content"] += 1

        out.append(marked)

    return out, stats


def count_watermarks(marked_cells):
    """Count the marked cells after an optional LLM pass."""
    stats = {"watermark": 0, "content_with_watermark": 0, "ambiguous": 0, "content": 0}
    for cell in marked_cells:
        if cell.get("is_watermark"):
            stats["watermark"] += 1
        elif cell.get("has_watermark"):
            stats["content_with_watermark"] += 1
        elif cell.get("watermark_ambiguous"):
            stats["ambiguous"] += 1
        else:
            stats["content"] += 1
    return stats


def cleaned_cells(marked_cells):
    """Project marked cells into the cleaned view.

    Whole-cell watermarks are dropped.  Content cells use text_clean when the
    rules removed something.  Ambiguous cells stay in the cleaned view, with
    their marks, until the optional LLM pass resolves them.
    """
    out = []
    for cell in marked_cells:
        if cell.get("is_watermark"):
            continue
        cleaned = dict(cell)
        if cleaned.get("text_clean"):
            cleaned["text"] = cleaned["text_clean"]
        cleaned.pop("text_clean", None)
        cleaned.pop("is_watermark", None)
        out.append(cleaned)
    return out
