"""Deterministic, non-generative extraction with a traceable raw->extracted link.

Supported: plain text, Markdown, HTML, XML (no DTD/entities). PDF is *not*
supported: no extractor has been validated, so PDFs are routed to review.
No summarisation or rewriting is performed; the only text edits are newline
normalisation, trailing-whitespace removal and NFC (canonical-equivalence only).
Embedded scripts, macros and attachments are never executed.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from enum import StrEnum
from html.parser import HTMLParser

EXTRACTOR_VERSION = "rina-extract/0.1.0"
MAX_XML_DEPTH = 200


class ExtractionStatus(StrEnum):
    OK = "ok"
    NEEDS_REVIEW = "needs_review"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True)
class ExtractionResult:
    status: ExtractionStatus
    text: str
    raw_sha256: str
    extractor: str
    version: str
    warnings: tuple[str, ...] = ()

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    lines = [ln.rstrip() for ln in text.split("\n")]  # keeps leading indentation
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip("\n") + "\n"


_SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "template", "svg", "iframe"}
_BLOCK = {"p", "div", "section", "article", "li", "ul", "ol", "table", "tr", "blockquote", "figure", "dl", "dt", "dd"}
_HEADING = {f"h{i}": "#" * i for i in range(1, 7)}
_VOID = {"br", "hr", "img", "meta", "link", "input", "wbr", "col", "area", "base", "source", "track", "embed"}


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0
        self._pre_depth = 0
        self._heading: str | None = None
        self._math_tex = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "script" and (a.get("type") or "").startswith("math/tex"):
            self._math_tex = True  # LaTeX math is content, keep verbatim
            self.parts.append("$")
            return
        if tag in _VOID:
            if tag in {"br", "hr"}:
                self.parts.append("\n")
            return
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in _HEADING:
            self.parts.append("\n\n" + _HEADING[tag] + " ")
            self._heading = tag
        elif tag == "pre":
            self._pre_depth += 1
            self.parts.append("\n\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")
        elif tag in _BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._math_tex:
            self._math_tex = False
            self.parts.append("$")
            return
        if tag in _VOID:
            return
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _HEADING:
            self.parts.append("\n\n")
            self._heading = None
        elif tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
            self.parts.append("\n\n")
        elif tag in _BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._math_tex:
            self.parts.append(data)
            return
        if self._skip_depth:
            return
        self.parts.append(data if self._pre_depth else re.sub(r"\s+", " ", data))


def _fix_inline_ws(text: str) -> str:
    """Collapse stray spaces around block breaks produced by the HTML walker."""
    return re.sub(r"[ \t]*\n[ \t]*(?=\n)", "\n", text)


def _extract_html(data: bytes) -> tuple[str, tuple[str, ...]]:
    parser = _HTMLText()
    parser.feed(data.decode("utf-8"))
    parser.close()
    return _fix_inline_ws("".join(parser.parts)), ()


_XML_HEAD = {"title", "article-title", "heading"}
_XML_BLOCK = {"p", "para", "sec", "abstract", "list-item", "li", "item"}


def _extract_xml(data: bytes) -> tuple[str, tuple[str, ...]]:
    head = data[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        # DTDs/entities enable entity-expansion (billion laughs) and XXE.
        raise ValueError("XML with DOCTYPE/ENTITY declarations is rejected")
    root = ET.fromstring(data)  # noqa: S314 - DTD rejected above
    parts: list[str] = []

    def walk(el: ET.Element, depth: int) -> None:
        if depth > MAX_XML_DEPTH:
            raise ValueError("XML nesting too deep")
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in _XML_HEAD:
            parts.append("\n\n## ")
        elif tag in _XML_BLOCK:
            parts.append("\n\n")
        if el.text:
            parts.append(re.sub(r"\s+", " ", el.text))
        for child in el:
            walk(child, depth + 1)
            if child.tail:
                parts.append(re.sub(r"\s+", " ", child.tail))
        if tag in _XML_HEAD | _XML_BLOCK:
            parts.append("\n\n")

    walk(root, 0)
    return "".join(parts), ()


def extract(data: bytes, content_type: str) -> ExtractionResult:
    raw = hashlib.sha256(data).hexdigest()
    ct = content_type.split(";")[0].strip().lower()

    def result(status: ExtractionStatus, text: str, name: str, *warn: str) -> ExtractionResult:
        return ExtractionResult(status, text, raw, name, EXTRACTOR_VERSION, tuple(warn))

    if ct == "application/pdf":
        return result(ExtractionStatus.UNSUPPORTED, "", "pdf", "no validated PDF extractor; human review required")
    try:
        if ct in {"text/plain", "text/markdown", "text/x-markdown"}:
            name = "markdown" if "markdown" in ct else "plain"
            return result(ExtractionStatus.OK, _normalize(data.decode("utf-8")), name)
        if ct in {"text/html", "application/xhtml+xml"}:
            text, warns = _extract_html(data)
            return result(ExtractionStatus.OK, _normalize(text), "html", *warns)
        if ct in {"text/xml", "application/xml", "application/jats+xml"}:
            text, warns = _extract_xml(data)
            return result(ExtractionStatus.OK, _normalize(text), "xml", *warns)
    except (UnicodeDecodeError, ET.ParseError, ValueError) as exc:
        return result(ExtractionStatus.FAILED, "", ct, f"{type(exc).__name__}: {exc}")
    return result(ExtractionStatus.UNSUPPORTED, "", ct, f"unsupported content type {ct!r}")
