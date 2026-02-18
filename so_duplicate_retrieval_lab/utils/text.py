from __future__ import annotations

import re
from html import unescape

_HTML_RE = re.compile(r"<[^>]+>")
_NON_WORD_RE = re.compile(r"[^a-z0-9_+#/.]+")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = unescape(text or "")
    text = _HTML_RE.sub(" ", text)
    text = text.lower()
    text = _NON_WORD_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    return text.split() if text else []
