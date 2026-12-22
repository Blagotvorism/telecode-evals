"""Label normalisation shared by the classification scorer and chain routing."""

from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s-]", re.UNICODE)


def normalize_label(text: str) -> str:
    """``"  Unsafe. "`` -> ``"unsafe"``: case, spaces, punctuation and accents."""
    value = unicodedata.normalize("NFKC", text).strip().lower()
    value = _PUNCT.sub("", value)
    return " ".join(value.split())


def match_label(text: str, labels: list[str], aliases: dict[str, str], normalize: bool) -> str:
    """Map a model answer to a label. Unknown answers are returned normalized."""
    prepared = normalize_label(text) if normalize else text.strip()
    table = {normalize_label(k) if normalize else k: v for k, v in aliases.items()}
    by_label = {normalize_label(lbl) if normalize else lbl: lbl for lbl in labels}
    if prepared in by_label:
        return by_label[prepared]
    if prepared in table:
        return table[prepared]
    if normalize:
        # first word of a longer answer ("unsafe — because ...")
        first = prepared.split(" ", 1)[0] if prepared else ""
        if first in by_label:
            return by_label[first]
        if first in table:
            return table[first]
    return prepared
