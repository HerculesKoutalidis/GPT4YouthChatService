"""
citation_guard.py: remove page references the retrieved sources cannot back.

The model is told which pages each passage comes from ("[3] T-Kit 6, pp.12-14"),
but it still writes page numbers it did not see, such as "(T-Kit, p.156)" when
no passage covers page 156. This module checks every page reference in an
answer against the page ranges of that answer's sources and deletes the ones
that fall outside them. It never adds anything and never touches the rest of
the text, so a wrong reference becomes no reference rather than a new claim.

How a reference is checked:
- If the text just before it names exactly one source document, the pages must
  lie inside that document's retrieved ranges.
- Otherwise the pages must lie inside the ranges of any source in the answer.
- A range ("pp.12-15") passes only if every page in it is covered.

Forms recognised: p.12, pp.12-15, page 12, pages 12-15 (English), pág./págs.
(Spanish), σελ./σ. (Greek), стр. (Macedonian). Ranges may use -, – or —.

GuardedStream applies the same check to a streamed answer. It holds back only
the last few dozen characters, so a reference split across chunks is still
seen whole, and the user sees the text appear as before.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Iterator

# One page reference. Group "a" is the first page, "b" the optional last page.
_PREFIX = (r"(?:pp?\.|pages?|pg\.|págs?\.|pags?\.|p[áa]gina?s?|σελ\.|σσ\.|σ\.|стр\.|страница)")
REF_RE = re.compile(
    r"(?<![\w.])" + _PREFIX + r"\s?(?P<a>\d{1,4})(?:\s?[-–—]\s?(?P<b>\d{1,4}))?(?!\d)",
    re.IGNORECASE,
)
# How a removed reference was attached to the text around it, widest first:
#   "(p.58)"            -> the whole bracket goes, with the space before it
#   "(T-Kit 4, p.86)"   -> ", p.86" goes, the bracket stays: "(T-Kit 4)"
#   "Guide p.155;"      -> " p.155" goes
_SEP_BEFORE = re.compile(r"(?:\s*[,;:]\s*|\s+)$")
_HOLD_TAIL = re.compile(r"[\s,;:(]+$")    # kept back at a stream cut: may belong to a reference
HOLD_BACK = 48           # characters a streamed reference can span, with its separator
_WINDOW = 90             # characters before a reference searched for a document name
_STOP = {"the", "and", "for", "with", "from", "guide", "manual", "handbook", "toolkit", "pack",
         "training", "course", "youth", "work", "worker", "workers", "project", "projects",
         "erasmus", "erasmus+", "education", "formal", "nonformal", "call", "activities", "methods",
         "resources", "ideas", "learning", "intercultural", "young", "people", "adults", "europe",
         "european", "tools", "digital", "mobility", "programme", "games", "group", "groups"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("t-kit", "tkit").replace("t kit", "tkit")
    return re.sub(r"[^\w+]+", " ", s).strip()


def _pages(pages: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)(?:\s*-\s*(\d+))?", pages or "")
    if not m:
        return None
    a = int(m.group(1))
    return a, int(m.group(2) or a)


def _doc_keys(title: str) -> set[str]:
    """Words that identify a document in running text, taken from the main part
    of its title (before a colon or dash), leaving out words many titles share."""
    main = re.split(r":| [-–—] |\(", title or "", maxsplit=1)[0]
    words = _norm(main).split()
    keys = {w for w in words if len(w) >= 4 and w not in _STOP and not w.isdigit()}
    # "T-Kit 6", "T-KIT 8": the series name alone is not enough
    for i, w in enumerate(words[:-1]):
        if w == "tkit" and words[i + 1].isdigit():
            keys.add(f"tkit {words[i + 1]}")
    keys.discard("tkit")
    if "solidarity" in words and "corps" in words:
        keys = {"solidarity"}
    elif "erasmus+" in words and "programme" in words:
        keys = {"erasmus+ programme", "erasmus+ guide", "programme guide"}
    return keys


class PageIndex:
    """The page ranges of one answer's sources, by document."""

    def __init__(self, sources: Iterable[dict]):
        self.docs: dict[str, dict] = {}
        for s in sources or []:
            rng = _pages(s.get("pages", ""))
            if not rng:
                continue
            title = s.get("title") or s.get("file_name") or ""
            d = self.docs.setdefault(title, {"ranges": [], "keys": _doc_keys(title)})
            d["ranges"].append(rng)
        self.all_ranges = [r for d in self.docs.values() for r in d["ranges"]]

    def __bool__(self) -> bool:
        return bool(self.all_ranges)

    @staticmethod
    def _covered(a: int, b: int, ranges) -> bool:
        return all(any(s <= p <= e for s, e in ranges) for p in range(a, b + 1))

    def doc_named_in(self, before: str) -> str | None:
        """The one source document the text before a reference names, if any.
        Only capitalised words count, as titles are written that way: "Salto"
        names a document, "inclusive design" does not."""
        toks = [(_norm(t), t[:1].isupper() or t[:1].isdigit())
                for t in re.findall(r"[\w+][\w+'’-]*", before)]
        toks = [(w, cap) for w, cap in toks if w]

        def has(key: str) -> bool:
            parts = key.split()
            return any(toks[i][1] and [w for w, _ in toks[i:i + len(parts)]] == parts
                       for i in range(len(toks) - len(parts) + 1))

        hits = [t for t, d in self.docs.items() if any(has(k) for k in d["keys"])]
        return hits[0] if len(hits) == 1 else None

    def backs(self, a: int, b: int, before: str = "") -> bool:
        if b < a or b - a > 60:          # "pp.68-100" or a typo: not a citation we can back
            return False
        doc = self.doc_named_in(before)
        ranges = self.docs[doc]["ranges"] if doc else self.all_ranges
        return self._covered(a, b, ranges)


def _cut_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Widen a reference's span so that removing it leaves clean text."""
    # "(p.58)" or "(pp. 54–56)": drop the bracket and the space before it
    if start > 0 and text[start - 1] == "(" and end < len(text) and text[end] == ")":
        s = start - 1
        while s > 0 and text[s - 1] in " \t":
            s -= 1
        return s, end + 1
    # ", p.86" / "; p.86" / " p.86": drop the separator in front
    m = _SEP_BEFORE.search(text[:start])
    s = m.start() if m else start
    if s > 0 and text[s - 1] in "(\n" and not (m and m.group(0).strip()):
        s = start            # reference opens a bracket or a line: keep what is before it
    # "Guide, pp.155-157, for details": the comma after it goes too
    if m and m.group(0).strip() and end < len(text) and text[end] in ",;":
        end += 1
    return s, end


def clean(text: str, index: PageIndex, removed: list | None = None, upto: int | None = None,
          floor: int = 0) -> tuple[str, int]:
    """Remove unbacked page references that lie in text[floor:upto]. text[:floor]
    is context already shown and is never changed. Returns the new text and the
    position in it up to which the text is final (for streaming)."""
    upto = len(text) if upto is None else upto
    if not index:
        return text, upto
    out, pos, last_ref_end = [], floor, 0
    out.append(text[:floor])
    for m in REF_RE.finditer(text):
        if m.end() > upto:
            break
        if m.start() < floor:
            last_ref_end = m.end()
            continue
        a = int(m.group("a"))
        b = int(m.group("b") or a)
        line_start = text.rfind("\n", 0, m.start()) + 1
        win_start = max(line_start, last_ref_end, m.start() - _WINDOW)
        if index.backs(a, b, text[win_start:m.start()]):
            last_ref_end = m.end()
            continue
        s, e = _cut_span(text, m.start(), m.end())
        s = max(s, pos)
        out.append(text[pos:s])
        pos = e
        last_ref_end = m.end()
        if removed is not None:
            removed.append(m.group(0))
    out.append(text[pos:])
    new = "".join(out)
    return new, upto - (len(text) - len(new))


def clean_text(text: str, sources: Iterable[dict]) -> tuple[str, list[str]]:
    """Whole-answer form: (cleaned text, references removed)."""
    removed: list[str] = []
    new, _ = clean(text, PageIndex(sources), removed)
    return new, removed


class GuardedStream:
    """Wraps a provider TextStream; yields the answer with unbacked page
    references removed. .meta is the inner stream's, plus 'pages_removed'."""

    def __init__(self, inner, sources: Iterable[dict]):
        self._inner = inner
        self._index = PageIndex(sources)

    @property
    def meta(self) -> dict:
        return self._inner.meta

    def __iter__(self) -> Iterator[str]:
        removed: list[str] = []
        ctx, pending = "", ""          # ctx: the end of what was already shown
        try:
            for chunk in self._inner:
                if not self._index:
                    yield chunk
                    continue
                pending += chunk
                if len(pending) <= 2 * HOLD_BACK:
                    continue
                work, floor = ctx + pending, len(ctx)
                cut = len(work) - HOLD_BACK
                # never cut inside a reference that may still be growing
                for m in REF_RE.finditer(work, max(floor, cut - HOLD_BACK)):
                    if m.start() < cut <= m.end() + 1:
                        cut = m.start()
                        break
                new, final = clean(work, self._index, removed, upto=cut, floor=floor)
                # keep a separator at the cut with the text after it, in case
                # the reference it introduces is removed
                sep = _HOLD_TAIL.search(new[floor:final])
                if sep and sep.group(0):
                    final -= len(sep.group(0))
                if final > floor:
                    yield new[floor:final]
                ctx = new[max(0, final - 2 * _WINDOW):final]
                pending = new[final:]
            if pending:
                work, floor = ctx + pending, len(ctx)
                new, _ = clean(work, self._index, removed, floor=floor)
                yield new[floor:]
        finally:
            self._inner.meta["pages_removed"] = len(removed)
            self._inner.meta["pages_removed_refs"] = removed[:20]
