"""Load the Meridian policy documents and cut them into chunks.

Every document starts with a small header (metadata), for example:
    ---
    code: POL-001
    version: v2
    audience: All        (All, Customer or Staff)
    status: active       (active or superseded)
    ---
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[1] / "labs" / "data" / "kb"
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "labs" / "data" / "uploads"


@dataclass
class Doc:
    doc_id: str                 # file name without .md, e.g. POL-001_fd_rates
    meta: dict
    text: str                   # body without the header

    @property
    def title(self):
        return self.meta.get("title", self.doc_id)


@dataclass
class Chunk:
    doc: Doc
    text: str
    section: str = ""
    n: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def id(self):
        return f"{self.doc.doc_id}#{self.n}"

    @property
    def citation(self):
        m = self.doc.meta
        return f"{m.get('code', self.doc.doc_id)} {m.get('version', '')} · {self.section or 'part ' + str(self.n + 1)}"

    def metadata(self):
        """What we store next to the vector in Chroma / Qdrant."""
        m = self.doc.meta
        return {"doc_id": self.doc.doc_id, "code": m.get("code", ""), "version": m.get("version", ""),
                "product": m.get("product", ""), "audience": m.get("audience", "All"),
                "status": m.get("status", "active"), "effective": m.get("effective", ""),
                "section": self.section, "title": self.doc.title}


def parse(text: str, doc_id: str) -> Doc:
    meta, body = {}, text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = m.group(2)
    meta.setdefault("title", doc_id)
    meta.setdefault("audience", "All")
    meta.setdefault("status", "active")
    return Doc(doc_id, meta, body.strip())


def load_folder(folder=KB_DIR) -> list[Doc]:
    folder = Path(folder)
    return [parse(p.read_text(encoding="utf-8"), p.stem)
            for p in sorted(folder.glob("*")) if p.suffix.lower() in (".md", ".txt")]


def chunk_docs(docs, mode: str = "section", size: int = 40, overlap: int = 0) -> list[Chunk]:
    """mode="section": one chunk per '## heading' (keeps one idea together).
    mode="fixed":   every `size` words, ignoring meaning (can cut a fact in half)."""
    out = []
    for d in docs:
        if mode == "section":
            parts = re.split(r"\n(?=## )", d.text)
            n = 0
            for p in parts:
                head = re.match(r"## (.*)", p)
                body = re.sub(r"^#.*\n?", "", p, flags=re.M).strip()
                if len(body.split()) < 3:
                    continue
                out.append(Chunk(d, body, head.group(1).strip() if head else "", n))
                n += 1
        else:
            words = re.sub(r"^#+ .*$", "", d.text, flags=re.M).split()
            step = max(size - overlap, 1)
            for n, i in enumerate(range(0, len(words), step)):
                piece = words[i:i + size]
                if piece:
                    out.append(Chunk(d, " ".join(piece), "", n))
                if i + size >= len(words):
                    break
    return out
