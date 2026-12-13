"""
Read your Zotero library through Zotero 7's local API (read-only, no key needed).

Zotero must be open, with Settings > Advanced > "Allow other applications on this
computer to communicate with Zotero" ticked. The API lives at
http://localhost:23119/api and mirrors the Zotero web API for the personal library
(users/0).

What this module gives the indexer
----------------------------------
`load_library(cfg)` returns one `ZoteroPaper` per regular item (journal article,
book, report, ...) with its metadata, collection names and the files we can read:
PDFs in Zotero's storage folder, linked PDFs, and Zotero's own full-text cache
(`.zotero-ft-cache`), which also covers EPUBs and saved web pages.

Collections can be left out by name in config (`library_index.exclude_collections`).
Subcollections of an excluded collection are excluded too. A paper is only left out
when *every* collection it sits in is excluded, so a paper filed under both an
excluded and an included collection stays in.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_API = "http://localhost:23119/api"
PAGE = 100

# Item types that are never papers in their own right.
SKIP_TYPES = {"attachment", "note", "annotation"}


class ZoteroUnavailable(RuntimeError):
    pass


@dataclass
class ZoteroFile:
    attachment_key: str
    kind: str              # "pdf" or "ftcache"
    path: Path
    content_type: str = ""

    def signature(self) -> str:
        """Changes when the file changes (size + modified time)."""
        try:
            st = self.path.stat()
            return f"{st.st_size}-{int(st.st_mtime)}"
        except OSError:
            return "missing"


@dataclass
class ZoteroPaper:
    key: str
    item_type: str
    title: str
    authors: list[str]
    year: str
    doi: str = ""
    url: str = ""
    publication: str = ""
    abstract: str = ""
    collections: list[str] = field(default_factory=list)   # names, with parents: "A / B"
    files: list[ZoteroFile] = field(default_factory=list)
    date_added: str = ""

    @property
    def pdfs(self) -> list[ZoteroFile]:
        return [f for f in self.files if f.kind == "pdf"]

    @property
    def ft_caches(self) -> list[ZoteroFile]:
        return [f for f in self.files if f.kind == "ftcache"]


# ---------------------------------------------------------------- HTTP
# Zotero drops requests whose User-Agent looks like a web browser ("Mozilla/..."),
# so we always send our own.

def _get(api: str, path: str, params: dict | None = None, timeout: float = 30) -> tuple[list | dict, dict]:
    url = api.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Zotero-API-Version": "3", "Accept": "application/json",
                                                "User-Agent": "pensieve"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8")
            headers = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        if e.code == 403:
            raise ZoteroUnavailable(
                "Zotero refused the request. In Zotero, tick Settings > Advanced > "
                "'Allow other applications on this computer to communicate with Zotero'."
            ) from e
        raise ZoteroUnavailable(f"Zotero local API error {e.code} for {url}") from e
    except (urllib.error.URLError, OSError) as e:
        raise ZoteroUnavailable(
            f"Couldn't reach Zotero at {api}. Is Zotero 7 open?"
        ) from e
    return json.loads(body or "[]"), headers


def _get_all(api: str, path: str, params: dict | None = None) -> list[dict]:
    out: list[dict] = []
    start = 0
    while True:
        p = dict(params or {}, limit=PAGE, start=start)
        page, headers = _get(api, path, p)
        if not isinstance(page, list) or not page:
            break
        out.extend(page)
        total = int(headers.get("total-results") or 0)
        start += len(page)
        if total and start >= total:
            break
        if not total and len(page) < PAGE:
            break
    return out


def ping(api: str = DEFAULT_API) -> bool:
    try:
        _get(api, "/users/0/items/top", {"limit": 1}, timeout=5)
        return True
    except ZoteroUnavailable:
        return False


# ---------------------------------------------------------------- helpers

def _year(date: str) -> str:
    m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", date or "")
    return m.group(1) if m else ""


def _authors(creators: list[dict]) -> list[str]:
    names = []
    primary = [c for c in creators if c.get("creatorType") in ("author", None)] or creators
    for c in primary:
        if c.get("name"):
            names.append(c["name"].strip())
        else:
            names.append(" ".join(x for x in [c.get("firstName", ""), c.get("lastName", "")] if x).strip())
    return [n for n in names if n]


def collection_paths(collections: list[dict]) -> dict[str, str]:
    """Collection key -> full name with parents, e.g. 'Climate / Adaptation'."""
    by_key = {c["key"]: c.get("data", c) for c in collections}
    cache: dict[str, str] = {}

    def full(k: str, depth: int = 0) -> str:
        if k in cache:
            return cache[k]
        d = by_key.get(k) or {}
        name = str(d.get("name") or k)
        parent = d.get("parentCollection")
        if parent and parent in by_key and depth < 20:
            name = full(parent, depth + 1) + " / " + name
        cache[k] = name
        return name

    return {k: full(k) for k in by_key}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().casefold()


def is_excluded(collection_names: list[str], exclude: list[str]) -> bool:
    """True when the paper has collections and every one is excluded.

    An exclude entry matches a collection by its own name or full path, and also
    matches everything below it ("Environment" excludes "Environment / Water")."""
    if not exclude or not collection_names:
        return False
    rules = [_norm(x) for x in exclude if str(x).strip()]

    def excluded(full: str) -> bool:
        parts = [_norm(p) for p in full.split(" / ")]
        joined = " / ".join(parts)
        for r in rules:
            if joined == r or joined.startswith(r + " / "):
                return True
            if r in parts:          # bare name anywhere in the path
                return True
        return False

    return all(excluded(c) for c in collection_names)


def attachment_file(att: dict, data_dir: Path, linked_base: Path | None) -> Path | None:
    """Where an attachment's file lives on disk, if anywhere."""
    d = att.get("data", att)
    mode = d.get("linkMode", "")
    key = att.get("key") or d.get("key")
    if mode in ("imported_file", "imported_url"):
        folder = data_dir / "storage" / str(key)
        name = d.get("filename") or ""
        if name and (folder / name).exists():
            return folder / name
        if folder.exists():
            want = ".pdf" if "pdf" in (d.get("contentType") or "") else ""
            for p in sorted(folder.iterdir()):
                if p.is_file() and not p.name.startswith(".") and (not want or p.suffix.lower() == want):
                    return p
        return None
    if mode == "linked_file":
        raw = str(d.get("path") or "")
        if raw.startswith("attachments:"):
            if not linked_base:
                return None
            p = linked_base / raw[len("attachments:"):]
        else:
            p = Path(raw)
        return p if p.exists() else None
    return None


# ---------------------------------------------------------------- main entry

def load_library(cfg: dict) -> tuple[list[ZoteroPaper], dict]:
    """All regular items with their readable files. Returns (papers, stats)."""
    zcfg = (cfg or {}).get("zotero", {}) or {}
    icfg = (cfg or {}).get("library_index", {}) or {}
    api = str(zcfg.get("local_api") or DEFAULT_API)
    data_dir = Path(os.path.expandvars(str(zcfg.get("data_dir") or "~/Zotero"))).expanduser()
    lb = str(zcfg.get("linked_base_dir") or "").strip()
    linked_base = Path(os.path.expandvars(lb)).expanduser() if lb else None
    exclude = [str(x) for x in (icfg.get("exclude_collections") or [])]

    cols = _get_all(api, "/users/0/collections")
    names = collection_paths(cols)
    items = _get_all(api, "/users/0/items")

    parents: dict[str, dict] = {}
    children: dict[str, list[dict]] = {}
    for it in items:
        d = it.get("data", {})
        if d.get("deleted"):
            continue
        t = d.get("itemType", "")
        if t == "attachment" and d.get("parentItem"):
            children.setdefault(d["parentItem"], []).append(it)
        elif t not in SKIP_TYPES:
            parents[it["key"]] = it

    stats = {"items": len(parents), "excluded": 0, "with_pdf": 0, "with_ftcache_only": 0,
             "no_file": 0, "data_dir": str(data_dir), "data_dir_found": data_dir.exists(),
             "collections": sorted(set(names.values()))}
    papers: list[ZoteroPaper] = []
    for key, it in parents.items():
        d = it.get("data", {})
        col_names = [names.get(k, k) for k in d.get("collections", [])]
        p = ZoteroPaper(
            key=key,
            item_type=d.get("itemType", ""),
            title=str(d.get("title") or "").strip(),
            authors=_authors(d.get("creators") or []),
            year=_year(str(d.get("date") or "")),
            doi=str(d.get("DOI") or "").strip(),
            url=str(d.get("url") or "").strip(),
            publication=str(d.get("publicationTitle") or d.get("bookTitle") or d.get("publisher") or ""),
            abstract=str(d.get("abstractNote") or "").strip(),
            collections=col_names,
            date_added=str(d.get("dateAdded") or ""),
        )
        p._excluded = is_excluded(col_names, exclude)  # type: ignore[attr-defined]
        for att in children.get(key, []):
            ad = att.get("data", {})
            ctype = str(ad.get("contentType") or "")
            path = attachment_file(att, data_dir, linked_base)
            if path is not None and (ctype == "application/pdf" or path.suffix.lower() == ".pdf"):
                p.files.append(ZoteroFile(att["key"], "pdf", path, ctype))
            cache = data_dir / "storage" / att["key"] / ".zotero-ft-cache"
            if cache.exists():
                p.files.append(ZoteroFile(att["key"], "ftcache", cache, ctype))
        if p.pdfs:
            stats["with_pdf"] += 1
        elif p.ft_caches:
            stats["with_ftcache_only"] += 1
        else:
            stats["no_file"] += 1
        papers.append(p)
    stats["excluded"] = sum(1 for p in papers if getattr(p, "_excluded", False))
    return papers, stats


def excluded(p: ZoteroPaper) -> bool:
    return bool(getattr(p, "_excluded", False))
