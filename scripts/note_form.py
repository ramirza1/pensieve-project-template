"""
Pensieve Note Form
==================
A tiny local web app to add research-paper notes without hand-formatting Word docs.

WHAT IT DOES
------------
1. Opens a clean form in your browser.
2. Optionally search your Zotero library to pre-fill the paper's details.
3. You pick Bucket -> Subtopic (dependent dropdowns) -> Semester, then enter paper
   metadata and write notes in sections (Abstract, Background, Methods, Results, etc.).
4. On save it:
     - writes one markdown note for the paper into your Obsidian vault
       (<vault>/Papers/<BUCKET>/<SUBTOPIC>/<Author Year - Title>.md),
     - optionally commits and pushes the vault with git (vault.git_autopush),
     - appends the entry to data/_form_entries/ (a backup log), and
     - optionally regenerates the legacy subtopic/semester .docx (form.write_docx).

HOW TO RUN
----------
    python scripts/note_form.py    (or double-click "Note Generator.bat" in the repo root)

Then your browser opens at http://127.0.0.1:8765
Leave the window open while you use it; press Ctrl+C to stop.

CONFIG
------
Settings live in config.yaml under `vault:`, `zotero:` and `form:`.
PENSIEVE_ROOT auto-detects by walking up from this file looking for config.yaml.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse, parse_qs, quote, urlencode
from urllib.request import urlopen

import yaml


# ============ CONFIG ============
def _detect_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "config.yaml").exists() or (parent / "data" / "inbox" / "notes").exists():
            return parent
    return here.parent.parent


PENSIEVE_ROOT = _detect_root()
sys.path.insert(0, str(PENSIEVE_ROOT / "src"))
from vault import PaperNote, Section, vault_from_config  # noqa: E402

CONFIG = yaml.safe_load((PENSIEVE_ROOT / "config.yaml").read_text(encoding="utf-8")) \
    if (PENSIEVE_ROOT / "config.yaml").exists() else {}
VAULT = vault_from_config(CONFIG, PENSIEVE_ROOT)
VAULT_CFG = CONFIG.get("vault", {}) or {}
ZOTERO_CFG = CONFIG.get("zotero", {}) or {}
FORM_CFG = CONFIG.get("form", {}) or {}

GIT_AUTOPUSH = bool(VAULT_CFG.get("git_autopush", False))
ZOTERO_ENABLED = bool(ZOTERO_CFG.get("enabled", True))
ZOTERO_API = str(ZOTERO_CFG.get("local_api", "http://localhost:23119/api")).rstrip("/")
WRITE_DOCX = bool(FORM_CFG.get("write_docx", False))

NOTES_DIR = PENSIEVE_ROOT / "data" / "inbox" / "notes"
DATA_DIR = PENSIEVE_ROOT / "data" / "_form_entries"  # append-only backup log of form saves
PORT = int(FORM_CFG.get("port", 8765))

# Full taxonomy: bucket folder name -> (display title, [subtopics]).
# Subtopic strings are used BOTH as the on-disk folder name and the Heading 2 text.
def _load_taxonomy(csv_path: Path) -> dict[str, dict]:
    """
    Load bucket/subtopic taxonomy from taxonomy.csv in the project root.
    Format: bucket_folder, bucket_title, subtopic  (one row per subtopic).
    Edit taxonomy.csv to define your own buckets and subtopics.
    Subtopics are also free-text in the form, so this list is just convenient presets.
    """
    import csv
    if not csv_path.exists():
        raise FileNotFoundError(
            f"taxonomy.csv not found at {csv_path}\n"
            "Create it in the project root with columns: bucket_folder, bucket_title, subtopic\n"
            "See the example file included with the project."
        )
    taxonomy: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:   # -sig: tolerate a BOM from Excel/PowerShell
        for row in csv.DictReader(f):
            bucket = row["bucket_folder"].strip()
            if not bucket:
                continue
            if bucket not in taxonomy:
                taxonomy[bucket] = {"title": row["bucket_title"].strip(), "subtopics": []}
            subtopic = row.get("subtopic", "").strip()
            if subtopic and subtopic not in taxonomy[bucket]["subtopics"]:
                taxonomy[bucket]["subtopics"].append(subtopic)
    if not taxonomy:
        raise ValueError("taxonomy.csv exists but contains no valid rows.")
    return taxonomy


TAXONOMY_CSV = PENSIEVE_ROOT / "taxonomy.csv"
TAXONOMY = _load_taxonomy(TAXONOMY_CSV)


def bucket_folder_for(title: str) -> str:
    """
    Folder name for a new bucket: next number + title, e.g. 'Ethics and Law' -> '09_Ethics_and_Law'.
    Reuses an existing bucket if one already has that title.
    """
    for folder, meta in TAXONOMY.items():
        if meta["title"].strip().lower() == title.strip().lower():
            return folder
    nums = [int(m.group(1)) for b in TAXONOMY if (m := re.match(r"^(\d+)_", b))]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_") or "Bucket"
    return f"{(max(nums) + 1) if nums else 1:02d}_{slug}"


def add_bucket(title: str) -> str:
    folder = bucket_folder_for(title)
    TAXONOMY.setdefault(folder, {"title": title.strip(), "subtopics": []})
    return folder


def remember_subtopic(bucket: str, subtopic: str) -> None:
    """Add a new subtopic to taxonomy.csv so it appears in the dropdown next time."""
    if bucket not in TAXONOMY or subtopic in TAXONOMY[bucket]["subtopics"]:
        return
    import csv
    TAXONOMY[bucket]["subtopics"].append(subtopic)
    needs_newline = TAXONOMY_CSV.read_bytes()[-1:] not in (b"\n", b"")
    with open(TAXONOMY_CSV, "a", newline="", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        csv.writer(f).writerow([bucket, TAXONOMY[bucket]["title"], subtopic])


DEFAULT_SECTIONS = ["Abstract", "Background", "Research Questions", "Methods", "Results", "Discussion"]

# Semester = term + year. Filename is ordered year_term, e.g. 2026_fall.docx
TERMS = ["Fall", "Spring", "Summer"]
YEAR_MIN = 2025
YEAR_MAX = 2050
# ================================


# Windows-illegal filename chars: \ / : * ? " < > |  -> replace with "-" for folder/file names.
_ILLEGAL = re.compile(r'[\\/:*?"<>|]')


def safe_name(name: str) -> str:
    cleaned = _ILLEGAL.sub("-", name).strip().rstrip(".")
    return cleaned or "untitled"


def semester_slug(sem: str) -> str:
    """
    Accepts a semester string and returns a filename-safe slug.
    Preferred input is 'Term Year' (e.g. 'Fall 2026') -> '2026_fall'.
    Falls back gracefully for any other free text.
    """
    s = sem.strip()
    if not s:
        return "semester"
    parts = s.split()
    # If it looks like 'Term Year' or 'Year Term', normalise to year_term.
    term = next((p for p in parts if p.capitalize() in TERMS), "")
    year = next((p for p in parts if re.fullmatch(r"\d{4}", p)), "")
    if term and year:
        return f"{year}_{term.lower()}"
    # generic fallback
    s = s.lower()
    s = _ILLEGAL.sub("-", s)
    s = re.sub(r"\s+", "_", s)
    return s or "semester"


def entry_key(bucket: str, subtopic: str, semester: str) -> str:
    return f"{bucket}__{safe_name(subtopic)}__{semester_slug(semester)}"


def json_path(bucket: str, subtopic: str, semester: str) -> Path:
    return DATA_DIR / f"{entry_key(bucket, subtopic, semester)}.json"


def doc_path(bucket: str, subtopic: str, semester: str) -> Path:
    return NOTES_DIR / bucket / safe_name(subtopic) / f"{semester_slug(semester)}.docx"


def load_entries(bucket: str, subtopic: str, semester: str) -> list[dict]:
    p = json_path(bucket, subtopic, semester)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return []


def save_entries(bucket: str, subtopic: str, semester: str, entries: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    json_path(bucket, subtopic, semester).write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------- Vault note ----------

def note_from_form(data: dict) -> PaperNote:
    bucket = data["bucket"]
    meta = {
        "title": data.get("title", "").strip(),
        "authors": data.get("authors_full", "").strip(),
        "author_short": data.get("author_short", "").strip(),
        "year": str(data.get("year", "")).strip(),
        "bucket": bucket,
        "bucket_title": TAXONOMY.get(bucket, {}).get("title", ""),
        "subtopic": data.get("subtopic", "").strip(),
        "semester": data.get("semester", "").strip(),
        "doi": data.get("doi", "").strip(),
        "url": data.get("url", "").strip(),
        "zotero_key": data.get("zotero_key", "").strip(),
        "source": "form",
    }
    sections = [Section.from_points(s.get("name", ""), s.get("points", [])) for s in data.get("sections", [])]
    return PaperNote(meta=meta, sections=[s for s in sections if s.lines])


def obsidian_link(path: Path) -> str:
    return "obsidian://open?path=" + quote(str(path.resolve()), safe="")


# ---------- Git (vault auto-push) ----------

GIT_STATUS = {"state": "off" if not GIT_AUTOPUSH else "idle", "message": ""}
_git_lock = threading.Lock()


def _git(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(VAULT.root), *args],
        capture_output=True, text=True, timeout=timeout,
    )


def git_commit_and_push(path: Path, title: str, verb: str = "Add") -> str:
    """Commit the vault (this note plus any other changes) now; push in the background."""
    if not GIT_AUTOPUSH:
        return ""
    if not (VAULT.root / ".git").exists():
        GIT_STATUS.update(state="error", message="Vault is not a git repo, so nothing was pushed.")
        return GIT_STATUS["message"]
    try:
        # Stage everything in the vault, so edits and deletions made in Obsidian go up too
        _git("add", "-A")
        others = [ln for ln in _git("status", "--porcelain").stdout.splitlines()
                  if path.name not in ln]
        msg = f"{verb} note: {title[:70]}" + (f" (+{len(others)} other vault change{'s' if len(others) != 1 else ''})" if others else "")
        res = _git("commit", "-m", msg)
        if res.returncode not in (0, 1):   # 1 = nothing to commit
            GIT_STATUS.update(state="error", message=(res.stderr or res.stdout).strip()[:300])
            return "Commit failed: " + GIT_STATUS["message"]
    except Exception as e:  # noqa: BLE001
        GIT_STATUS.update(state="error", message=str(e))
        return f"Commit failed: {e}"

    def push():
        with _git_lock:
            GIT_STATUS.update(state="pushing", message="Pushing to GitHub…")
            try:
                r = _git("push", timeout=120)
                if r.returncode == 0:
                    GIT_STATUS.update(state="ok", message=f"Pushed at {datetime.now():%H:%M}")
                else:
                    GIT_STATUS.update(state="error",
                                      message="Push failed (saved and committed locally; it will go up with the next save): "
                                              + (r.stderr or r.stdout).strip()[:300])
            except Exception as e:  # noqa: BLE001
                GIT_STATUS.update(state="error", message=f"Push failed: {e}")

    threading.Thread(target=push, daemon=True).start()
    return "Committed · pushing to GitHub"


# ---------- Zotero (local API, read-only) ----------

def _zotero_get(path: str, params: dict) -> list | dict:
    url = f"{ZOTERO_API}{path}?{urlencode(params)}"
    with urlopen(url, timeout=6) as r:   # noqa: S310 - localhost only
        return json.loads(r.read().decode("utf-8"))


def _short_authors(lastnames: list[str]) -> str:
    if not lastnames:
        return ""
    if len(lastnames) == 1:
        return lastnames[0]
    if len(lastnames) == 2:
        return f"{lastnames[0]} and {lastnames[1]}"
    return f"{lastnames[0]} et al."


def zotero_item_to_fields(item: dict) -> dict:
    d = item.get("data", item)
    creators = [c for c in d.get("creators", []) if c.get("creatorType") in ("author", "editor", None)]
    authors = [c for c in creators if c.get("creatorType") == "author"] or creators
    full = [c.get("name") or f"{c.get('firstName', '')} {c.get('lastName', '')}".strip() for c in authors]
    last = [c.get("name") or c.get("lastName", "") for c in authors]
    year = ""
    m = re.search(r"\b(19|20)\d{2}\b", d.get("date", "") or item.get("meta", {}).get("parsedDate", ""))
    if m:
        year = m.group(0)
    doi = d.get("DOI", "")
    if not doi:
        dm = re.search(r"DOI:\s*(10\.\S+)", d.get("extra", ""), re.I)
        doi = dm.group(1) if dm else ""
    return {
        "zotero_key": item.get("key", d.get("key", "")),
        "title": d.get("title", ""),
        "authors_full": "; ".join(a for a in full if a),
        "author_short": _short_authors([n for n in last if n]),
        "year": year,
        "doi": doi,
        "url": d.get("url", ""),
        "item_type": d.get("itemType", ""),
        "publication": d.get("publicationTitle", "") or d.get("bookTitle", "") or d.get("publisher", ""),
    }


def zotero_search(q: str) -> dict:
    if not ZOTERO_ENABLED:
        return {"ok": False, "error": "Zotero lookup is turned off in config.yaml."}
    try:
        items = _zotero_get("/users/0/items/top", {"q": q, "qmode": "titleCreatorYear", "limit": 12})
    except (URLError, TimeoutError, OSError):
        return {"ok": False, "error": "Can't reach Zotero. Is it open, with 'Allow other applications "
                                      "on this computer to communicate with Zotero' turned on?"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"Zotero lookup failed: {e}"}
    results = [zotero_item_to_fields(i) for i in items
               if i.get("data", {}).get("itemType") not in ("note", "attachment", "annotation")]
    return {"ok": True, "results": results}


# ---------- DOCX generation (optional legacy export) ----------

def _add_bullet(doc, text: str) -> None:
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    p = doc.add_paragraph(style="List Paragraph")
    p.add_run(text)
    pPr = p._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId"); numId.set(qn("w:val"), "1")
    numPr.append(ilvl); numPr.append(numId)
    pPr.append(numPr)


def _add_bold_line(doc, text: str) -> None:
    p = doc.add_paragraph(style="Normal")
    p.add_run(text).bold = True


def build_docx(bucket: str, subtopic: str, semester: str, entries: list[dict]) -> Path:
    from docx import Document
    doc = Document()
    doc.add_paragraph(subtopic, style="Heading 2")

    for e in entries:
        title = e.get("title", "").strip()
        author_short = e.get("author_short", "").strip()
        year = str(e.get("year", "")).strip()
        if author_short and year:
            heading = f"{title} ({author_short}, {year})"
        elif year:
            heading = f"{title} ({year})"
        else:
            heading = title
        doc.add_paragraph(heading, style="Heading 3")

        url = e.get("url", "").strip()
        if url:
            doc.add_paragraph(url, style="Normal")
        doi = e.get("doi", "").strip()
        if doi:
            doc.add_paragraph(doi if doi.lower().startswith("doi") else f"DOI: {doi}", style="Normal")

        authors = e.get("authors_full", "").strip()
        if authors:
            p = doc.add_paragraph(style="Normal")
            p.add_run("Authors:").bold = True
            p.add_run(" " + authors)

        for section in e.get("sections", []):
            name = section.get("name", "").strip()
            points = [pt for pt in section.get("points", []) if pt.strip()]
            if not name and not points:
                continue
            if name:
                _add_bold_line(doc, name)
            for pt in points:
                _add_bullet(doc, pt.strip())
            doc.add_paragraph("", style="Normal")

    out = doc_path(bucket, subtopic, semester)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


# ---------- Validation ----------

def taxonomy_payload() -> dict:
    """What the page needs to draw the dropdowns: {folder: {title, subtopics}} in folder order."""
    return {b: {"title": m["title"], "subtopics": list(m["subtopics"])} for b, m in sorted(TAXONOMY.items())}


def validate(data: dict) -> tuple[bool, str]:
    bucket = data.get("bucket", "")
    subtopic = (data.get("subtopic", "") or "").strip()
    semester = (data.get("semester", "") or "").strip()
    title = data.get("title", "").strip()
    year = str(data.get("year", "")).strip()

    new_bucket = (data.get("new_bucket_title", "") or "").strip()
    if new_bucket:
        if not re.search(r"[A-Za-z0-9]", new_bucket):
            return False, "New bucket name needs at least one letter or number."
    elif bucket not in TAXONOMY:
        return False, "Pick a valid bucket."
    # Subtopic may be a known one OR a new free-text subtopic — just require something.
    if not subtopic:
        return False, "Pick or enter a subtopic."
    if not semester:
        return False, "Pick a term and year for the semester."
    if not title:
        return False, "Paper title is required."
    if not year:
        return False, "Year is required."
    if not re.fullmatch(r"(19|20)\d{2}", year):
        return False, "Year must be a 4-digit year (e.g. 2024)."
    url = data.get("url", "").strip()
    if url and not re.match(r"^https?://", url, re.I):
        return False, "URL must start with http:// or https://"
    has_point = any(
        pt.strip()
        for sec in data.get("sections", [])
        for pt in sec.get("points", [])
    )
    if not has_point:
        return False, "Add at least one note point."
    return True, ""


# ---------- HTML ----------

def render_form() -> str:
    taxonomy_js = json.dumps(taxonomy_payload())
    default_sections_js = json.dumps(DEFAULT_SECTIONS)
    term_opts = "".join(f'<option value="{t}">{t}</option>' for t in TERMS)
    this_year = datetime.now().year
    year_opts = "".join(
        f'<option value="{y}"{" selected" if y == this_year else ""}>{y}</option>'
        for y in range(YEAR_MIN, YEAR_MAX + 1)
    )
    zotero_on = "true" if ZOTERO_ENABLED else "false"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pensieve &middot; Add Note</title>
<style>
  :root {{
    --bg:#0f1115; --panel:#181b22; --panel-2:#1f232c; --line:#2a2f3a;
    --text:#e6e8ec; --muted:#9aa3b2; --accent:#7c9cff; --accent-2:#5cd6a8;
    --danger:#ff6b6b; --radius:12px;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:linear-gradient(160deg,#0f1115,#12151c 60%,#0f1115);
    color:var(--text); font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    min-height:100vh; padding:32px 16px 90px; }}
  .wrap {{ max-width:760px; margin:0 auto; }}
  header h1 {{ font-size:22px; margin:0 0 4px; letter-spacing:.2px; }}
  header p {{ color:var(--muted); margin:0 0 24px; font-size:13.5px; }}
  .brain {{ font-size:24px; margin-right:6px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:var(--radius);
    padding:22px; margin-bottom:18px; }}
  label {{ display:block; font-size:12.5px; color:var(--muted); margin:0 0 6px;
    text-transform:uppercase; letter-spacing:.6px; font-weight:600; }}
  .field {{ margin-bottom:16px; }} .field:last-child {{ margin-bottom:0; }}
  input, select, textarea {{ width:100%; background:var(--panel-2); border:1px solid var(--line);
    color:var(--text); border-radius:9px; padding:11px 12px; font:inherit; outline:none;
    transition:border-color .15s, box-shadow .15s; }}
  input:focus, select:focus, textarea:focus {{ border-color:var(--accent);
    box-shadow:0 0 0 3px rgba(124,156,255,.15); }}
  input.invalid, select.invalid {{ border-color:var(--danger); box-shadow:0 0 0 3px rgba(255,107,107,.12); }}
  textarea {{ resize:vertical; min-height:92px; }}
  .row {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .row-3 {{ display:grid; grid-template-columns:1.4fr .8fr; gap:14px; }}
  .hint {{ font-size:12px; color:var(--muted); margin-top:5px; }}
  .hint code {{ background:var(--panel-2); padding:1px 6px; border-radius:4px; }}
  .req::after {{ content:" *"; color:var(--accent); }}
  .section {{ border:1px dashed var(--line); border-radius:10px; padding:14px; margin-bottom:14px;
    background:rgba(255,255,255,.015); }}
  .section-head {{ display:flex; gap:10px; align-items:center; margin-bottom:10px; }}
  .section-head input {{ font-weight:600; }}
  .btn {{ background:var(--accent); color:#0c0f17; border:none; border-radius:9px; padding:11px 18px;
    font:inherit; font-weight:700; cursor:pointer; transition:transform .05s, filter .15s; }}
  .btn:hover {{ filter:brightness(1.08); }} .btn:active {{ transform:translateY(1px); }}
  .btn.secondary {{ background:var(--panel-2); color:var(--text); border:1px solid var(--line); font-weight:600; }}
  .btn.ghost {{ background:transparent; color:var(--accent); border:1px dashed var(--line); font-weight:600; }}
  .btn.tiny {{ padding:6px 10px; font-size:12.5px; border-radius:7px; }}
  .btn.danger {{ background:transparent; color:var(--danger); border:1px solid rgba(255,107,107,.3); }}
  .actions {{ display:flex; gap:12px; align-items:center; margin-top:8px; flex-wrap:wrap; }}
  .points .point-row {{ display:flex; gap:8px; margin-bottom:8px; align-items:flex-start; }}
  .points textarea {{ min-height:44px; }}
  .toast {{ position:fixed; left:50%; bottom:28px; transform:translateX(-50%) translateY(20px);
    background:var(--accent-2); color:#06231a; padding:13px 20px; border-radius:10px; font-weight:700;
    opacity:0; pointer-events:none; transition:all .3s; box-shadow:0 8px 30px rgba(0,0,0,.4); max-width:90%; }}
  .toast.show {{ opacity:1; transform:translateX(-50%) translateY(0); }}
  .toast.err {{ background:var(--danger); color:#2a0606; }}
  .meta {{ font-size:12px; color:var(--muted); }}
  .pathline {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px;
    color:var(--muted); word-break:break-all; }}
  .pathline a, .toast a {{ color:inherit; font-weight:700; }}
  .zot {{ display:flex; gap:8px; }}
  .zot input {{ flex:1; }}
  .zot-results {{ margin-top:8px; border:1px solid var(--line); border-radius:9px; overflow:hidden; display:none; }}
  .zot-item {{ padding:9px 12px; cursor:pointer; border-bottom:1px solid var(--line); background:var(--panel-2); }}
  .zot-item:last-child {{ border-bottom:none; }}
  .zot-item:hover {{ background:#262b36; }}
  .zot-item .t {{ font-weight:600; }}
  .zot-item .s {{ font-size:12.5px; color:var(--muted); }}
  .zot-linked {{ font-size:12.5px; color:var(--accent-2); margin-top:6px; display:none; }}
  .gitline {{ font-size:12px; color:var(--muted); margin-top:6px; }}
  .gitline.err {{ color:var(--danger); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1><span class="brain">&#129504;</span>Pensieve &middot; Add a Note</h1>
    <p>Bucket &rarr; subtopic &rarr; semester, then the paper. Each paper becomes a note in your Obsidian vault.</p>
  </header>

  <div class="card">
    <div class="row">
      <div class="field">
        <label class="req">Bucket</label>
        <select id="bucket"></select>
        <input id="bucket_new" placeholder="New bucket name, e.g. Ethics and Law" style="display:none; margin-top:8px;">
        <div class="hint" id="bucket_hint">Pick one, or choose &ldquo;+ Add new bucket&hellip;&rdquo;.</div>
      </div>
      <div class="field">
        <label class="req">Subtopic</label>
        <select id="subtopic"></select>
        <input id="subtopic_new" placeholder="New subtopic name" style="display:none; margin-top:8px;">
        <div class="hint">Pick one, or choose &ldquo;+ Add new subtopic&hellip;&rdquo; to type your own.</div>
      </div>
    </div>
    <div class="field">
      <label class="req">Semester</label>
      <div class="row">
        <select id="term">{term_opts}</select>
        <select id="year_sem">{year_opts}</select>
      </div>
      <div class="hint">Saved on the note, so you can see what you read each term.</div>
    </div>
  </div>

  <div class="card">
    <div class="field" id="zot-field">
      <label>Find in Zotero (optional)</label>
      <div class="zot">
        <input id="zot-q" placeholder="Search your Zotero library by title, author or year&hellip;">
        <button class="btn secondary" type="button" onclick="zoteroSearch()">Search</button>
      </div>
      <div class="zot-results" id="zot-results"></div>
      <div class="zot-linked" id="zot-linked"></div>
      <input type="hidden" id="zotero_key">
    </div>
    <div class="field">
      <label class="req">Paper title</label>
      <input id="title" placeholder="e.g. Neutral bots probe political bias on social media">
    </div>
    <div class="row-3">
      <div class="field">
        <label>Short author (for heading)</label>
        <input id="author_short" placeholder="e.g. Chen et al.">
      </div>
      <div class="field">
        <label class="req">Year</label>
        <input id="year" placeholder="2021" inputmode="numeric" maxlength="4">
      </div>
    </div>
    <div class="field">
      <label>Full authors (semicolon-separated)</label>
      <input id="authors_full" placeholder="Wen Chen; Diogo Pacheco; Kai-Cheng Yang; Filippo Menczer">
    </div>
    <div class="row">
      <div class="field">
        <label>URL (optional)</label>
        <input id="url" placeholder="https://...">
      </div>
      <div class="field">
        <label>DOI (optional)</label>
        <input id="doi" placeholder="10.1126/science.abp9364">
      </div>
    </div>
  </div>

  <div class="card">
    <label class="req">Notes &mdash; by section</label>
    <div class="hint" style="margin-bottom:14px;">Each section is a bold header; each point a bullet. At least one point required.</div>
    <div id="sections"></div>
    <button class="btn ghost" type="button" onclick="addSection('')">+ Add section</button>
  </div>

  <div class="actions">
    <button class="btn" type="button" onclick="submitNote()">Save note</button>
    <button class="btn secondary" type="button" onclick="resetPaper()">Clear paper fields</button>
    <span id="count" class="meta"></span>
  </div>
  <p class="pathline" id="targetpath"></p>
  <p class="gitline" id="gitline"></p>
</div>

<div class="toast" id="toast"></div>

<script>
let TAXONOMY = {taxonomy_js};
const DEFAULT_SECTIONS = {default_sections_js};

function el(tag, props={{}}, ...kids) {{
  const n = document.createElement(tag);
  Object.entries(props).forEach(([k,v]) => {{
    if (k==='class') n.className=v; else if (k==='html') n.innerHTML=v; else n.setAttribute(k,v);
  }});
  kids.forEach(k => n.append(k));
  return n;
}}

function populateBuckets(selected) {{
  const sel = document.getElementById('bucket');
  const opts = Object.entries(TAXONOMY).map(([b, m]) =>
    '<option value="' + esc(b) + '">' + esc(b.slice(0, 2)) + ' &middot; ' + esc(m.title) + '</option>').join('');
  sel.innerHTML = opts + '<option value="__new__">+ Add new bucket&hellip;</option>';
  if (selected && TAXONOMY[selected]) sel.value = selected;
  else if (!Object.keys(TAXONOMY).length) sel.value = '__new__';
  toggleNewBucket(false);
}}

function isNewBucket() {{ return document.getElementById('bucket').value === '__new__'; }}

// Mirrors bucket_folder_for() in Python, for a preview only (the server decides).
function previewBucketFolder(title) {{
  const t = title.trim().toLowerCase();
  for (const [b, m] of Object.entries(TAXONOMY)) if (m.title.trim().toLowerCase() === t) return b;
  const nums = Object.keys(TAXONOMY).map(b => (b.match(/^(\\d+)_/)||[])[1]).filter(Boolean).map(Number);
  const slug = title.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_+|_+$/g, '') || 'Bucket';
  return String(nums.length ? Math.max(...nums) + 1 : 1).padStart(2, '0') + '_' + slug;
}}

function toggleNewBucket(focus) {{
  const box = document.getElementById('bucket_new');
  const hint = document.getElementById('bucket_hint');
  const isNew = isNewBucket();
  box.style.display = isNew ? 'block' : 'none';
  if (isNew) {{
    const t = box.value.trim();
    hint.innerHTML = t ? 'Folder: <code>' + esc(previewBucketFolder(t)) + '</code>. Added to your bucket list when you save.'
                       : 'Name the bucket, then add its first subtopic.';
    if (focus) box.focus();
  }} else {{
    hint.innerHTML = 'Pick one, or choose &ldquo;+ Add new bucket&hellip;&rdquo;.';
  }}
}}

function populateSubtopics(selected) {{
  const bucket = document.getElementById('bucket').value;
  const sel = document.getElementById('subtopic');
  const known = ((TAXONOMY[bucket]||{{}}).subtopics||[]).map(s =>
    '<option value="'+esc(s)+'">'+esc(s)+'</option>').join('');
  sel.innerHTML = known + '<option value="__new__">+ Add new subtopic&hellip;</option>';
  if (selected) sel.value = selected;
  toggleNewSubtopic(!isNewBucket());
}}

function toggleNewSubtopic(focus=true) {{
  const sel = document.getElementById('subtopic');
  const box = document.getElementById('subtopic_new');
  const isNew = sel.value === '__new__';
  box.style.display = isNew ? 'block' : 'none';
  if (isNew && focus) box.focus();
}}

function currentSubtopic() {{
  const sel = document.getElementById('subtopic');
  if (sel.value === '__new__') return document.getElementById('subtopic_new').value.trim();
  return sel.value;
}}

function currentSemester() {{
  const term = document.getElementById('term').value;
  const year = document.getElementById('year_sem').value;
  return (term && year) ? (term + ' ' + year) : '';
}}

function addSection(name, points=['']) {{
  const wrap = document.getElementById('sections');
  const sec = el('div', {{class:'section'}});
  const head = el('div', {{class:'section-head'}});
  const nameInput = el('input', {{placeholder:'Section name (e.g. Methods)', value:name||''}});
  nameInput.classList.add('sec-name');
  const del = el('button', {{class:'btn tiny danger', type:'button'}}); del.textContent='Remove section';
  del.onclick = () => sec.remove();
  head.append(nameInput, del);
  const ptsWrap = el('div', {{class:'points'}});
  sec.append(head, ptsWrap);
  const addPtBtn = el('button', {{class:'btn tiny ghost', type:'button'}}); addPtBtn.textContent='+ point';
  addPtBtn.onclick = () => addPoint(ptsWrap, '');
  sec.append(addPtBtn);
  wrap.append(sec);
  points.forEach(p => addPoint(ptsWrap, p));
}}

function addPoint(ptsWrap, text) {{
  const row = el('div', {{class:'point-row'}});
  const ta = el('textarea', {{placeholder:'One point / note...'}});
  ta.value = text || '';
  const rm = el('button', {{class:'btn tiny danger', type:'button'}}); rm.innerHTML='&times;';
  rm.onclick = () => row.remove();
  row.append(ta, rm);
  ptsWrap.append(row);
}}

function collect() {{
  const sections = [];
  document.querySelectorAll('#sections .section').forEach(sec => {{
    const name = sec.querySelector('.sec-name').value.trim();
    const points = [...sec.querySelectorAll('textarea')].map(t=>t.value.trim()).filter(Boolean);
    if (name || points.length) sections.push({{name, points}});
  }});
  return {{
    bucket: isNewBucket() ? '' : document.getElementById('bucket').value,
    new_bucket_title: isNewBucket() ? document.getElementById('bucket_new').value.trim() : '',
    subtopic: currentSubtopic(),
    semester: currentSemester(),
    title: document.getElementById('title').value.trim(),
    author_short: document.getElementById('author_short').value.trim(),
    year: document.getElementById('year').value.trim(),
    authors_full: document.getElementById('authors_full').value.trim(),
    url: document.getElementById('url').value.trim(),
    doi: document.getElementById('doi').value.trim(),
    zotero_key: document.getElementById('zotero_key').value.trim(),
    sections
  }};
}}

function esc(s) {{
  return String(s||'').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

let ZOT_RESULTS = [];
async function zoteroSearch() {{
  const q = document.getElementById('zot-q').value.trim();
  const box = document.getElementById('zot-results');
  if (!q) return;
  box.style.display = 'block';
  box.innerHTML = '<div class="zot-item"><span class="s">Searching Zotero&hellip;</span></div>';
  try {{
    const res = await fetch('/zotero?' + new URLSearchParams({{q}}));
    const out = await res.json();
    if (!out.ok) {{ box.innerHTML = '<div class="zot-item"><span class="s">' + esc(out.error) + '</span></div>'; return; }}
    ZOT_RESULTS = out.results;
    if (!ZOT_RESULTS.length) {{ box.innerHTML = '<div class="zot-item"><span class="s">No matches.</span></div>'; return; }}
    box.innerHTML = ZOT_RESULTS.map((r, i) =>
      '<div class="zot-item" onclick="pickZotero(' + i + ')"><div class="t">' + esc(r.title) + '</div>' +
      '<div class="s">' + esc(r.author_short || 'Unknown author') + (r.year ? ' &middot; ' + esc(r.year) : '') +
      (r.publication ? ' &middot; ' + esc(r.publication) : '') + '</div></div>').join('');
  }} catch (e) {{
    box.innerHTML = '<div class="zot-item"><span class="s">Zotero lookup failed.</span></div>';
  }}
}}

function pickZotero(i) {{
  const r = ZOT_RESULTS[i];
  const set = (id, v) => {{ if (v) document.getElementById(id).value = v; }};
  set('title', r.title); set('author_short', r.author_short); set('year', r.year);
  set('authors_full', r.authors_full); set('doi', r.doi);
  if (/^https?:/i.test(r.url||'')) set('url', r.url);
  document.getElementById('zotero_key').value = r.zotero_key || '';
  document.getElementById('zot-results').style.display = 'none';
  const linked = document.getElementById('zot-linked');
  linked.textContent = 'Linked to Zotero item ' + (r.zotero_key||'') + ' (fields filled in; edit freely).';
  linked.style.display = 'block';
}}

async function pollGit(times) {{
  try {{
    const out = await (await fetch('/git-status')).json();
    const line = document.getElementById('gitline');
    line.textContent = out.state === 'off' ? '' : out.message;
    line.className = 'gitline' + (out.state === 'error' ? ' err' : '');
    if (out.state === 'pushing' && times > 0) setTimeout(() => pollGit(times - 1), 1500);
  }} catch (e) {{}}
}}

function mark(id, ok) {{
  const e = document.getElementById(id);
  if (e) e.classList.toggle('invalid', !ok);
}}

function clientValidate(d) {{
  let firstErr = '';
  ['bucket_new','subtopic','subtopic_new','term','year_sem','title','year','url'].forEach(id => mark(id,true));
  if (isNewBucket() && !d.new_bucket_title) {{ mark('bucket_new',false); firstErr = 'Name the new bucket.'; }}
  if (!d.subtopic) {{
    mark('subtopic',false); mark('subtopic_new',false);
    firstErr = firstErr||'Pick or enter a subtopic.';
  }}
  if (!d.semester) {{ mark('term',false); mark('year_sem',false); firstErr = firstErr||'Pick a term and year.'; }}
  if (!d.title) {{ mark('title',false); firstErr = firstErr||'Paper title is required.'; }}
  if (!/^(19|20)\\d{{2}}$/.test(d.year)) {{ mark('year',false); firstErr = firstErr||'Year must be a 4-digit year.'; }}
  if (d.url && !/^https?:\\/\\//i.test(d.url)) {{ mark('url',false); firstErr = firstErr||'URL must start with http(s)://'; }}
  const hasPoint = d.sections.some(s => s.points.length);
  if (!hasPoint) firstErr = firstErr||'Add at least one note point.';
  return firstErr;
}}

function toast(msg, isErr) {{
  const t = document.getElementById('toast');
  t.innerHTML = msg; t.className = 'toast show' + (isErr?' err':'');
  setTimeout(() => t.className='toast', 3400);
}}

async function submitNote() {{
  const data = collect();
  const err = clientValidate(data);
  if (err) {{ toast(err, true); return; }}
  const res = await fetch('/save', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(data)}});
  const out = await res.json();
  if (out.ok) {{
    if (out.taxonomy) {{
      TAXONOMY = out.taxonomy;
      document.getElementById('bucket_new').value = '';
      populateBuckets(out.bucket);
      populateSubtopics(out.subtopic);
    }}
    toast((out.new_bucket ? 'New bucket added &middot; ' : '') +
          (out.action === 'merged' ? 'Added to existing note' : 'Saved to vault') +
          (out.git ? ' &middot; ' + esc(out.git) : ''));
    document.getElementById('targetpath').innerHTML =
      (out.action === 'merged' ? 'Updated: ' : 'Wrote: ') + esc(out.note_path) +
      ' &middot; <a href="' + out.obsidian + '">Open in Obsidian</a>';
    resetPaper();
    refreshContext();
    pollGit(40);
  }} else {{
    toast(out.error || 'Something went wrong', true);
  }}
}}

function resetPaper() {{
  ['title','author_short','year','authors_full','url','doi','zotero_key','zot-q'].forEach(id => {{
    const e=document.getElementById(id); e.value=''; e.classList.remove('invalid');
  }});
  document.getElementById('zot-results').style.display = 'none';
  document.getElementById('zot-linked').style.display = 'none';
  document.getElementById('sections').innerHTML='';
  DEFAULT_SECTIONS.forEach(s => addSection(s));
}}

async function refreshContext() {{
  if (isNewBucket()) {{ document.getElementById('count').textContent = ''; return; }}
  const d = {{bucket:document.getElementById('bucket').value,
             subtopic:currentSubtopic(),
             semester:currentSemester()}};
  const qs = new URLSearchParams(d).toString();
  const res = await fetch('/context?' + qs);
  const out = await res.json();
  document.getElementById('count').textContent =
    (out.count!=null ? out.count + ' papers in this subtopic/semester.' : '');
}}

document.getElementById('subtopic').addEventListener('change', () => {{ toggleNewSubtopic(); refreshContext(); }});
document.getElementById('subtopic_new').addEventListener('input', refreshContext);
document.getElementById('term').addEventListener('change', refreshContext);
document.getElementById('year_sem').addEventListener('change', refreshContext);
document.getElementById('bucket').addEventListener('change', () => {{ toggleNewBucket(true); populateSubtopics(); refreshContext(); }});
document.getElementById('bucket_new').addEventListener('input', () => toggleNewBucket(false));

document.getElementById('zot-q').addEventListener('keydown', e => {{ if (e.key === 'Enter') {{ e.preventDefault(); zoteroSearch(); }} }});
if (!{zotero_on}) document.getElementById('zot-field').style.display = 'none';

populateBuckets();
populateSubtopics();
resetPaper();
refreshContext();
pollGit(0);
</script>
</body>
</html>"""


# ---------- server ----------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, render_form().encode("utf-8"))
        elif parsed.path == "/context":
            qs = parse_qs(parsed.query)
            bucket = (qs.get("bucket") or [""])[0]
            subtopic = (qs.get("subtopic") or [""])[0]
            semester = (qs.get("semester") or [""])[0]
            count = None
            if bucket and subtopic and semester:
                count = VAULT.count(bucket, subtopic, semester)
            self._send(200, json.dumps({"count": count}).encode(), "application/json")
        elif parsed.path == "/zotero":
            q = (parse_qs(parsed.query).get("q") or [""])[0].strip()
            out = zotero_search(q) if q else {"ok": True, "results": []}
            self._send(200, json.dumps(out).encode(), "application/json")
        elif parsed.path == "/git-status":
            self._send(200, json.dumps(GIT_STATUS).encode(), "application/json")
        else:
            self._send(404, b"Not found")

    def do_POST(self):  # noqa: N802
        if urlparse(self.path).path != "/save":
            self._send(404, b"Not found")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            ok, msg = validate(data)
            if not ok:
                self._send(200, json.dumps({"ok": False, "error": msg}).encode(), "application/json")
                return
            new_bucket_title = (data.pop("new_bucket_title", "") or "").strip()
            new_bucket = False
            if new_bucket_title:
                new_bucket = bucket_folder_for(new_bucket_title) not in TAXONOMY
                data["bucket"] = add_bucket(new_bucket_title)
            bucket, subtopic, semester = data["bucket"], data["subtopic"].strip(), data["semester"]
            data["subtopic"] = subtopic
            data["_saved_at"] = datetime.now().isoformat(timespec="seconds")

            # 1. The vault note (source of truth)
            note_path, action = VAULT.save(note_from_form(data))
            remember_subtopic(bucket, subtopic)

            # 2. Backup log + optional legacy .docx
            entries = load_entries(bucket, subtopic, semester)
            entries.append(data)
            save_entries(bucket, subtopic, semester, entries)
            if WRITE_DOCX:
                build_docx(bucket, subtopic, semester, entries)

            # 3. Commit + push the vault
            git_msg = git_commit_and_push(note_path, data.get("title", ""), "Update" if action == "merged" else "Add")

            self._send(200, json.dumps({
                "ok": True, "action": action,
                "note_path": str(note_path.relative_to(VAULT.root)),
                "obsidian": obsidian_link(note_path),
                "git": git_msg,
                "bucket": bucket, "subtopic": subtopic, "new_bucket": new_bucket,
                "taxonomy": taxonomy_payload(),
            }).encode(), "application/json")
        except Exception as e:  # noqa: BLE001
            self._send(200, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")

    def log_message(self, *args):
        pass


def main():
    print("=" * 60)
    print("  Pensieve Note Form")
    print("=" * 60)
    print(f"  Repo root : {PENSIEVE_ROOT}")
    print(f"  Vault     : {VAULT.root}")
    print(f"  Git push  : {'on' if GIT_AUTOPUSH else 'off'}  |  Zotero: {'on' if ZOTERO_ENABLED else 'off'}"
          f"  |  Legacy .docx: {'on' if WRITE_DOCX else 'off'}")
    if not VAULT.root.exists():
        print("  NOTE: vault folder doesn't exist yet; it will be created on first save.")
        print("        Set vault.path in config.yaml to point at your Obsidian vault.")
    url = f"http://127.0.0.1:{PORT}"
    print(f"\n  Open: {url}")
    print("  Leave this window open. Press Ctrl+C to stop.\n")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
