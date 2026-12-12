# 📝 Note Generator

A small local web form for adding research-paper notes to Pensieve. Each paper you enter becomes one
markdown note in an **Obsidian vault**. You can pre-fill the paper's details from **Zotero**, and the
form can commit and push the vault to GitHub on every save, so there's no separate upload step.

---

## Quick start

```bash
python scripts/note_form.py
```

…or double-click **`Note Generator.bat`** in the project root. Your browser opens at
`http://127.0.0.1:8765`. Leave the terminal window open while using it; press **Ctrl+C** (or close it)
to stop.

> **Dependencies:** `pyyaml`, plus `python-docx` if `form.write_docx` is on. Both are in `requirements.txt`.

---

## One-time setup

All settings live in `config.yaml`.

### 1. Point the form at your vault

```yaml
vault:
  path: "C:\\Users\\you\\Documents\\pensieve-vault"   # empty = data/vault inside this project
  papers_folder: "Papers"
  git_autopush: false
```

The folder can be empty. In Obsidian, choose **Open folder as vault** and pick it.

> Keep the vault **outside OneDrive/Dropbox** if it's a git repo: cloud sync can corrupt the `.git`
> folder. GitHub is the backup.

### 2. (Optional) Push to GitHub on every save

1. Make the vault a git repo with a GitHub remote, and do one manual `git push` so your credentials are saved.
2. Set `git_autopush: true`.

Each save then commits everything that's changed in the vault (the new note, plus any edits or
deletions you made in Obsidian) and pushes in the background. A line under the Save button shows
"Pushed at 14:02", or the error if a push fails. If you're offline, the note is still saved and
committed locally, and it goes up with the next save.

### 3. (Optional) Zotero lookup

```yaml
zotero:
  enabled: true
  local_api: "http://localhost:23119/api"
```

This needs Zotero 7 or later, **open**, with *Settings → Advanced → "Allow other applications on this
computer to communicate with Zotero"* ticked. Type a title, author or year into **Find in Zotero**, then
click a result. Title, authors, year, DOI and URL are filled in, and the note is linked to the Zotero
item (a `zotero_key` property plus an "Open in Zotero" link). Lookup is read-only; nothing in Zotero is changed.

### 4. Move your existing notes into the vault (once)

```bash
python scripts/migrate_to_vault.py           # dry run: shows what would happen
python scripts/migrate_to_vault.py --write   # writes the notes
```

This reads both your form entries (`data/_form_entries/*.json`) and any hand-written `.docx` notes
under `data/inbox/notes/`:
- One note is created per paper (per Heading 3 in the docs).
- Word docs that the form generated are skipped, because their JSON is imported instead.
- The same paper found in two places is merged into one note.
- Text sitting under a theme heading but outside any paper heading is kept in `_Unsorted/` in the vault.
- A report is written to `data/_local/migration_report.md`. Nothing in `data/` is changed.

It also tidies the old notes:
- Folder and subtopic names that differ only in spacing, hyphens or capitals (`04_Social Network_…`
  vs `04_Social_Network_…`) are matched to `taxonomy.csv`.
- A Heading 3 that is a URL or DOI is attached to the paper above it.
- A Heading 3 that matches a subtopic name is treated as a subtopic heading.
- A Heading 3 with no year and nothing under it is skipped (and listed in the report).
- Pasted citations (`Surname, A. (2022) "Title," in …`) and `Title, Author & Author, 2021` headings are split properly.

Anything specific to your notes goes under `migration:` in `config.yaml`: semester names for old docs,
subtopic renames, a single subtopic for a whole doc, and whether to add new subtopics to the form.
There's a commented example in `config.yaml`.

It's safe to re-run: notes are matched by paper, so a second run merges into existing notes instead
of duplicating them.

---

## What the form captures

| Field | Notes |
|-------|-------|
| **Bucket** | Top-level folder. Presets come from `taxonomy.csv`, or choose "+ Add new bucket…": it gets the next number (e.g. `09_Ethics_and_Law`) and is saved to `taxonomy.csv` along with its first subtopic. |
| **Subtopic** | Pick a preset, or "+ Add new subtopic…". New subtopics are saved to `taxonomy.csv` for next time. |
| **Semester** | Term + year, stored on the note. |
| **Find in Zotero** | Optional. Fills in the fields below and links the note to the Zotero item. |
| **Paper title** | Required. |
| **Short author** | e.g. `Chen et al.`; used in the file name and byline. |
| **Year** | Required, 4 digits. |
| **Full authors** | Semicolon-separated. |
| **URL / DOI** | Optional. |
| **Notes** | Sections (headers) each with bullet points. At least one point is required. |

---

## What it writes

On **Save**:

1. **A vault note** (the source of truth):
   ```
   <vault>/Papers/<bucket>/<subtopic>/<Author Year - Title>.md
   ```
   If a note for the same paper already exists, the new sections are **added to it** instead of creating
   a duplicate. The toast says "Added to existing note", and an **Open in Obsidian** link appears under
   the Save button.
2. **A git commit + push** of the vault (this note plus any other changes), if `git_autopush` is on.
3. **A backup log entry** in `data/_form_entries/<bucket>__<subtopic>__<year>_<term>.json`.
4. **The legacy `.docx`** for that subtopic/semester, if `form.write_docx` is on. This keeps the
   older `.docx`-based search pipeline fed during the transition.

### Note format

```markdown
---
type: paper
pensieve_id: chen-2021-neutral-bots-probe-political-bias-on
title: Neutral bots probe political bias on social media
authors: [Wen Chen, Diogo Pacheco, Filippo Menczer]
author_short: Chen et al.
year: 2021
bucket: 01_Example_Bucket
subtopic: Bots and Audits
semester: Fall 2026
doi: 10.1038/s41467-021-25738-6
zotero_key: ABCD1234
tags: [pensieve/paper]
---
# Neutral bots probe political bias on social media

**Chen et al. (2021)** · [DOI](https://doi.org/...) · [Zotero](zotero://select/library/items/ABCD1234)

## Summary

## Notes
### Methods
- Drifter bots seeded with news accounts

## Cards
```

- **Properties** (the block between `---` lines) show up in Obsidian's Properties panel, and you can
  filter and sort by them.
- **`## Notes`** is yours. Edit freely in Obsidian.
- **`## Summary`** and **`## Cards`** are reserved for Pensieve to fill in later (LLM summaries and
  Anki flashcards). You can edit them too.

---

## Customising the taxonomy

Edit **`taxonomy.csv`** in the project root:

```csv
bucket_folder,bucket_title,subtopic
01_My_Research_Area,My Research Area,Subtopic A
01_My_Research_Area,My Research Area,Subtopic B
02_Another_Area,Another Area,Subtopic C
```

| Column | Description |
|--------|-------------|
| `bucket_folder` | Folder name in the vault (e.g. `01_Platform_Design`) |
| `bucket_title` | Display name shown in the form dropdown |
| `subtopic` | Preset subtopic, which is also the subfolder name |

Other tunables near the top of `scripts/note_form.py`: `TERMS`, `YEAR_MIN`, `YEAR_MAX` and
`DEFAULT_SECTIONS`. The port is `form.port` in `config.yaml`.

---

## Notes & design choices

- **The vault is the source of truth.** Fix typos directly in Obsidian. The JSON log and `.docx` files
  are backups/exports.
- **File names** are `Surname Year - Title.md`, with characters that Windows or Obsidian links can't
  handle replaced by `-`. The full title is kept in the note's properties.
- **Repo root detection.** The script walks up from its own location looking for `config.yaml`.

---

## Optional: quick-launch on Windows

- **Taskbar/Start:** right-click `Note Generator.bat` → *Create shortcut*, then pin the shortcut to the
  taskbar or Start.
- **Windows search:** drop a shortcut into
  `%AppData%\Microsoft\Windows\Start Menu\Programs` and rename it (e.g. "Pensieve Note Form") so it
  appears when you press the Windows key and type.
- **Browser bookmark:** bookmark `http://127.0.0.1:8765`, but remember the server must be running first.
