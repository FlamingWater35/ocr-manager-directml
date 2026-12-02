---
name: ocr-manager-release
description: Commit, version-bump or release OCR Manager. Use when writing a commit message in this repository, when bumping app/version.py, when tagging a release or debugging the GitHub Actions release workflow, when the artifact names or release title need to change, or when the user asks to push changes.
---

# Committing and releasing OCR Manager

## Commit messages

`AGENTS.md` has the template and it is followed strictly here. A message is a
record of a measurement, not a list of touched files — `git show` already prints
the diff.

```
type(scope): imperative summary, at most 72 characters, no full stop

One paragraph naming the symptom and the measurement that localised it. Quote
the real numbers -- a timing, a score, a box, a test count -- because the next
reader cannot re-derive them. If the change fixes something, say what it did
before ("both clips returned box=None", "the bar froze for 34 s").

* One bullet per independent cause, when there are several. Open with the
  claim, then the evidence, then the fix. Wrap at 78 columns.

Also: unrelated side fixes go last, in one paragraph, prefixed "Also:".

Result: the verification, as numbers -- "4107 passed, 19 skipped, 0 failed".
```

Rules the template encodes:

* `type` is one of `feat`, `fix`, `perf`, `test`, `ci`, `chore`, `docs`,
  `refactor`. The scope is the layer (`ui`, `detect`, `jobs`, `project`,
  `packaging`, `videocr`) and is omitted when repository-wide.
* The subject is a **claim**, not a filename: "give the proof OCR a real
  progress bar" says what the user gets.
* Body lines wrap at 78 columns, hard limit 80.
* Numbers over adjectives: "frozen for half a minute", not "slow".
* **One commit, one concern.** Two unrelated subjects belong in two commits —
  a feature and a version bump are always two.
* ASCII only. Write an em dash as `--`. Non-ASCII is allowed only inside a
  quoted literal from the UI (`"Loading frame…"`).

### Writing the file without a BOM

`Out-File -Encoding utf8` and `Set-Content` prepend a BOM on PowerShell 5.1.
Write the message with Python and verify before committing:

```powershell
.\.conda\python.exe -c @"
from pathlib import Path
Path('.tmp/msg.txt').write_text('''feat(ui): ...''', encoding='utf-8', newline='\n')
b = Path('.tmp/msg.txt').read_bytes()
print('BOM:', b[:3], 'ascii:', all(c < 128 for c in b))
for i, line in enumerate(b.decode('utf-8').split('\n')):
    if len(line) > 80: print('LONG', i + 1, len(line))
"@
git commit -F .tmp\msg.txt
```

Check the subject length too (at most 72). Verify after committing with
`git log -1 --format=%B`.

## Version bumps

`app/version.py` is **the single source**: a release tag `vX.Y.Z` that does not
match it fails CI. `pyproject.toml` carries the same number and must be bumped
with it.

```powershell
.\.conda\python.exe -c "from pathlib import Path; [p.write_text(p.read_text(encoding='utf-8').replace('3.1.1', '3.1.2'), encoding='utf-8', newline='\n') for p in (Path('app/version.py'), Path('pyproject.toml'))]"
.\.conda\python.exe -m app --version        # must print the new number
```

Version-sensitive tests: `tests/test_runtime_startup.py` compares `--version`
against `__version__`, `tests/ui/test_updates.py` uses `__version__` as its
"nothing newer" case, and `tests/test_artifact_names.py` pins the artifact stem.
Old version literals in those modules are comparison inputs, not the build
version — do not "fix" them.

## The release workflow

Triggered by a `v*` tag. Read from **the commit the tag points at**, so a fix
pushed after a tag does not change that tag's run; re-point the tag or cut a new
one.

Order: check tag vs `app/version.py` → build the Windows bundle → smoke tests
(`--version`, `--self-test`, `--ocr-smoke`, `--download-models`,
`--quit-after 3`) → publish the GitHub Release with the artifacts and
`SHA256SUMS.txt`.

Facts that have caused real failures:

* `--download-models` fetches 13 files (~221 MB). It broke once with
  `NameError: name 'LangRec' is not defined` — a name used in
  `videocr/ocr_engine.py`'s tier loop that the function never imported. It only
  fires on the PP-OCRv6 tier entries, so the nine language models succeeded
  first. `tests/test_model_download.py` pins it.
* `--ocr-smoke` reports `"exact": false` on a runner without a DML device
  (`DMLProviderFactoryCreator::CreateFromDeviceOptions No devices detected`)
  and that is expected, not a failure.
* Artifact names come from `packaging/build.py::artifact_stem`:
  `ocr-manager-directml-v<version>-windows.exe` / `.zip`.
  `tests/test_artifact_names.py` pins the stem, the workflow globs and the
  README rows.

## Pushing

`git push` from this sandbox **fails** on the credential helper:

```
sh.exe: *** fatal error - couldn't create signal pipe, Win32 error 5
fatal: could not read Username for 'https://github.com'
```

A `danger-full-access` escalation was offered once and rejected, so do not
re-request it. `git -c http.sslBackend=openssl ls-remote origin` does work for
reads. Leave the push to the user and say so plainly at the end of the turn,
listing the commits that are waiting.

## Repository facts worth knowing

* `.gitignore` ignores `*.md` with exceptions only for `README.md` and
  `AGENTS.md`. Project skills under `.dsh/skills/` are therefore ignored too —
  that is fine for local tooling, but say so if the user expects them committed.
* `bin/`, `models/`, `.venv/`, `.tmp/`, `.build-cache/`, `test_media/` are
  ignored and must never be committed.
* `.github/readme/GUI.jpg` is the README screenshot and *is* tracked.
* There is no linter or formatter configured (no ruff/black/mypy/isort), and
  none is installed in CI. Match the surrounding code: 4-space indent,
  `from __future__ import annotations` in newer modules,
  `logger = logging.getLogger(__name__)`. There is no hard line-length limit —
  long explanatory comments run past 100 columns on purpose.
