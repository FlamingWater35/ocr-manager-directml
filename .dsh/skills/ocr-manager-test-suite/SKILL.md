---
name: ocr-manager-test-suite
description: Run the OCR Manager test suite correctly in this checkout. Use before running any pytest command, when a test run fails with PermissionError on a temp directory, when tests seem to hang for over an hour, or when deciding which subset of the 97 test modules to run for a change.
---

# Running the OCR Manager tests

`AGENTS.md` documents the commands for a normal checkout. This checkout differs
in three ways that break those commands, and getting them wrong wastes a lot of
time. Read this before running pytest.

## The interpreter is `.conda`, not `.venv`

There is **no `.venv`** in this checkout, so every `.venv\Scripts\python`
command in `AGENTS.md` fails. The project interpreter is:

```powershell
.\.conda\python.exe        # Python 3.12.13, PySide6 6.12.0, pytest 9.2.0
```

`where.exe python` finds a *different* Python (3.14.6, from miniconda) that
does not have PySide6. Do not use it.

## Temp directories need the harness

Running pytest directly fails in this environment with:

```
PermissionError: [WinError 5] Access is denied: '...pytest-of-Admin'
```

This is a sandbox/DACL artifact, **not a repository defect**: pytest creates its
base temp directory with mode `0o700`, which on Windows becomes an owner-only
DACL that this session's token cannot enumerate. Measured: a directory made with
`os.mkdir(p, 0o700)` cannot be listed; the same one made with the default mode
can.

`.tmp/run_pytest.py` (git-ignored, local only) patches `os.mkdir` to force mode
`0o777` before importing pytest, and puts the repo root on `sys.path`. Always
run through it:

```powershell
# The basetemp directory must already exist and must be new for each run.
New-Item -ItemType Directory -Force .tmp\pt1 | Out-Null
$env:QT_QPA_PLATFORM = "offscreen"
.\.conda\python.exe .tmp\run_pytest.py tests\ui -q --basetemp=.tmp\pt1 -p no:cacheprovider
```

Rules that save a re-run:

* **`--basetemp` must be a fresh directory.** Reusing one raises
  `PermissionError: [WinError 5]` during pytest's own teardown. Use a new name
  (`pt1`, `pt2`, …) or delete the old one first.
* **`-p no:cacheprovider`** keeps a `.pytest_cache` out of the tree.
* **`QT_QPA_PLATFORM=offscreen`** is required for anything that builds a widget.
  Without it, `tests/ui` fails at the first `QApplication`.
* `--basetemp` paths are resolved relative to the repo root.

## Which modules to run

`pytest.ini` sets `testpaths = tests` and a **900 s** timeout. There are 70
modules under `tests/` and 27 under `tests/ui/`.

| Change touches | Run |
|---|---|
| a view or widget | `tests\ui` (about 80 s) |
| the OCR pipeline | `tests\test_label_*.py`, `tests\test_run_job.py`, `tests\test_cross_platform.py` |
| a `core/` domain module | that module's own test, plus `tests\test_cross_platform.py` |
| packaging or the workflow | `tests\test_artifact_names.py`, `tests\test_find_iscc.py` |
| anything at all, before committing | `tests -m "not slow"` |

The full non-slow suite takes **20-25 minutes** (measured: 1402.90 s for 4107
tests). Start it as a background job and keep working; do not block on it.

## The four modules that take over an hour

`tests\test_label_boundaries.py`, `test_label_frame_identity.py`,
`test_label_sampling.py` and `test_label_progress.py` are slow by design — the
phase-4 boundary sweep seeks with a fresh ffmpeg per seek. `AGENTS.md` says so
and it is accurate: **`test_label_boundaries.py` alone runs well over an hour.**
Never start one casually, and never wait on one inline. If a change could
affect label boundaries, say so and let the user decide when to run it.

`test_label_progress.py` is the exception in practice — it passes in seconds
because its heavy phases are monkeypatched. Check the file before assuming.

## Fixtures and conventions

* **pytest-qt is deliberately not installed.** There is no `qtbot`. Use the
  session-scoped `qapp` fixture from `tests/ui/conftest.py`, and pump the loop
  with `QApplication.processEvents()` (the `settle()` helper in the UI modules).
  `QTest.qWait` is the one pump that re-raises a slot's exception instead of
  routing it to the excepthook, so tests about error reporting must not use it.
* **`make_window` and `controller` are not in conftest.** They are module-level
  fixtures in `tests/ui/test_main_window.py` and `tests/ui/test_run_view.py`. A
  new UI test module must declare its own, or import them explicitly.
* **Test modules import each other** (`from test_detect_crop import ...`). This
  works because `tests/` has no `__init__.py`. Do not add one.
* **`tests/ui/conftest.py` has an autouse fixture that sets
  `OCR_MANAGER_UPDATE_CHECK=0`**, so no test reaches GitHub. A test that wants a
  real `UpdateChecker` must pass `enabled=True` explicitly.
* Media is synthesized with ffmpeg. Tests needing the git-ignored `test_media/`
  clips carry `needs_real_media` and skip cleanly when absent.

## Verifying a test actually catches the bug

A passing test proves nothing until you have seen it fail. The pattern that has
caught two real mistakes in this repository:

1. Run the new test — it passes.
2. Temporarily revert the fix (or disable the line under test), by editing the
   file with Python so the encoding survives.
3. Run again — confirm the expected tests **fail**.
4. Restore the fix and run once more.

Never round-trip source through a PowerShell `-replace` or `Set-Content`: it
writes a BOM and mangles non-ASCII (`↑` became mojibake once). Use Python:

```powershell
.\.conda\python.exe -c "from pathlib import Path; p = Path('app/x.py'); p.write_text(p.read_text(encoding='utf-8').replace('old', 'new', 1), encoding='utf-8', newline='\n')"
```
