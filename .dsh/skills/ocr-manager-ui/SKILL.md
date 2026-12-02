---
name: ocr-manager-ui
description: Build or change a screen, widget, panel, dialog or painted surface in OCR Manager (the PySide6 app). Use when adding or editing anything under app/views/, app/widgets/, app/theme/, or app/main_window.py, when a new button or label needs to match the existing design, when drawing with QPainter, or when deciding where a new control belongs.
---

# Changing the OCR Manager UI

The design system is small and consistent, and several of its rules are enforced
by tests. Follow them and a change looks native; guess and it will look foreign
even when it works.

## Layering: the one rule that breaks the suite

`app/views/**` and `app/main_window.py` **must not import `core` or `videocr`**.
A bare `import videocr` is the single exception the check allows. Everything a
view needs from the domain comes through a non-view app module
(`app.controller`, `app.engine`, `app.imaging`, `app.state_text`,
`app.run_snapshot`, …).

Pinned by `tests/ui/test_main_window.py::test_views_import_no_core_modules`,
which AST-scans the files. This is checked by tests, so treat it as a
specification.

The converse also holds: `core/` and `videocr/` import no Qt at all. If a domain
module needs to notify the UI, it takes a callback or returns a dataclass.

`ProjectController` is the only object that mutates the model, and it does so on
the GUI thread. Views read through it and call its commands.

## Never block the GUI thread on a frame

A frame is expensive: a 4K seek plus decode costs **0.33 s**, and several times
that while a run is using the machine. A view never decodes; it asks:

```python
frame = controller.frame(name, time)          # numpy array or None
if frame is None:
    controller.request_frames(name, [time])   # asynchronous; frame_ready follows
```

`frame()` answers `None` for three different situations, and telling them apart
is what makes a placeholder honest:

| question | method | means |
|---|---|---|
| is it cached? | `frame(name, t) is not None` | draw it |
| still coming? | `frame_pending(name, t)` | draw a spinner |
| never coming? | `frame_unavailable(name, t)` | say so, draw no spinner |

A spinner over a frame the decoder could not read is a lie about it. This is
pinned by `tests/ui/test_controller.py`.

## The loading indicator

`app/views/loading.py` owns the spinner. It is deliberately **not a widget**:
every screen here paints its own frame, so a spinner widget would fight the
picture for the same pixels.

```python
from app.views.loading import Spinner, paint_spinner

self._spinner = Spinner(self, animated=animated)
self._spinner.changed.connect(self.update)      # repaint once a step
self._spinner.set_running(True)                 # only while genuinely waiting

# inside paintEvent, last:
paint_spinner(painter, centre, tokens.px(11), self._spinner.phase())
```

* `animated=False` must freeze the phase. Tests grab the widget and compare
  images, so an animation that keeps moving makes them flaky. `Spinner._tick`
  returns early when unanimated for exactly this reason.
* Wording is shared: `loading.LOADING_TEXT` is `"Loading frame…"` and must stay
  equal to `CropCanvas.PLACEHOLDER_TEXT`. One wait, one phrase.
* When there is no frame *and none coming yet* — the first ~23 s of a run — that
  is the status state, not the spinner. `SlideShow.set_status()` draws the
  message; the spinner still turns so the wait looks alive.

## The design system

Everything is scaled by `tokens.UI_SCALE` (default 1.25, env
`OCR_MANAGER_UI_SCALE`, clamped 1.0-3.0). **Never hardcode a pixel size** — pass
mockup pixels through the token helper:

```python
tokens.px(14)        # a length in mockup px -> device px, rounded
tokens.pt(11.5)      # a font size
tokens.font_pt(px)   # pixels -> points
```

| group | use |
|---|---|
| `BG`, `PANEL`, `PANEL2` | window, panels, raised surfaces |
| `LINE`, `LINE2` | borders |
| `TXT`, `DIM`, `DIM2` | primary, secondary, tertiary text |
| `ACC`, `ACC_DIM`, `PRIMARY_TEXT` | amber accent, its dim variant, ink on an accent fill |
| `OK`, `WARN`, `BAD`, `BLUE` | status |
| `BADGE_BG`, `BADGE_WARN_BG`, `BADGE_GOOD_BG` | chips and banners |
| `RADIUS_BTN`, `RADIUS_TAG`, `RADIUS_ROW`, … | corner radii |
| `FONT_SIZE_BODY`, `_SM`, `_BTN_SM`, `_SCOPE`, `_XS` | type scale |

`FONT_STACK` is `Inter, Segoe UI, Noto Sans, …, Segoe UI Symbol`. The Symbol
entry is load-bearing: it keeps `⏸ ⚙ ⚠` in outline form instead of letting
Windows' colour emoji font draw a blue square, a purple gear and an orange
triangle. Pinned by `tests/ui/test_symbol_glyphs.py`.

**A new glyph must be added to `SYMBOLS` in that test module**, or the next
colour-emoji regression goes unnoticed.

## Widgets

Use `app/widgets/base.py` rather than raw Qt classes:

* `Button(text, variant, small=True)` — `variant` is `"default"`, `"ghost"` or
  `"primary"`. `primary` is the amber fill and is reserved for the one action a
  screen exists for (Start OCR, Mark reviewed); everything else is `ghost`.
* `ElidedLabel`, `Badge`, `Chip`, `Dot`, `KvRow`, `SectionHeader`,
  `SegmentedControl`, `ConfBar`, `MiniProgress`, `ProgressBar`, `Toggle`.
* `repolish(widget)` after changing a dynamic property the stylesheet selects on
  (`setProperty("tone", "bad")` does not restyle by itself).

Object names matter: `app/theme/qss.py` selects on them
(`QPushButton#UpdateButton`, `QWidget#Banner`, …). A new styled surface needs
both an object name and a rule.

## The stylesheet

`app/theme/qss.py` builds the sheet from base rules plus `_views_stylesheet()`,
`_folder_settings_stylesheet()` and `_run_stylesheet()`. Add rules in the
matching section.

* An ID selector outranks a class selector, so a widget with an object name needs
  its own `:focus` rule if it wants the focus ring. `QPushButton#UpdateButton`
  is in the focus-ring selector list for this reason.
* A dashed border is the established way to say "annotation, not part of the
  workbench" (the update offer uses it).
* Qt's own widgets fight the sheet in places — the folder-settings spin box
  carries a long comment about `ButtonSymbols.NoButtons` collapsing the edit to
  1 px wide. Read those comments before "simplifying" a style.

## Painted surfaces

Several screens are plain `QWidget` subclasses that draw everything in
`paintEvent` (the crop canvas, the brightness tiles, the slideshow, the HUD,
the thumbnails). If you add to one:

* Call `self.update()` after any state change that affects pixels; there are no
  child widgets to invalidate.
* Respect `animated=False` — jump to the end value rather than starting an
  animation, so a test's `grab()` is deterministic.
* Read the module docstring first. `app/views/episode/slideshow.py` explains why
  the push-in grows from the bottom edge (subtitles are burned in at the bottom
  and must not move), and `app/views/episode/working.py` explains the line drip
  and why the HUD sits under the picture rather than over it.

## Verifying a UI change

Offscreen tests prove behaviour, not appearance. For anything visual:

1. Run the relevant `tests/ui` module (see the `ocr-manager-test-suite` skill).
2. **Render it and look at it.** Build the view, `resize()`, `show()`,
   `app.processEvents()`, then `widget.grab().save(path)` and view the PNG. A
   spinner that is technically drawn can still be a speck at 1440 px — that
   exact mistake was caught this way, and the fix was raising the radius from 15
   to 20 mockup px.

Screenshot harnesses need `QT_QPA_PLATFORM=windows` (not `offscreen`) to get
real font rendering, plus `OCR_MANAGER_CACHE_DIR` pointed inside the repo and
`OCR_MANAGER_UPDATE_CHECK=0`. If the cache dir is outside the workspace, the
sandbox denial puts a "Not saved" banner in the shot.

Pass `tabs_factory=evidence_tabs` from `app.views.tabs` when building a
`MainWindow`, or the stage shows placeholder tabs and no frame.
