# DESIGN.md — the OCR Manager interface

This is the design brief for the desktop app. It exists because the workbench
grew organically and the Subtitle Agent first arrived as a second, incompatible
UI inside it. The rules below are what "matches the app" means: they describe
the surface hierarchy, the type and colour roles, the interaction vocabulary,
and the few places where the agent deliberately extends the pattern. They are
also the checklist a new screen should pass before it ships.

The code is the source of truth for exact values — `app/theme/tokens.py`,
`app/theme/qss.py`, `app/widgets/base.py` — but the reasoning lives here.

## 1. The product in one sentence

OCR Manager is a **workbench for one folder of videos at a time**: a queue on
the left, the current file's stage in the middle, and a context inspector on
the right. Everything else is a mode of that workbench, not a separate app.

A user should never wonder which window they are in. There is one window, one
top bar, one selection model, and one accent colour. Opening a different task
changes the centre and the inspector; it does not replace the shell.

## 2. Principles

### 2.1 Dark, quiet, one accent

The app is used beside video, often at night, often for long stretches. The
base is near-black (`BG`), chrome is a slightly lifted panel (`PANEL`), and
content sits on top of both. Amber (`ACC`) is reserved for **the one action
that moves the current task forward** and for live/selected emphasis. Green,
red and blue are semantic status only. A screen with two amber buttons has no
primary action.

Never decorate with colour that carries no meaning. If a colour is not saying
"this is the action", "this is selected", "this is working", or "this failed",
it is not doing a job.

### 2.2 Three surfaces, one hierarchy

```
┌ TopBar ──────────────────────────────────────────────────────────────┐
│ project · counts · modes · folder settings · logs · primary run      │
├───────────────┬─────────────────────────────────────┬────────────────┤
│ Queue (rail)  │ Stage (current file)                │ Inspector      │
│ filters       │ StageHead: title, tabs, actions     │ sections       │
│ rows          │ body: the work                      │ selected item  │
├───────────────┴─────────────────────────────────────┴────────────────┤
│ ActivityStrip: what is happening, and the one control that stops it  │
└──────────────────────────────────────────────────────────────────────┘
```

- **Queue** answers "which file?" — fixed width, its own filter, never the
  place for file actions.
- **Stage** answers "what am I doing to it?" — the largest area, and the only
  area that changes between modes.
- **Inspector** answers "what are the details of the selected thing?" — fixed
  width, sections, read-mostly, edited in place.
- **Top bar** answers "where am I and what is the global action?".
- **Activity strip** answers "is something running, and can I stop it?".

A new feature gets a stage mode, inspector pages, or a dialog. It does not get
its own header, its own left rail, or its own accent colour.

### 2.3 The stage owns the task; the shell stays put

Tabs in the stage head (`Review`, `OCR`, `Video`, `Subtitles`, `Labels`, `Log`)
switch what the stage shows. The queue, top bar, and activity strip do not move
or disappear. The agent follows the same rule: it is a stage mode reached from
`Review`, with `Back to review` in the stage head — not a new window and not a
second top bar. While the agent is open, the queue remains the file switcher.

### 2.4 One primary action per context

- The top bar's primary is `Start N ready files` (or the run control).
- The review stage's primary is `Start this file` or `Review next`.
- The agent's primary is `Generate` / `Regenerate`.
- A dialog's primary is `Save`.

Everything else is a ghost or a plain button. Destructive actions are ghost
until the moment they are confirmed, and routine failures never open a modal.

### 2.5 Progressive disclosure

The stage shows the task, not its configuration. Provider endpoints, model
names, API keys, batch sizes and prompt guidance live in a dialog opened by
`Setup`. The series novel lives in the inspector's `Novel` page, not in a
banner. Advanced OCR knobs live in Folder settings. A user who never opens the
advanced surface still has a complete, honest path through the task.

### 2.6 Status is ambient, not a dialog

- Counts and state belong in a `Badge` or in the stage head (`Draft`, `Done`,
  `Exported`, `Working`, `Failed`).
- Long work belongs in the stage's progress row and the activity strip.
- A failure that the user must act on belongs in a `Banner` above the stage:
  one sentence, one action, dismissible where possible.
- A toast-like notice (`AgentNotice`) is for confirmations that would otherwise
  interrupt: "API key saved", "Draft exported".

Do not stack banners. If two things fail, the run's banner names the first
cause and the log holds the rest.

### 2.7 Empty states are an invitation, not an apology

Every empty state has the same shape:

1. a plain headline ("No subtitles to edit yet"),
2. one honest sentence about why,
3. the primary next action in amber,
4. one secondary path beside it,
5. optionally a quiet footnote with the state that explains a disabled button.

No illustrations, no exclamation marks, no "Oops". The open-folder state and
the agent state are the same component shape on purpose.

### 2.8 Selection is a surface, not an outline

A selected queue or cue row is `ROW_SELECTED` with a 1 px `ACC_DIM` edge and a
7 px radius. Hover is `ROW_HOVER` alone. Keyboard focus uses the platform focus
ring; it is never the only way to see selection. Rows are dense, single-line
where possible, and elide rather than wrap, except in the inspector where the
full text is the point.

### 2.9 Errors are data, not exceptions

Routine failures reach the user as a banner or a field-level message. Only
failures that would lose work or require a decision use a modal. The app never
lets a slot exception escape into a stderr that a windowed build does not have;
the unexpected-error hook logs it and raises a banner.

### 2.10 The model is the only truth

Views read through `ProjectController` (or `AgentController`) and call commands.
They never mutate the model, never import `core`, and never start a worker.
Background work reports through a queue drained on the GUI thread. This is why
the UI can be redrawn from the model at any time, and why a mode switch never
has to "remember" widget state.

## 3. Visual language

### 3.1 Scale

Everything is authored at a 125 % baseline and scaled by `tokens.UI_SCALE`
(clamped 1.0–3.0). Use `tokens.px(n)` for lengths and `tokens.pt(n)` for font
sizes; never a literal pixel in a widget or a stylesheet. Hairlines are 1 px at
every scale; everything else scales. The test suite enforces this for QSS.

### 3.2 Colour roles

| Token | Use |
|---|---|
| `BG` | stage background, scroll content |
| `PANEL` | top bar, queue rail, inspector, dialogs' chrome |
| `PANEL2` | raised quote blocks, selected tabs, menus |
| `LINE` / `LINE2` | dividers / input borders and handles |
| `TXT` | primary text |
| `DIM` | labels, secondary prose |
| `DIM2` | timestamps, metadata, hints |
| `ACC` | the primary action, live emphasis, label markers |
| `ACC_DIM` | selected edges, focus borders |
| `OK` / `WARN` / `BAD` | success / attention / failure |
| `BLUE` | label-role tag |
| `ROW_SELECTED` / `ROW_HOVER` | row states |

### 3.3 Type

- Body 11.5, small 10, extra-small 9, project title 13.5, section scope 9.5
  (mockup px; scaled).
- Section titles are uppercase, 600 weight, letter-spaced (`SectionHeader`).
  They are navigation, not sentences.
- Numbers and timings use the same family; tabular alignment matters in tables
  and cue lists.
- One idea per line in the inspector. If a value needs a paragraph, it belongs
  in a note under the field, not in the label.

### 3.4 Spacing and radii

- Base rhythm: 4, 6, 8, 12, 14, 18, 24 (mockup px, scaled).
- Panel padding: 12–14; section spacing: 8–10; row padding: 6–9.
- Radii: buttons 6, rows 7, tags 4, chips 2.
- The stage head is 9 px vertical padding with a bottom rule; the inspector's
  sections use the same rhythm.

### 3.5 Motion

Motion explains a state change: the folder-settings sheet slides in, the agent
page takes the stage without moving the shell, a disabled button settles. Keep
durations short (120–180 ms) and easing out. No looping decoration, no spinner
where a determinate progress bar exists.

## 4. Component vocabulary

| Component | Where | Rules |
|---|---|---|
| `Button` | everywhere | `primary` is amber and one per context; `ghost` is a borderless secondary; `small` is for stage-head actions. |
| `Badge` | stage head, rows | Short state words only (`Draft`, `Done`, `Working`, `Failed`, `Exported`). Tone must match meaning. |
| `SegmentedControl` | queue filters, inspector tabs, settings nav | Exclusive text segments. The current segment is a raised surface, not a coloured pill. |
| `SectionHeader` | inspector, dialogs | Uppercase, tracked, optional trailing count/action. |
| `Banner` | above the stage | Title + one sentence + optional action. Never a modal for a routine error. |
| `ProgressBar` | stage, activity strip | Determinate when a total is known; the label says the phase, not "Loading". |
| `Queue` row | left rail | Thumbnail, name, duration, state. Selection follows the same surface rule as cues. |
| `StageTab` | stage head | Text only; selected tab is `PANEL2` with a `LINE2` edge and amber focus. |
| `Cue` row | agent stage | Time, translated line, optional source line, label/flag tags, lock diamond. Same selection surface as the queue. |
| `InspectorSection` | right panel | Title, optional note, fields; no nested cards. |
| `ActivityStrip` | bottom | Current job, determinate bar, one pause/cancel. Never a second status centre. |

## 5. Copy

- Use the user's nouns: "file", "cue", "label", "draft", "source", "provider".
- Say what will happen, then what it costs: "Generate replaces cue text and
  label positions. Locked cues and your translations are kept."
- Prefer a number to an adjective: "81 cues · 0 flagged · 0 open", not "many
  issues".
- Never blame the user. "No finished OCR subtitles for this file yet." not
  "Invalid input".
- Buttons are verbs: `Generate`, `Export`, `Save key`, `Back to review`.
- Do not use a technical term in the primary path if a plain one exists;
  put the term in the tooltip or the field label.

## 6. The Subtitle Agent as a stage mode

The agent is the first feature that edits text rather than detecting it, so
its screen is the first real test of the workbench pattern.

### 6.1 Anatomy

```
Stage head:  [Back to review]  SUBTITLE AGENT  file.ass        [Draft]  Setup  Import
Control row: From OCR · 81 cues · 0 labels · 0 flagged   [preset ▾] → en  [Generate]  Export
             (progress + notice when a run is active)
Stage:       ┌ video picture ────────────────────────────┐   Inspector:
             │ player, scrubber, style-aware cue overlay  │   ◆ CURRENT CUE
             │ 5-frame strip, click a still to seek       │   time · role · editable
             ├ Cues ─────────────────────────────────────┤   [Cue][Style][Terms][Novel]
             │ All | Issues | Labels | Open               │   source quote
             │ selected cue card                          │   translation editor
             │ next rows with hairlines                   │   role · style · effects · anchor
             └───────────────────────────────────────────┘   glossary / novel
```

The queue stays visible. The top bar's `Subtitle Agent` button is the mode
door; the stage head's `Back to review` is the way out. Neither control is
duplicated inside the page.

### 6.2 Rules specific to the agent

- **Never a second header.** The stage head carries the back control, the
  scope, the file, the state badge, and the two setup actions. There is no
  page title above it and no setup strip below it.
- **The stage is the picture, the cue list is the script.** A user reads the
  video to judge a line and the list to move through the file. Keep the list
  visible while the video plays; do not replace the video with a table.
- **One amber action.** `Generate` is primary; `Export` is secondary; `Setup`,
  `Import` and `Folder` are ghost. A running draft turns `Generate` into
  `Cancel` without moving it.
- **Translation is edited where it is read.** The cue page's editor is the
  main writing surface; the source quote above it is read-only. `Lock` means
  "a regenerate must not touch this cue", and it is visible in both the
  inspector and the cue row.
- **Any cue can be placed on the picture.** The amber anchor handle is the
  only drag interaction (drag it or the cue's overlay text). `Role` and
  `Anchor` are the keyboard equivalent, not a second placement system. A
  dialogue may carry an explicit position; the exporter writes `\pos` for it
  and the parser keeps a named-style positioned cue a dialogue on re-import.
- **Style is a first-class choice, not a global font.** `Style` assigns a
  named style to one cue; `Style` tab edits `Default`, `Label` or a named
  style and offers every ASS field that changes the look (font, size, colour,
  weight, alignment, border, spacing, angle, scale, encoding). Custom styles
  travel in the draft, are validated before export, and never rewrite the OCR
  output. Per-cue `Effects` accept ASS override tags (`\fad`, `\bord`, `\b`);
  braces and line breaks are rejected rather than escaped.
- **The filmstrip is the frame seeker.** Five stills around the playhead sit
  directly under the player; clicking one seeks. It reads only the controller's
  cached frames, never a second decoder, and shows a quiet placeholder while a
  still is on its way.
- **Setup is a dialog, not a page.** Connections and presets are edited in
  `AgentSettingsDialog`; the stage only shows the current preset and where the
  key comes from. The dialog separates `PRESETS` (left) from `PRESET` and
  `CONNECTION` (right), because a bad endpoint breaks every preset. The
  connection's `Protocol` chooses OpenAI-compatible or Anthropic-compatible
  wire format; the endpoint and key fields stay the same shape.
- **The novel is an input, not a mode.** It lives in the `Novel` tab with its
  path, consent, and excerpts. Attaching one never changes the stage layout.
- **Status vocabulary is fixed.** `No source`, `Draft`, `Working`, `Exported`,
  `Failed`. Do not invent synonyms per action.
- **The agent never edits OCR output.** The footer/empty-state sentence says
  so, and the stage's source summary says `From OCR` or `Imported`. Exports go
  to their own `.agent.<tag>.ass` file.

### 6.3 Empty state

```
No subtitles to edit yet
Run OCR to make timed subtitles, or import an existing ASS file. The agent
writes its own draft and never changes the OCR output.
[Open review]  Import ASS…  Set up provider
Provider: https://api.openai.com/v1 · No API key yet
```

The primary path is the one the user can take *now*. If there is no source,
"Open review" is the primary; if there is a source but no key, "Set up
provider" becomes the honest next step (the amber button remains Generate,
disabled, with the provider line explaining why). Do not show the same
sentence twice: the generic "No finished OCR subtitles" line is the body, not
an additional error.

### 6.4 Setup dialog

```
Subtitle Agent setup            Model connections and presets        [✕]
┌ PRESETS ────────┬ PRESET ───────────────────────────────────────────┐
│ selected preset │  Name / From / To / Connection / Cues per request   │
│ …               │  Guidance (3 lines)                                 │
│ Add Dup Delete  │  Stages: [glossary] [translate] [style]             │
│                 │  ─────────────────────────────────────────────────  │
│                 │  CONNECTION                                        │
│                 │  Protocol / Endpoint / Model                       │
│                 │  Credential name / API key                          │
│                 │  [Save key] [Test connection]  Key: …               │
└─────────────────┴─────────────────────────────────────────────────────┘
Settings stay on this PC.                              [Cancel] [Save]
```

The left list is the object being edited; the right pane is its form. Section
headings are the same `SectionHeader` as the inspector. The key status is a
sentence, not a lock icon: "Key: missing — paste one below" or "Key: saved in
Credential Manager". Never render the key itself.

## 7. Checklist for a new screen

- [ ] Does it reuse the top bar, queue, and activity strip instead of growing
      its own chrome?
- [ ] Is there exactly one amber action, and does it name the next step?
- [ ] Are all lengths and font sizes tokens, and all hairlines 1 px?
- [ ] Does the empty state have headline + reason + primary + secondary?
- [ ] Is the failure path a banner (or a field message), not a modal?
- [ ] Does the selection use the same `ROW_SELECTED`/`ACC_DIM` language?
- [ ] Can the same thing be done from the keyboard, and is focus visible?
- [ ] Does the screen still work at 1.0× and 3.0× UI scale?
- [ ] Does it read its data from a controller and never mutate the model?
- [ ] Can a power user reach every field the task needs without a hidden
      settings file, and does the common path stay short for everyone else?
- [ ] Would a new user know what the screen is for from the stage head alone?

## 8. Anti-patterns

- A second header or a second left rail inside a stage.
- A coloured button for anything that is not the primary action.
- A modal for a recoverable error.
- A settings page that the task cannot be completed without, when a sensible
  default exists.
- Status text in a dialog that the user has to dismiss.
- Literal pixel values, hard-coded font sizes, or letter-spacing in QSS.
- A shadow, gradient, or glow used as decoration.
- A table where a list of cues is expected, or a card inside a card.
- Hiding the queue while a file is being edited: switching files is part of
  the job.

## 9. Where this is enforced

- `tests/ui/test_theme_widgets.py` — scaled font-size rules and no literal
  lengths.
- `tests/ui/test_symbol_glyphs.py` — the small symbol vocabulary.
- `tests/ui/test_main_window.py::test_views_import_no_core_modules` — the
  view/domain boundary.
- `tests/ui/test_agent_view.py`, `tests/ui/test_video_view.py`,
  `tests/ui/test_folder_settings.py` — the concrete screens.
- `tests/goldens/*.ass` — output shape, not UI, but equally non-negotiable.

When this document and a test disagree, the test is the specification for the
mechanical rule and this document is wrong; fix one of them in the same
change.