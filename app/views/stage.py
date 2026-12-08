"""The centre stage (`.stage`, ui-spec §3.3): a tab bar, the active tab's
per-tab toolbar beside it, and the active tab's page.

Tabs are pluggable (`StageTab`): plan 3C supplies the real Crop, Brightness
and Time ranges views; until then `placeholder_tabs` shows each tab's values
as key/value rows. The stage knows nothing about any particular tab: it
forwards the selected file, calls `refresh()` when the model changes and
reports tab switches, which the inspector follows to show the active tab's
panel (ruling B4).

`toolbar()` is optional. Ruling B3 puts each tab's own controls
right-aligned in the stage head (`.stage-head`), so a tab that has some
returns one widget holding them and the stage mounts it there, swapping it
on every tab change. A tab that returns None -- or, for a tab written before
this existed, one with no `toolbar` attribute at all -- leaves the head with
nothing but its tab buttons.

`set_active(bool)` is optional too. The stage calls it on every tab that has
it, once when it is built and again on every tab switch: True for the tab
now showing, False for the others. A tab that does work only for the user's
eyes uses it -- the Brightness tab asks the controller to fetch the shown
file's gallery lines first, and a tab nobody is looking at must not jump the
GPU queue. Tabs without it are simply not told.

The tab bar is one tab stop, like every tab bar: only the current tab
accepts Tab focus, so Tab enters the bar on it and the next Tab leaves;
Left/Right move the selection (wrapping at the ends), and a click moves the
focus as well as the fill. That last part is not cosmetic -- with the fill
and the ring on different tabs, two tabs looked active at once, which is the
defect `tests/ui/test_stage_tabs.py` pins.

Why the tab strip can shrink
    A tab button's minimum width is its label, so every tab title used to be a
    floor under the window's own width: the head is the tab buttons plus the
    current tab's toolbar, and neither may be wider than the stage the shell
    leaves it. Adding a fourth tab (Video) put the head at 752 px against the
    730 px a 1440 px screen leaves at UI_SCALE 1.25 -- `Crop` alone was 86 px
    of it. Rather than shorten a label the user reads ("Time ranges" is the
    name of a setting), the buttons are given a small floor and an elided
    label, the way the top bar's file name already is: at 1440 px every label
    still fits, and on a narrower screen the label shortens instead of the
    window refusing to. The full title stays in the tooltip.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from app.state_text import brightness_text, crop_text, ranges_text
from app.theme import tokens
from app.widgets.base import KvRow, SectionHeader, repolish

# The floor a tab button may set: enough for an ellipsis and a couple of
# characters, so the strip never disappears, and small enough that four of
# them plus the widest toolbar still fit the stage (see the module docstring).
TAB_MIN_WIDTH = 34


@runtime_checkable
class StageTab(Protocol):
    title: str                                   # "Crop" | "Brightness" | "Time ranges"

    def page(self) -> QWidget: ...               # centre stage content

    def inspector_panel(self) -> QWidget: ...    # the active-tab section shown in the inspector (ruling B4)

    def toolbar(self) -> QWidget | None: ...     # the per-tab stage-head toolbar (ruling B3); None for no toolbar

    def set_file(self, name: str | None) -> None: ...

    def refresh(self) -> None: ...               # model changed for the current file


class Stage(QWidget):
    tab_changed = Signal(int)

    def __init__(self, controller, tabs: list[StageTab], parent: QWidget | None = None):
        super().__init__(parent)
        if not tabs:
            raise ValueError("the stage needs at least one tab")
        self._controller = controller
        self._tabs = list(tabs)
        self._file: str | None = None
        self._current = 0
        self.setObjectName("Stage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        head = QWidget()
        head.setObjectName("StageHead")
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        head_layout = QHBoxLayout(head)
        head_layout.setContentsMargins(tokens.px(12), tokens.px(8), tokens.px(12), tokens.px(8))
        head_layout.setSpacing(tokens.px(2))
        self._buttons: list[QPushButton] = []
        for index, tab in enumerate(self._tabs):
            button = QPushButton(tab.title)
            button.setObjectName("StageTab")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setProperty("on", index == 0)
            # A tab title must not become the window's width floor (module
            # docstring). `setMinimumWidth` is what the layout honours: Qt's
            # qSmartMinSize lets an explicit minimum override
            # `minimumSizeHint()`, so the floor is this number and not the
            # label's width. At the 1440 px design width the head has room and
            # every button still takes its full size hint, so no label
            # shortens in practice; the full title is also the tooltip.
            button.setMinimumWidth(tokens.px(TAB_MIN_WIDTH))
            button.setToolTip(tab.title)
            button.clicked.connect(lambda _checked=False, i=index: self.set_current(i))
            button.installEventFilter(self)          # a click must also move the focus, see eventFilter()
            head_layout.addWidget(button)
            self._buttons.append(button)
        self._apply_focus_policy()
        head_layout.addStretch(1)
        self._head = head
        self._head_layout = head_layout
        self._toolbars: list[QWidget] = []
        layout.addWidget(head)

        self._pages = QStackedWidget()
        self._pages.setObjectName("StagePages")
        for tab in self._tabs:
            self._pages.addWidget(tab.page())
        layout.addWidget(self._pages, 1)

        self._show_toolbar(self._current)
        self._activate(self._current)

        controller.file_changed.connect(self._on_file_changed)
        controller.files_changed.connect(self._refresh_tabs)
        controller.folder_changed.connect(self._refresh_tabs)

    def tabs(self) -> list[StageTab]:
        return list(self._tabs)

    def tab_buttons(self) -> list[QPushButton]:
        return list(self._buttons)

    def head(self) -> QWidget:
        return self._head

    def current_toolbar(self) -> QWidget | None:
        """The toolbar mounted in the head right now, or None."""
        return next((bar for bar in self._toolbars if not bar.isHidden()), None)

    def _show_toolbar(self, index: int) -> None:
        """Mount the tab's toolbar in the head, hiding the previous one.

        The previous bar goes away BEFORE the new one appears. Showing first
        and hiding in the same loop leaves both bars visible for the layout
        pass Qt queues from the `show()`, so the head's minimum width becomes
        the tab buttons plus BOTH toolbars; the window then widens to satisfy
        that phantom floor and never comes back down, so every Crop ->
        Brightness -> Crop round trip cost another slice of width until a
        long file name finally fit in the top bar. That is the ratchet
        `tests/ui/test_stage_toolbar_width.py` pins -- and the reason that
        module asserts the event ORDER as well as the width: the offscreen
        platform does not propagate size hints, so only the order reproduces
        the defect in CI.

        `getattr`: `toolbar` is optional, so a tab that predates it (or a
        test's stand-in) simply has none."""
        factory = getattr(self._tabs[index], "toolbar", None)
        bar = factory() if callable(factory) else None
        if bar is not None and bar not in self._toolbars:
            self._toolbars.append(bar)
            self._head_layout.addWidget(bar)
            bar.hide()                              # it must not join the layout pass that adds it
        for other in self._toolbars:
            if other is not bar:
                other.hide()
        if bar is not None:
            bar.show()

    def _activate(self, index: int) -> None:
        """Tell each tab that has `set_active` whether it is the one showing
        (see the module docstring); `getattr` for the same reason as
        `_show_toolbar`."""
        for position, tab in enumerate(self._tabs):
            setter = getattr(tab, "set_active", None)
            if callable(setter):
                setter(position == index)

    def page_host(self) -> QStackedWidget:
        return self._pages

    def current_index(self) -> int:
        return self._current

    def current_tab(self) -> StageTab:
        return self._tabs[self._current]

    def current_file(self) -> str | None:
        return self._file

    def index_of(self, title: str) -> int | None:
        return next((index for index, tab in enumerate(self._tabs) if tab.title == title), None)

    def set_current(self, index: int) -> None:
        if not 0 <= index < len(self._tabs) or index == self._current:
            return
        self._current = index
        self._pages.setCurrentIndex(index)
        for position, button in enumerate(self._buttons):
            button.setProperty("on", position == index)
            repolish(button)
        self._apply_focus_policy()                   # before the focus moves: only a TabFocus button takes it
        self._follow_focus(index)
        self._show_toolbar(index)
        self._activate(index)
        self.tab_changed.emit(index)

    def _follow_focus(self, index: int) -> None:
        """Move the keyboard focus to the tab that is now current, when the
        focus is already in the tab bar.

        Without this a click on a tab moved the fill but left the focus ring
        on the tab it came from, so two tabs read as active at once (the
        defect in the screenshot that prompted this). Programmatic switches
        -- the model changing under a tab, the inspector asking for one --
        leave the focus alone when it is somewhere else on the window:
        stealing it from a page the user is typing in would be worse than the
        mismatch. `_focus_is_in_tab_bar` is what draws that line.

        `window.focusWidget()` rather than `hasFocus()` is what draws it
        correctly while the window is inactive. A widget whose window is not
        active answers False to `hasFocus()` even though the window still
        remembers it as the focus widget, and activating the window restores
        it -- so a switch made while the app was in the background came back
        to the foreground with the ring on the tab the user left (a
        brightness-flagged episode opening its review on Brightness, with
        Crop still ringed). The remembered widget is the one the user will
        see ringed, so it is the one to move."""
        if not self._focus_is_in_tab_bar():
            return
        self._buttons[index].setFocus(Qt.FocusReason.OtherFocusReason)

    def _focus_is_in_tab_bar(self) -> bool:
        remembered = self.window().focusWidget()
        return any(button is remembered for button in self._buttons)

    def _apply_focus_policy(self) -> None:
        """The bar is ONE tab stop, like every real tab bar.

        Only the current tab accepts Tab focus; the others are
        `ClickFocus`, so Tab enters the bar on the selected tab and leaves
        it again, and Left/Right (see `eventFilter`) is how the user moves
        between them. Making all three Tab stops meant Tab walked the bar
        one button at a time while the fill stayed on the selected tab, so
        the ring and the fill sat on different tabs -- the same two-tabs
        look the click defect produced."""
        for position, button in enumerate(self._buttons):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus if position == self._current
                                  else Qt.FocusPolicy.ClickFocus)

    def eventFilter(self, watched, event) -> bool:
        """Two keyboard/mouse gaps the plain QPushButton leaves open:

        A click gives a `Qt.FocusPolicy.TabFocus` button no focus, so the
        fill moved while the amber ring stayed behind -- two tabs looking
        active. And Left/Right only walked the focus, so arrowing to a tab
        never showed it. Both are fixed here, on the buttons themselves, so
        a click and a keypress end in the same state: one tab, filled and
        ringed."""
        button = watched if watched in self._buttons else None
        if button is None:
            return super().eventFilter(watched, event)
        if event.type() == QEvent.Type.MouseButtonPress:
            button.setFocus(Qt.FocusReason.MouseFocusReason)
        elif event.type() == QEvent.Type.KeyPress:
            step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
            if step is not None:
                position = self._buttons.index(button)
                self.set_current((position + step) % len(self._buttons))
                return True
        return super().eventFilter(watched, event)

    def set_file(self, name: str | None) -> None:
        self._file = name
        for tab in self._tabs:
            tab.set_file(name)

    def _on_file_changed(self, name: str) -> None:
        if name == self._file:
            self._refresh_tabs()

    def _refresh_tabs(self, *_args) -> None:
        if self._controller.project is None:
            return
        if self._file is not None and self._file not in self._controller.project.files:
            return                               # the queue selects another file next
        for tab in self._tabs:
            tab.refresh()


# --------------------------------------------------------------------------
# Placeholder tabs (until plan 3C)
# --------------------------------------------------------------------------

def _source_text(value) -> str:
    return "—" if value is None else value.source.value


def _crop_rows(entry) -> list[tuple[str, str]]:
    return [("Crop", crop_text(entry.crop)), ("Source", _source_text(entry.crop))]


def _brightness_rows(entry) -> list[tuple[str, str]]:
    return [("Brightness", brightness_text(entry.brightness)), ("Source", _source_text(entry.brightness))]


def _ranges_rows(entry) -> list[tuple[str, str]]:
    return [("OCR window", ranges_text(entry.time_ranges)), ("Source", _source_text(entry.time_ranges))]


class _KvList(QWidget):
    def __init__(self, heading: str, object_name: str | None = None, margins=(0, 0, 0, 0),
                 max_width: int | None = None):
        """`margins` and `max_width` are mockup pixels, scaled here."""
        super().__init__()
        if object_name:
            self.setObjectName(object_name)
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(*(tokens.px(margin) for margin in margins))
        self._layout.setSpacing(tokens.px(5))
        self._layout.addWidget(SectionHeader(heading))
        self._rows: list[KvRow] = []
        self._keys: list[str] = []
        self._max_width = max_width
        self._layout.addStretch(1)

    def set_rows(self, rows: list[tuple[str, str]]) -> None:
        keys = [key for key, _value in rows]
        if keys != self._keys:
            for row in self._rows:
                self._layout.removeWidget(row)
                # ... and unparent it. `removeWidget` only takes the row out
                # of the layout: it stays a child of this widget, at whatever
                # size it had -- a row that was never laid out keeps QWidget's
                # default 640x480 -- and paints over everything beneath it
                # until it is really deleted. A row nothing else holds is
                # freed with this frame, but one held by so much as a signal
                # connection of its own outlives it (see
                # app/views/ranges_view.py, where that hid a row of buttons).
                row.setParent(None)
                row.deleteLater()
            self._rows = []
            for index, key in enumerate(keys):
                row = KvRow(key, "")
                if self._max_width:
                    row.setMaximumWidth(tokens.px(self._max_width))
                self._layout.insertWidget(1 + index, row)
                self._rows.append(row)
            self._keys = keys
        for row, (_key, value) in zip(self._rows, rows, strict=True):
            row.set_value(value)

    def values(self) -> list[str]:
        return [row.value() for row in self._rows]


class PlaceholderTab:
    """A StageTab showing the selected file's values for one tab as rows."""

    def __init__(self, controller, title: str, rows):
        self.title = title
        self._controller = controller
        self._rows = rows
        self._file: str | None = None
        self._page = _KvList(title, "PlaceholderPage", margins=(16, 14, 16, 14), max_width=420)
        self._panel = _KvList(title)

    def page(self) -> QWidget:
        return self._page

    def inspector_panel(self) -> QWidget:
        return self._panel

    def toolbar(self) -> QWidget | None:
        return None                              # a placeholder tab has no controls of its own

    def current_file(self) -> str | None:
        return self._file

    def values(self) -> list[str]:
        return self._page.values()

    def set_file(self, name: str | None) -> None:
        self._file = name
        self.refresh()

    def refresh(self) -> None:
        controller = self._controller
        if self._file is None or self._file not in controller.names():
            rows = []
        else:
            rows = self._rows(controller.entry(self._file))
        self._page.set_rows(rows)
        self._panel.set_rows(rows)


def placeholder_tabs(controller) -> list[StageTab]:
    return [PlaceholderTab(controller, "Crop", _crop_rows),
            PlaceholderTab(controller, "Brightness", _brightness_rows),
            PlaceholderTab(controller, "Time ranges", _ranges_rows)]
