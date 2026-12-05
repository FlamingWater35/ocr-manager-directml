"""Pin the block layout: the ffmpeg row's status must have real width.

The defect this covers: `Section.add_row` puts its value on the kv line as the
right-hand editor, and an `ElidedLabel`'s horizontal policy is Ignored -- so a
status line placed there measured 0 px wide and the row showed nothing but a
button. Found by taking a screenshot of the real sheet; no assertion on the
text could see it, because `full_text()` was correct the whole time.
"""
from __future__ import annotations

from PySide6.QtWidgets import QApplication

from app.theme.qss import apply_theme
from app.views.ffmpeg_update_row import FfmpegRow
from app.views.folder_settings_fields import Section, SettingRow


def settle() -> None:
    QApplication.processEvents()


def test_a_block_row_is_not_wrapped_in_the_kv_line(qapp):
    """The value must be the section's own child, not a SettingRow's value."""
    section = Section("Tools", first=True)
    row = FfmpegRow(autocheck=False)
    section.add_block("ffmpeg", row, "note")
    settle()
    assert row.parent() is section, "a block row was wrapped as a kv value again"
    assert section.findChild(SettingRow) is None


def test_a_block_row_gives_its_status_the_whole_width(qapp):
    """The real symptom, measured both ways: 0 px as a kv value, 425 px as a block.

    The number is what makes this test worth having: `full_text()` was correct
    all along and the picture was blank, because an ElidedLabel inside a
    SettingRow is laid out against a stretch and gets nothing.
    """
    def width_of(how: str) -> int:
        section = Section("Tools", first=True)
        section.resize(600, 200)
        row = FfmpegRow(autocheck=False)
        if how == "row":
            section.add_row("ffmpeg", row, "note")
        else:
            section.add_block("ffmpeg", row, "note")
        section.show()
        settle()
        row._set_note("ffmpeg 8.1.2-20260831 is installed; n9.1 is available", "")
        row.button.show()
        for _ in range(5):
            settle()
        width = row._note.width()
        section.close()
        section.deleteLater()
        settle()
        return width

    as_row = width_of("row")
    as_block = width_of("block")
    assert as_row == 0, f"the fixture no longer reproduces the defect ({as_row} px)"
    assert as_block > 200, (
        f"a block row's status is {as_block} px wide, so its text still cannot be read")


def test_a_plain_row_still_puts_its_editor_on_the_kv_line(qapp):
    """The ordinary case must not change: a number editor stays right-aligned."""
    from PySide6.QtWidgets import QLabel

    section = Section("Performance", first=True)
    editor = QLabel("1")
    section.add_row("Parallel files", editor, "note")
    settle()
    assert section.findChild(SettingRow) is not None
    assert editor.parent() is not section
