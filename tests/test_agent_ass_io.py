"""ASS read/write for the Subtitle Agent: identity, timings and safe output."""
from __future__ import annotations

import hashlib

import pytest

from core.agent import ass_io
from core.agent.model import ROLE_DIALOGUE, ROLE_LABEL, Cue, Draft, StyleSpec

from agent_samples import ASS_SAMPLE


def source():
    return ass_io.parse_ass_text(ASS_SAMPLE, path="ep.zh.ass", digest="digest")


def test_reads_play_res_and_skips_comments_empty_and_unparsable_events():
    parsed = source()
    assert parsed.play_res == (1920, 1080)
    assert [cue.id for cue in parsed.cues] == ["c0001", "c0002", "c0003", "c0004", "c0005"]
    assert parsed.counts() == {"cues": 5, "dialogue": 2, "labels": 3}


def test_label_is_a_style_or_a_leading_position_never_a_late_one():
    parsed = source()
    roles = {cue.id: cue.role for cue in parsed.cues}
    assert roles["c0001"] == ROLE_DIALOGUE
    assert roles["c0002"] == ROLE_LABEL          # Label style + \pos
    assert roles["c0003"] == ROLE_LABEL          # Default style, leading \pos
    assert roles["c0005"] == ROLE_LABEL          # \pos after another override tag
    late = ass_io.parse_ass_text(
        "[Script Info]\nPlayResX: 1920\nPlayResY: 1080\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,visible{\\pos(1,2)}\n")
    assert late.cues[0].role == ROLE_DIALOGUE
    assert late.cues[0].pos is None


def test_visible_text_strips_tags_and_keeps_line_breaks():
    parsed = source()
    assert parsed.cues[0].text == "你好，世界"
    assert parsed.cues[3].text == "第一行\n第二行"
    assert parsed.cues[4].text == "淡入"


def test_timestamps_round_trip_in_centiseconds():
    assert ass_io.parse_timestamp("0:00:01.05") == 105
    assert ass_io.parse_timestamp("2:03:04.99") == 738499
    assert ass_io.format_timestamp(105) == "0:00:01.05"
    assert ass_io.format_timestamp(738499) == "2:03:04.99"
    with pytest.raises(ass_io.AssError):
        ass_io.parse_timestamp("1:2:3")


def test_export_preserves_order_timing_text_and_label_positions():
    parsed = source()
    draft = Draft(play_res=parsed.play_res, cues=parsed.to_cues())
    text = ass_io.export_ass(draft)
    back = ass_io.parse_export(text)
    assert [cue.id for cue in back.cues] == [cue.id for cue in parsed.cues]
    assert [(cue.start_cs, cue.end_cs) for cue in back.cues] == \
           [(cue.start_cs, cue.end_cs) for cue in parsed.cues]
    assert [cue.text for cue in back.cues] == [cue.text for cue in parsed.cues]
    assert [cue.pos for cue in back.cues] == [cue.pos for cue in parsed.cues]
    assert "\r" not in text and text.endswith("\n")


def test_export_writes_its_own_styles_and_play_res():
    parsed = source()
    draft = Draft(play_res=(2560, 1440), cues=parsed.to_cues())
    draft.style = draft.style.with_changes(font_name="Noto Sans", dialogue_size=60, label_size=40)
    text = ass_io.export_ass(draft)
    assert "PlayResX: 2560" in text and "PlayResY: 1440" in text
    assert "Style: Default,Noto Sans,60," in text
    assert "Style: Label,Noto Sans,40," in text
    assert "Alignment" not in text.split("[V4+ Styles]")[0]   # header untouched by cues


def test_export_refuses_braces_empty_missing_label_position_and_duplicate_ids():
    draft = Draft(play_res=(1920, 1080), cues=[
        Cue("c0001", 0, 100, ROLE_DIALOGUE, "a", "text"),
    ])
    assert ass_io.export_ass(draft)

    draft.cues[0].text = "with {tag}"
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("ASS braces" in problem for problem in caught.value.problems)

    draft.cues[0].text = ""
    with pytest.raises(ass_io.ExportError):
        ass_io.export_ass(draft)

    draft.cues = [Cue("c0001", 0, 100, ROLE_LABEL, "a", "label", pos=None)]
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("without a position" in problem for problem in caught.value.problems)

    draft.cues = [Cue("c0001", 0, 100, ROLE_LABEL, "a", "label", pos=(9999, 10))]
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("outside" in problem for problem in caught.value.problems)

    draft.cues = [Cue("c0001", 0, 100, ROLE_DIALOGUE, "a", "one"),
                  Cue("c0001", 100, 200, ROLE_DIALOGUE, "b", "two")]
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("duplicate" in problem for problem in caught.value.problems)


def test_export_replaces_single_line_breaks_and_keeps_unicode():
    draft = Draft(play_res=(1920, 1080),
                  cues=[Cue("c0001", 0, 100, ROLE_DIALOGUE, "a", "第一行\n第二行")])
    text = ass_io.export_ass(draft)
    assert "第一行\\N第二行" in text
    assert ass_io.parse_export(text).cues[0].text == "第一行\n第二行"


def test_read_ass_digest_is_the_file_bytes(tmp_path):
    path = tmp_path / "ep.zh.ass"
    path.write_text(ASS_SAMPLE, encoding="utf-8", newline="\n")
    parsed = ass_io.read_ass(str(path))
    assert parsed.digest == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(ASS_SAMPLE + "\n", encoding="utf-8", newline="\n")
    assert ass_io.read_ass(str(path)).digest != parsed.digest


def test_a_file_with_no_usable_dialogue_is_an_ass_error():
    with pytest.raises(ass_io.AssError):
        ass_io.read_ass(__file__)


def test_export_writes_named_styles_per_cue_tags_and_a_dialogue_position():
    draft = Draft(play_res=(1920, 1080), cues=[
        Cue("c0001", 0, 100, ROLE_DIALOGUE, "a", "line", pos=(400, 500),
            style="Sign", tags="\\fad(120,120)\\b1"),
    ])
    draft.styles["Sign"] = StyleSpec(font_name="Sign Font", font_size=70,
                                     primary_colour="&H0000FFFF")
    text = ass_io.export_ass(draft)
    assert "Style: Sign,Sign Font,70,&H0000FFFF" in text
    assert "Dialogue: 0,0:00:00.00,0:00:01.00,Sign,," in text
    assert "{\\pos(400,500)\\fad(120,120)\\b1}line" in text
    back = ass_io.parse_export(text)
    assert back.cues[0].pos == (400, 500)
    assert back.cues[0].tags.startswith("\\fad")
    assert back.cues[0].role == ROLE_DIALOGUE


def test_export_refuses_bad_style_names_fonts_and_colours():
    draft = Draft(play_res=(1920, 1080), cues=[Cue("c0001", 0, 100, ROLE_DIALOGUE, "a", "line")])
    draft.styles["Bad,Name"] = StyleSpec()
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("style name" in problem for problem in caught.value.problems)

    draft.styles = {"Sign": StyleSpec(primary_colour="red")}
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("colour" in problem for problem in caught.value.problems)

    draft.styles = {"Sign": StyleSpec(font_name="Bad,Font")}
    with pytest.raises(ass_io.ExportError) as caught:
        ass_io.export_ass(draft)
    assert any("font name" in problem for problem in caught.value.problems)