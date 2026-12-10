"""Shared sample data for the Subtitle Agent tests (not a test module)."""
from __future__ import annotations

import json

ASS_SAMPLE = """[Script Info]
; a comment line
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,30,1
Style: Label,Arial,36,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.50,0:00:01.00,Default,,0,0,0,,this is not a cue
Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,你好，世界
Dialogue: 0,0:00:03.00,0:00:04.00,Label,,0,0,0,,{\\pos(960,80)}北门
Dialogue: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,{\\pos(400,900)}这是一个标签
Dialogue: 0,0:00:07.00,0:00:08.00,Default,,0,0,0,,{\\i1}第一行\\N第二行
Dialogue: 0,0:00:09.00,0:00:10.00,Default,,0,0,0,,{\\pos(600,600)\\fad(200,200)}淡入
Dialogue: 0,0:00:11.00,0:00:12.00,Default,,0,0,0,,
"""


def write_ass(path, text: str = ASS_SAMPLE):
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def translator(prefix: str = "T:", pos: dict | None = None, glossary: dict | None = None):
    """A fake responder that answers both tasks and records nothing itself."""

    def respond(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "glossary":
            terms = [{"source": source, "target": target, "kind": "name"}
                     for source, target in (glossary or {}).items()]
            return json.dumps({"terms": terms}, ensure_ascii=False)
        cues = []
        for cue in payload["cues"]:
            entry = {"id": cue["id"], "text": prefix + cue["text"], "role": cue["role"]}
            if cue["role"] == "label":
                entry["pos"] = (pos or {}).get(cue["id"], [960, 80])
            cues.append(entry)
        return json.dumps({"cues": cues, "terms": [], "issues": []}, ensure_ascii=False)

    return respond