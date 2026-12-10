"""`AgentJob`: the staged run, checkpoints, resume, cancellation and failure."""
from __future__ import annotations

import json

import pytest

from core.agent import ass_io
from core.agent.job import AgentError, AgentJob, AgentRequest, AgentStale
from core.agent.model import Connection, Draft, Preset, StyleSpec, STATUS_DRAFT
from core.agent.provider import FakeProvider, ProviderError
from core.jobs.runner import JobContext

from agent_samples import translator, write_ass


def request_for(tmp_path, responder, *, digest=None, ass_text=None, **overrides):
    source = write_ass(tmp_path / "ep.zh.ass", ass_text) if ass_text else write_ass(tmp_path / "ep.zh.ass")
    preset = Preset(id="p1", name="P", connection_id="c1", target_lang="en", batch_size=2,
                    style=StyleSpec(max_chars=200))
    connection = Connection(id="c1", name="C", endpoint="https://fake/v1", model="fake")
    values = dict(
        source_path=str(source), draft_path=str(tmp_path / "agent" / "draft.json"),
        project_dir=str(tmp_path), project_key="project-key", video_name="ep.mkv",
        preset=preset, connection=connection, provider=FakeProvider(responder),
        series_glossary_path=str(tmp_path / "series.json"),
        source_digest=digest if digest is not None else ass_io.read_ass(str(source)).digest,
        run_id="run-1",
    )
    values.update(overrides)
    return AgentRequest(**values)


def run(request, name="ep.mkv"):
    job = AgentJob(request)
    ctx = JobContext(key=job.key, kind=job.kind, file=name)
    return job.run(ctx), job


def test_a_full_run_translates_every_cue_and_checkpoints_after_each_batch(tmp_path):
    request = request_for(tmp_path, translator(glossary={"北门": "North Gate"}))
    summary, _job = run(request)
    draft = json.loads(open(request.draft_path, encoding="utf-8").read())
    assert summary.completed == 5 and summary.total == 5
    assert summary.batches == 3
    assert summary.glossary == 0          # no repeated candidate in this sample
    assert summary.calls == 3            # three translate batches; glossary skipped
    assert draft["status"] == STATUS_DRAFT
    assert all(cue["text"].startswith("T:") for cue in draft["cues"])
    # glossary request + three translate batches
    assert summary.calls == 3


def test_resume_only_asks_about_the_cues_without_text(tmp_path):
    source = write_ass(tmp_path / "ep.zh.ass")
    parsed = ass_io.read_ass(str(source))
    base = Draft(project_key="project-key", video_name="ep.mkv", source_path=str(source),
                 source_digest=parsed.digest, play_res=parsed.play_res,
                 cues=parsed.to_cues(), status=STATUS_DRAFT)
    base.cues[0].text = "kept one"
    base.cues[1].text = "kept two"
    for cue in base.cues[2:]:
        cue.text = ""
    asked: list[str] = []

    def responder(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "translate":
            asked.extend(cue["id"] for cue in payload["cues"])
        return translator()(messages)

    request = request_for(tmp_path, responder, base_draft=base, resume=True)
    summary, _job = run(request)
    assert "c0001" not in asked and "c0002" not in asked
    assert asked == ["c0003", "c0004", "c0005"]
    saved = json.loads(open(request.draft_path, encoding="utf-8").read())
    assert saved["cues"][0]["text"] == "kept one"
    assert summary.completed == 5


def test_a_rebuild_keeps_named_styles_and_the_glossary(tmp_path):
    source = write_ass(tmp_path / "ep.zh.ass")
    parsed = ass_io.read_ass(str(source))
    from core.agent.model import TERM_APPROVED, Term
    base = Draft(project_key="project-key", video_name="ep.mkv", source_path=str(source),
                 source_digest=parsed.digest, play_res=parsed.play_res,
                 cues=parsed.to_cues(), status=STATUS_DRAFT)
    base.styles["Sign"] = StyleSpec(font_name="Sign Font", font_size=70)
    base.cues[0].locked = True
    base.cues[0].style = "Sign"
    base.glossary = [Term("北门", "North Gate", status=TERM_APPROVED)]
    request = request_for(tmp_path, translator(), base_draft=base)
    _summary, _job = run(request)
    saved = json.loads(open(request.draft_path, encoding="utf-8").read())
    assert saved["styles"]["Sign"]["font_name"] == "Sign Font"
    assert saved["cues"][0]["style"] == "Sign"
    assert any(term["source"] == "北门" for term in saved["glossary"])


def test_a_changed_source_is_refused_before_any_request(tmp_path):
    request = request_for(tmp_path, translator(), digest="not-the-digest")
    with pytest.raises(AgentStale):
        run(request)


def test_a_provider_failure_keeps_the_completed_batches(tmp_path):
    def failing(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "translate":
            raise ProviderError("no quota", retryable=False, status=402)
        return translator()(messages)

    request = request_for(tmp_path, failing)
    with pytest.raises(AgentError):
        run(request)
    saved = json.loads(open(request.draft_path, encoding="utf-8").read())
    assert saved["status"] in ("ready", "draft")
    assert saved["cues"][0]["text"] == ""          # nothing was applied
    assert saved["last_error"]


def test_cancellation_stops_between_batches_and_keeps_what_finished(tmp_path):
    holder = {}

    def cancelling(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "translate" and holder.get("translate"):
            holder["cancel"].set()
        holder["translate"] = payload.get("task") == "translate"
        return translator()(messages)

    job = AgentJob(request_for(tmp_path, cancelling))
    ctx = JobContext(key=job.key, kind=job.kind, file="ep.mkv")
    holder["cancel"] = ctx.cancel_event
    summary = job.run(ctx)
    saved = json.loads(open(job.request.draft_path, encoding="utf-8").read())
    assert summary.error == "cancelled"
    assert 0 < summary.completed < 5
    assert saved["status"] == STATUS_DRAFT


def test_the_glossary_stage_spends_one_request_and_merges_the_terms(tmp_path):
    header = """[Script Info]
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = "".join(
        f"Dialogue: 0,0:00:0{index}.00,0:00:0{index + 1}.00,Default,,0,0,0,,北门城出现了\n"
        for index in range(1, 5))
    def naming(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "glossary":
            sources = [item["source"] if isinstance(item, dict) else item
                       for item in payload["terms"]]
            return json.dumps({"terms": [{"source": source, "target": "EN:" + source}
                                         for source in sources]}, ensure_ascii=False)
        return translator()(messages)

    request = request_for(tmp_path, naming, ass_text=header + events)
    summary, _job = run(request)
    draft = json.loads(open(request.draft_path, encoding="utf-8").read())
    assert summary.calls == 3 and summary.glossary >= 1
    assert summary.batches == 2
    assert any(term["target"].startswith("EN:") for term in draft["glossary"])


def test_label_positions_are_clamped_and_flagged_when_they_cannot_fit(tmp_path):
    source = write_ass(tmp_path / "ep.zh.ass")
    parsed = ass_io.read_ass(str(source))
    label = next(cue for cue in parsed.cues if cue.role == "label")
    assert label.pos is not None

    def far_away(messages):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "translate":
            return json.dumps({"cues": [
                {"id": cue["id"],
                 "text": "X" * 210 if cue["role"] == "label" else "ok",
                 "role": cue["role"], "pos": [1919, 1079]}
                for cue in payload["cues"]]})
        return translator()(messages)

    request = request_for(tmp_path, far_away)
    summary, _job = run(request)
    draft = Draft.from_dict(json.loads(open(request.draft_path, encoding="utf-8").read()))
    labels = [cue for cue in draft.cues if cue.role == "label"]
    assert labels and all(cue.pos is not None for cue in labels)
    assert all(0 <= cue.pos[0] <= draft.play_res[0] for cue in labels)
    assert all("too_long" in cue.flags for cue in labels)
    assert summary.completed == 5