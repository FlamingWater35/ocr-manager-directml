"""The Subtitle Agent's Qt-free domain: model, glossary, novel, store, prompt."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from core.agent import glossary, novel, prompt, store
from core.agent.model import (
    Cue,
    Draft,
    ROLE_DIALOGUE,
    ROLE_LABEL,
    STATUS_READY,
    TERM_APPROVED,
    TERM_LOCKED,
    TERM_REJECTED,
    Term,
)
from core.agent.provider import FakeProvider, OpenAICompatibleProvider, ProviderError, anthropic_url, chat_url
from core.agent.provider import AnthropicProvider
from core.agent.model import Connection, StyleSpec
from core.agent.secrets import MemorySecrets, get_key, save_key


def cue(ident="c0001", text="你好，世界", start=0, end=100, **extra):
    return Cue(ident, start, end, extra.pop("role", ROLE_DIALOGUE), extra.pop("source", text),
               text, **extra)


# -- model ---------------------------------------------------------------

def test_draft_json_round_trip_keeps_edits_terms_and_novel_consent():
    draft = Draft(project_key="C:/p", video_name="ep.mkv", play_res=(1920, 1080),
                  cues=[cue(locked=True, edited=True, pos=None)], status=STATUS_READY)
    draft.glossary = [Term("北门", "North Gate", status=TERM_APPROVED, kind="name", count=2)]
    draft.novel.path = "C:/book.txt"
    draft.novel.enabled = True
    back = Draft.from_dict(json.loads(json.dumps(draft.to_dict())))
    assert back.cues[0].locked and back.cues[0].edited
    assert back.glossary[0].target == "North Gate"
    assert back.novel.enabled and back.novel.path == "C:/book.txt"
    assert back.play_res == (1920, 1080)


def test_draft_from_dict_drops_bad_cues_but_keeps_the_rest():
    data = {"cues": [{"id": "c0001", "start_cs": 0, "end_cs": 100, "source_text": "a", "text": "a"},
                     {"id": "c0002", "start_cs": "nope"}],
            "play_res": [0, -1]}
    draft = Draft.from_dict(data)
    assert [item.id for item in draft.cues] == ["c0001"]
    back = Draft.from_dict(data)
    assert back.play_res == (1920, 1080)


def test_counts_issues_and_usability():
    draft = Draft(cues=[cue("c0001", "a"), cue("c0002", "", role=ROLE_LABEL, pos=None),
                        cue("c0003", "line\nlong")])
    draft.cues[2].flags = ("too_long",)
    counts = draft.counts()
    assert counts["cues"] == 3 and counts["labels"] == 1
    assert counts["issues"] == 1
    assert [item.id for item in draft.untranslated()] == ["c0002"]
    assert draft.is_usable()


# -- glossary ------------------------------------------------------------

def test_candidates_need_repetition_and_keep_names():
    cues = [cue("c0001", "Alice"), cue("c0002", "Alice again"),
            cue("c0003", "他说：“北门”。"), cue("c0004", "“北门”关了"), cue("c0005", "北门开")]
    terms = glossary.build_candidates(cues)
    sources = {term.source for term in terms}
    assert "Alice" in sources
    assert "北门" in sources


def test_merge_precedence_never_lets_an_agent_downgrade_a_lock():
    suggested = Term("北门", "North gate", status="suggested")
    approved = Term("北门", "North Gate", status=TERM_APPROVED)
    locked = Term("北门", "Northgate", status=TERM_LOCKED)
    assert glossary.merge_glossary([suggested], [approved])[0].status == TERM_APPROVED
    assert glossary.merge_glossary([approved], [suggested])[0].target == "North Gate"
    merged = glossary.merge_glossary([locked], [suggested])
    assert merged[0].status == TERM_LOCKED and merged[0].target == "Northgate"


def test_apply_provider_terms_keeps_locked_and_rejected():
    working = [Term("北门", "Northgate", status=TERM_LOCKED),
               Term("bad", "x", status=TERM_REJECTED)]
    provided = [Term("北门", "North gate"), Term("bad", "y"), Term("new", "New")]
    result = glossary.apply_provider_terms(working, provided, requested=["北门", "bad", "new"])
    by_source = {term.source: term for term in result}
    assert by_source["北门"].target == "Northgate"
    assert by_source["bad"].status == TERM_REJECTED
    assert by_source["new"].target == "New"


def test_prompt_terms_only_send_usable_translations():
    terms = [Term("a", "A", status=TERM_APPROVED), Term("b", "", status=TERM_APPROVED),
             Term("c", "C", status="suggested"), Term("d", "D", status=TERM_REJECTED)]
    assert [term.source for term in glossary.prompt_terms(terms)] == ["a"]


def test_series_glossary_round_trip(tmp_path):
    path = str(tmp_path / "series.json")
    glossary.save_series_glossary(path, [Term("北门", "North Gate", status=TERM_APPROVED)])
    assert glossary.load_series_glossary(path)[0].target == "North Gate"
    assert glossary.series_id(str(tmp_path / "Some Show")) == "Some Show"


# -- novel ---------------------------------------------------------------

def test_novel_reads_utf8_and_gb18030(tmp_path):
    utf8 = tmp_path / "a.txt"
    utf8.write_text("第一章\n北门打开。他走了进去。", encoding="utf-8")
    assert "北门" in novel.load(str(utf8)).text
    gb = tmp_path / "b.txt"
    gb.write_bytes("第一章\n北门打开。".encode("gb18030"))
    assert "北门" in novel.load(str(gb)).text


def test_novel_search_returns_bounded_term_matched_excerpts(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text(("无关的一段。" * 30) + "\n" + ("北门很旧。" * 30) + "\n" + ("另一段。" * 30),
                    encoding="utf-8")
    found = novel.load(str(path)).search(["北门"], limit=2, max_chars=300)
    assert 1 <= len(found) <= 2
    assert all("北门" in item.text for item in found)
    assert all(len(item.text) <= 300 for item in found)


def test_novel_search_without_terms_is_empty(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("北门。", encoding="utf-8")
    assert novel.load(str(path)).search([]) == []


# -- store ---------------------------------------------------------------

def test_store_paths_are_stable_and_export_beside_the_video(tmp_path):
    layout = SimpleNamespace(cache_dir=str(tmp_path / "cache"), video_dir=str(tmp_path / "video"),
                             output_tag="zh")
    paths = store.paths_for(layout, "EP 01.mkv")
    assert paths.draft_path.endswith("draft.json")
    assert paths.export_path.endswith("EP 01.agent.zh.ass")
    assert store.paths_for(layout, "EP 01.mkv") == paths


def test_export_collision_refuses_a_foreign_file_and_replaces_our_own(tmp_path):
    draft = Draft(cues=[cue()])
    path = tmp_path / "out.ass"
    path.write_text("someone else's", encoding="utf-8")
    with pytest.raises(store.ExportCollision):
        store.export_preflight(str(path), draft)
    draft.exported_path = str(path)
    draft.exported_digest = store._digest(path.read_bytes())
    assert store.export_preflight(str(path), draft) == "replace"


def test_save_and_load_draft_round_trip(tmp_path):
    path = str(tmp_path / "draft.json")
    draft = Draft(cues=[cue()])
    store.save_draft(path, draft)
    loaded = store.load_draft(path)
    assert loaded is not None and loaded.cues[0].text == "你好，世界"
    assert store.delete_draft(path) and store.load_draft(path) is None


# -- provider ------------------------------------------------------------

def test_chat_url_accepts_a_base_or_full_endpoint():
    assert chat_url("https://x/v1") == "https://x/v1/chat/completions"
    assert chat_url("https://x/v1/") == "https://x/v1/chat/completions"
    assert chat_url("https://x/v1/chat/completions") == "https://x/v1/chat/completions"
    with pytest.raises(ProviderError):
        chat_url("")


def test_provider_sends_bearer_without_leaking_the_key_into_the_body():
    seen = {}

    def transport(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=json.loads(body))
        return 200, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    provider = OpenAICompatibleProvider(Connection(id="c", model="m", endpoint="https://x/v1"), "SECRET",
                                        transport=transport)
    response = provider.complete([{"role": "user", "content": "hi"}])
    assert response.text == "ok"
    assert seen["headers"]["Authorization"] == "Bearer SECRET"
    assert "SECRET" not in json.dumps(seen["body"])
    assert seen["body"]["model"] == "m"


def test_provider_rejects_a_credential_without_retrying():
    provider = OpenAICompatibleProvider(Connection(id="c"), "x",
                                        transport=lambda *a: (401, b"no"))
    with pytest.raises(ProviderError) as caught:
        provider.complete([{"role": "user", "content": "hi"}])
    assert not caught.value.retryable and caught.value.status == 401


def test_provider_marks_rate_limit_retryable():
    provider = OpenAICompatibleProvider(Connection(id="c"), "x",
                                        transport=lambda *a: (429, b"slow down"))
    with pytest.raises(ProviderError) as caught:
        provider.complete([{"role": "user", "content": "hi"}])
    assert caught.value.retryable


def test_fake_provider_consumes_queued_errors_first():
    fake = FakeProvider(errors=[ProviderError("first", retryable=True)])
    with pytest.raises(ProviderError):
        fake.complete([{"role": "user", "content": "{\"task\":\"glossary\"}"}])
    assert fake.complete([{"role": "user", "content": "{\"task\":\"glossary\"}"}]).text


def test_blank_key_forgets_the_stored_secret():
    store = MemorySecrets()
    save_key("agent-test", "SECRET", store)
    assert get_key("agent-test", store) == "SECRET"
    save_key("agent-test", "  ", store)
    assert get_key("agent-test", store) is None


# -- prompt --------------------------------------------------------------

def test_prompt_json_loader_tolerates_fences_and_prose():
    assert prompt.load_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert prompt.load_json_object('here you go: {"a": 2}') == {"a": 2}
    with pytest.raises(prompt.ResponseError):
        prompt.load_json_object("no json")


def test_translation_parser_requires_every_id_exactly_once():
    cues = [cue("c0001"), cue("c0002", "第二句")]
    good = json.dumps({"cues": [{"id": "c0001", "text": "Hello"},
                                {"id": "c0002", "text": "Second"}]})
    result = prompt.parse_translation_response(good, cues, play_res=(1920, 1080))
    assert [update.id for update in result.updates] == ["c0001", "c0002"]

    missing = json.dumps({"cues": [{"id": "c0001", "text": "Hello"}]})
    with pytest.raises(prompt.ResponseError) as caught:
        prompt.parse_translation_response(missing, cues, play_res=(1920, 1080))
    assert "c0002" in str(caught.value)

    unknown = json.dumps({"cues": [{"id": "c0001", "text": "a"},
                                   {"id": "c0002", "text": "b"},
                                   {"id": "c9999", "text": "c"}]})
    with pytest.raises(prompt.ResponseError):
        prompt.parse_translation_response(unknown, cues, play_res=(1920, 1080))


def test_translation_parser_rejects_braces_and_unsafe_positions():
    cues = [cue("c0001")]
    with pytest.raises(prompt.ResponseError):
        prompt.parse_translation_response(
            json.dumps({"cues": [{"id": "c0001", "text": "a {\\pos(1,2)}"}]}), cues,
            play_res=(1920, 1080))
    label = [cue("c0001", role=ROLE_LABEL, pos=(960, 80))]
    with pytest.raises(prompt.ResponseError):
        prompt.parse_translation_response(
            json.dumps({"cues": [{"id": "c0001", "text": "a", "pos": [99999, 10]}]}), label,
            play_res=(1920, 1080))


def test_apply_batch_skips_locked_cues_and_recomputes_flags():
    draft = Draft(play_res=(1920, 1080), cues=[cue("c0001"), cue("c0002")])
    draft.cues[1].locked = True
    draft.cues[1].text = "kept"
    result = prompt.BatchResult(updates=[prompt.CueUpdate("c0001", "Hello", "dialogue", None),
                                         prompt.CueUpdate("c0002", "replaced", "dialogue", None)])
    prompt.apply_batch(draft, result)
    assert draft.cues[0].text == "Hello"
    assert draft.cues[1].text == "kept"
    assert draft.completed == 2


def test_style_catalog_keeps_named_styles_and_resolves_a_cue_override():
    draft = Draft(play_res=(1920, 1080), cues=[cue("c0001"), cue("c0002", role=ROLE_LABEL,
                                                                pos=(960, 80))])
    draft.styles["Sign"] = StyleSpec(font_name="Sign Font", font_size=72, bold=True)
    assert set(draft.style_catalog()) >= {"Default", "Label", "Sign"}
    draft.cues[0].style = "Sign"
    assert draft.style_name_for(draft.cues[0]) == "Sign"
    assert draft.style_for(draft.cues[0]).font_name == "Sign Font"
    assert draft.style_name_for(draft.cues[1]) == "Label"
    assert draft.style_for(draft.cues[1]).resolved_size() == draft.style.label_size
    draft.cues[0].style = "Gone"
    assert draft.style_name_for(draft.cues[0]) == "Default"


def test_style_spec_json_round_trip_keeps_every_control_field():
    spec = StyleSpec(font_name="Noto Sans", font_size=64, bold=True, italic=True,
                     underline=True, strikeout=True, border_style=3, alignment=8,
                     spacing=1.5, angle=4.5, scale_x=110, scale_y=90, encoding=2)
    back = StyleSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert back == spec
    assert back.resolved_size() == 64


def test_anthropic_url_accepts_a_base_full_or_v1_endpoint():
    assert anthropic_url("https://api.anthropic.com") == "https://api.anthropic.com/v1/messages"
    assert anthropic_url("https://api.anthropic.com/v1") == "https://api.anthropic.com/v1/messages"
    assert anthropic_url("https://api.anthropic.com/v1/messages") == \
        "https://api.anthropic.com/v1/messages"


def test_anthropic_provider_extracts_system_and_returns_content_blocks():
    seen = {}

    def transport(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=json.loads(body))
        return 200, json.dumps({"content": [{"type": "text", "text": "ok"},
                                             {"type": "text", "text": "!"}]}).encode()

    provider = AnthropicProvider(Connection(id="c", model="claude", endpoint="https://api.anthropic.com",
                                            protocol="anthropic"), "SECRET", transport=transport)
    response = provider.complete([{"role": "system", "content": "Be exact."},
                                  {"role": "user", "content": "Hi"}])
    assert response.text == "ok!"
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "SECRET"
    assert seen["headers"]["anthropic-version"]
    assert "Authorization" not in seen["headers"]
    assert seen["body"]["system"] == "Be exact."
    assert seen["body"]["messages"] == [{"role": "user", "content": "Hi"}]
    assert "SECRET" not in json.dumps(seen["body"])


def test_translation_parser_accepts_named_style_any_cue_position_and_effects():
    draft = Draft(play_res=(1920, 1080), cues=[cue("c0001", role=ROLE_DIALOGUE)])
    draft.styles["Sign"] = StyleSpec(font_name="Sign Font")
    answer = json.dumps({"cues": [{"id": "c0001", "text": "Hello", "style": "sign",
                                   "pos": [400, 500], "tags": "\\fad(100,100)\\b1"}],
                         "styles": [{"name": "Title", "font_name": "Title Font",
                                     "font_size": 70, "primary_colour": "&H0000FFFF"}]})
    result = prompt.parse_translation_response(answer, draft.cues, play_res=draft.play_res,
                                                allow_reposition=True,
                                                styles=draft.style_catalog())
    update = result.updates[0]
    assert update.style == "Sign"                 # matched case-insensitively
    assert update.pos == (400, 500)               # a dialogue cue may move now
    assert update.tags.startswith("\\fad")
    assert result.styles["Title"].font_name == "Title Font"
    prompt.apply_batch(draft, result)
    assert draft.cues[0].style == "Sign"
    assert draft.styles["Title"].resolved_size() == 70
    assert "Sign" in draft.style_catalog()