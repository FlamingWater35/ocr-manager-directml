"""The autonomous run: snapshot, glossary, translate in batches, style, save.

The job never touches the OCR output, the OCRA project or the review model.
Its only write is the agent draft checkpoint (and, on explicit export, a
separate ASS file). A failure keeps every completed batch on disk.

Stages
    1. snapshot    read the committed ASS, verify its digest, rebuild cues
    2. glossary    mine candidates, load the series glossary, ask once
    3. translate   batches of cues, one response per batch, applied atomically
    4. style       local: measure translated labels, choose a bounded anchor
    5. checkpoint  after every batch, by atomic JSON replace

Cancellation
    Checked before and after every provider call; a cancelled run keeps what
    it already applied and reports `cancelled`, never `finished`. A call that
    is already in flight is bounded by the connection's timeout, and its
    result is discarded if the cancel arrived first.

Staleness
    The source digest recorded in the request must equal the digest on disk
    when the run starts. If OCR replaced the file between the user pressing
    Generate and the worker starting, the run refuses rather than attaching
    old work to new cues.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

from core.agent import ass_io, glossary, novel, prompt, store
from core.agent.model import (
    FLAG_PLACEMENT,
    FLAG_TOO_LONG,
    ROLE_DIALOGUE,
    ROLE_LABEL,
    STATUS_DRAFT,
    STATUS_READY,
    Connection,
    Cue,
    Draft,
    NovelRef,
    Preset,
    StyleSpec,
    Term,
)
from core.agent.provider import ProviderError, ProviderResponse
from core.jobs.runner import JobContext

logger = logging.getLogger(__name__)

KIND = "agent"
RESPONSE_ATTEMPTS = 2
RETRY_BACKOFF_S = 1.5
EXCERPT_TERMS = 60


class AgentError(RuntimeError):
    pass


class AgentStale(AgentError):
    pass


class AgentCancelled(AgentError):
    pass


@dataclass
class AgentRequest:
    source_path: str
    draft_path: str
    project_dir: str
    video_name: str
    preset: Preset
    connection: Connection
    provider: object
    series_glossary_path: str
    source_digest: str = ""
    run_id: str = ""
    project_key: str = ""
    novel_path: str = ""
    novel_enabled: bool = False
    source_lang: str = "auto"
    target_lang: str = "en"
    base_draft: Draft | None = None
    resume: bool = False


@dataclass
class AgentSummary:
    draft_path: str
    completed: int = 0
    total: int = 0
    batches: int = 0
    calls: int = 0
    glossary: int = 0
    retried: int = 0
    error: str = ""

    def to_dict(self) -> dict:
        return {"draft_path": self.draft_path, "completed": self.completed, "total": self.total,
                "batches": self.batches, "calls": self.calls, "glossary": self.glossary,
                "retried": self.retried, "error": self.error}


class AgentJob:
    key = ""
    kind = KIND
    lane = "net"
    file: str | None = None
    priority = 0

    def __init__(self, request: AgentRequest):
        self.request = request
        self.key = f"agent:{request.video_name}:{request.run_id or int(time.time())}"
        self.file = request.video_name
        self._summary = AgentSummary(draft_path=request.draft_path)

    # --- run ---------------------------------------------------------------

    def run(self, ctx: JobContext) -> AgentSummary:
        request = self.request
        ctx.log(f"Subtitle Agent started for {request.video_name}\n")
        source = ass_io.read_ass(request.source_path)
        if request.source_digest and source.digest != request.source_digest:
            raise AgentStale("the OCR output changed after the draft was opened; reload the source")
        draft = self._draft(source)
        try:
            return self._run_stages(ctx, draft, stage_total=1 + (1 if "glossary" in request.preset.stages else 0)
                                    + (1 if "translate" in request.preset.stages else 0) + 1)
        except AgentCancelled:
            draft.completed = sum(1 for cue in draft.cues if cue.has_text())
            self._save(ctx, draft, STATUS_DRAFT if draft.is_usable() else STATUS_READY,
                       total=len(draft.cues))
            self._summary.completed = draft.completed
            self._summary.total = len(draft.cues)
            self._summary.error = "cancelled"
            ctx.log("Agent cancelled; the completed batches are kept\n")
            return self._summary
        except Exception as exc:
            draft.completed = sum(1 for cue in draft.cues if cue.has_text())
            draft.last_error = str(exc)[:500]
            self._save(ctx, draft, STATUS_DRAFT if draft.is_usable() else STATUS_READY,
                       total=len(draft.cues))
            self._summary.completed = draft.completed
            self._summary.total = len(draft.cues)
            self._summary.error = str(exc)[:500]
            if isinstance(exc, (AgentError, AgentStale)):
                raise
            raise AgentError(str(exc)) from exc

    def _run_stages(self, ctx: JobContext, draft: Draft, *, stage_total: int) -> AgentSummary:
        request = self.request
        stage_index = 0
        if "glossary" in request.preset.stages:
            stage_index += 1
            ctx.progress(0.08 + 0.12 * stage_index / stage_total, "Building glossary")
            self._glossary(ctx, draft)
            self._save(ctx, draft, "running")
        else:
            self._merge_series(draft)

        if "translate" in request.preset.stages:
            stage_index += 1
            self._translate(ctx, draft, stage_total, stage_index)
        else:
            for cue in draft.cues:
                if cue.locked:
                    continue
                cue.text = cue.source_text
                cue.flags = ass_io.text_flags(cue, draft.style)

        self._place(ctx, draft)
        draft.completed = sum(1 for cue in draft.cues if cue.has_text())
        draft.status = STATUS_DRAFT
        draft.last_error = ""
        self._save(ctx, draft, STATUS_DRAFT, total=len(draft.cues))
        self._summary.completed = draft.completed
        self._summary.total = len(draft.cues)
        self._summary.glossary = len(draft.glossary)
        ctx.log(f"Agent draft ready: {draft.completed}/{len(draft.cues)} cues, "
                f"{len(draft.glossary)} glossary terms\n")
        ctx.progress(1.0, "Draft ready")
        return self._summary

    # --- draft construction ------------------------------------------------

    def _draft(self, source: ass_io.AssSource) -> Draft:
        request = self.request
        base = request.base_draft
        translate = "translate" in request.preset.stages
        if base is not None and base.source_digest == source.digest and base.cues and request.resume:
            draft = base
            draft.run_id = request.run_id
            draft.status = "running"
            if not draft.styles:
                draft.style = request.preset.style
            # Cues that vanished from a newer source are not silently kept.
            fresh = {cue.id for cue in source.cues}
            draft.cues = [cue for cue in draft.cues if cue.id in fresh]
            if len(draft.cues) != len(source.cues):
                draft.cues = source.to_cues()
                for cue in draft.cues:
                    cue.text = "" if translate else cue.source_text
            self._merge_series(draft)
            return draft
        cues = source.to_cues()
        if translate:
            for cue in cues:
                cue.text = ""
        # Locked cues survive a regeneration: locking is the user's promise
        # that a line is settled, and a rebuild must not quietly undo it.
        if base is not None and base.source_digest == source.digest:
            locked = {item.id: item for item in base.cues if item.locked}
            for cue in cues:
                settled = locked.get(cue.id)
                if settled is not None:
                    cue.text = settled.text
                    cue.role = settled.role
                    cue.pos = settled.pos
                    cue.locked = True
                    cue.edited = settled.edited
                    cue.flags = settled.flags
                    cue.style = settled.style
                    cue.tags = settled.tags
        draft = Draft(
            project_key=request.project_key or request.project_dir,
            video_name=request.video_name,
            source_path=request.source_path,
            source_digest=source.digest,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            play_res=source.play_res,
            style=request.preset.style,
            styles=dict(base.styles) if base is not None else {},
            cues=cues,
            status="running",
            run_id=request.run_id,
            preset_id=request.preset.id,
            preset_name=request.preset.name,
            model=request.connection.model,
            novel=NovelRef(path=request.novel_path, enabled=bool(request.novel_enabled)),
        )
        # A rebuild keeps the user's named styles and glossary: they are work
        # about this series, not about one provider run. Locked cues may point
        # at a named style, and dropping it would make export fail.
        if base is not None:
            draft.glossary = list(base.glossary)
        self._merge_series(draft)
        return draft

    def _merge_series(self, draft: Draft) -> None:
        series = glossary.load_series_glossary(self.request.series_glossary_path)
        draft.glossary = glossary.merge_glossary(series, draft.glossary)

    # --- glossary stage ----------------------------------------------------

    def _glossary(self, ctx: JobContext, draft: Draft) -> None:
        candidates = glossary.build_candidates(draft.cues)
        draft.glossary = glossary.merge_glossary(draft.glossary, candidates)
        pending = [term for term in draft.glossary
                   if term.status == "suggested" and not term.target.strip()]
        if not pending:
            ctx.log("Glossary: nothing new to ask\n")
            return
        excerpts = self._excerpts(draft, [term.source for term in pending[:EXCERPT_TERMS]])
        messages = prompt.glossary_messages(terms=pending, target_lang=draft.target_lang,
                                            source_lang=draft.source_lang,
                                            excerpts=excerpts,
                                            guidance=self.request.preset.guidance)
        try:
            response = self._ask(ctx, messages)
            terms = prompt.parse_glossary_response(response.text, [term.source for term in pending])
        except (ProviderError, prompt.ResponseError) as exc:
            # A glossary is an aid, not a gate: translation can proceed with
            # source terms and the run says so in the log.
            ctx.log(f"Glossary skipped: {exc}\n")
            logger.warning("agent glossary skipped: %s", exc)
            return
        draft.glossary = glossary.apply_provider_terms(draft.glossary, terms,
                                                       requested=[term.source for term in pending])
        ctx.log(f"Glossary: {len(terms)} term(s) proposed\n")

    # --- translation stage -------------------------------------------------

    def _translate(self, ctx: JobContext, draft: Draft, stage_total: int, stage_index: int) -> None:
        pending = [cue for cue in draft.cues if not cue.locked and not cue.has_text()]
        if not pending:
            ctx.log("Translation: every cue already has text\n")
            return
        batch_size = max(1, int(self.request.preset.batch_size))
        batches = [pending[index:index + batch_size] for index in range(0, len(pending), batch_size)]
        terms = glossary.prompt_terms(draft.glossary)
        excerpts = self._excerpts(draft, [term.source for term in terms[:EXCERPT_TERMS]])
        base_fraction = 0.20 + 0.70 * (stage_index - 1) / max(1, stage_total)
        span = 0.70 / max(1, stage_total)

        for number, batch in enumerate(batches, start=1):
            if ctx.cancelled():
                raise AgentCancelled("cancelled")
            indexes = sorted(index for index in (draft.cue_index(cue.id) for cue in batch)
                             if index is not None)
            previous = [draft.cues[index - 1] for index in indexes[:1] if index > 0]
            following = [draft.cues[index + 1] for index in indexes[-1:] if index + 1 < len(draft.cues)]
            messages = prompt.translation_messages(
                cues=batch, previous=previous, following=following,
                target_lang=draft.target_lang, source_lang=draft.source_lang,
                terms=terms, excerpts=excerpts, guidance=self.request.preset.guidance,
                style=draft.style, styles=draft.style_catalog(), play_res=draft.play_res,
                allow_reposition=self.request.preset.allow_reposition,
                batch=number, total_batches=len(batches))
            result = self._ask_batch(ctx, messages, batch, draft, number, len(batches))
            prompt.apply_batch(draft, result)
            self._merge_series(draft)
            terms = glossary.prompt_terms(draft.glossary)
            self._summary.batches = number
            self._save(ctx, draft, "running", total=len(draft.cues))
            fraction = base_fraction + span * number / max(1, len(batches))
            ctx.progress(min(0.98, fraction), f"Translated {draft.completed}/{len(draft.cues)} cues")
            ctx.log(f"Batch {number}/{len(batches)}: {len(batch)} cue(s) applied\n")

    def _ask_batch(self, ctx: JobContext, messages: list[dict], batch: list[Cue], draft: Draft,
                   number: int, total: int) -> prompt.BatchResult:
        last: Exception | None = None
        for attempt in range(1, RESPONSE_ATTEMPTS + 1):
            try:
                response = self._ask(ctx, messages)
                return prompt.parse_translation_response(
                    response.text, batch, play_res=draft.play_res,
                    allow_reposition=self.request.preset.allow_reposition, style=draft.style,
                    styles=draft.style_catalog())
            except prompt.ResponseError as exc:
                last = exc
                self._summary.retried += 1
                ctx.log(f"Batch {number}/{total} rejected (attempt {attempt}): {exc}\n")
                if attempt == RESPONSE_ATTEMPTS:
                    break
                messages = list(messages) + [
                    {"role": "assistant", "content": exc.detail or "{}"},
                    {"role": "user",
                     "content": ("That answer could not be applied: " + str(exc) +
                                 ". Return the complete corrected JSON object with exactly one cue "
                                 "entry for every id in the request and no other ids.")},
                ]
        raise AgentError(f"batch {number}/{total} produced no valid response: {last}")

    def _ask(self, ctx: JobContext, messages: list[dict]) -> ProviderResponse:
        for attempt in range(1, RESPONSE_ATTEMPTS + 1):
            if ctx.cancelled():
                raise AgentCancelled("cancelled")
            try:
                response = self._ask_once(ctx, messages)
            except ProviderError as exc:
                if not exc.retryable or attempt == RESPONSE_ATTEMPTS:
                    raise
                ctx.log(f"Provider retry ({exc})\n")
                self._summary.retried += 1
                if ctx.cancel_event.wait(RETRY_BACKOFF_S * attempt):
                    raise AgentCancelled("cancelled") from None
                continue
            self._summary.calls += 1
            return response
        raise AgentError("no provider response")

    def _ask_once(self, ctx: JobContext, messages: list[dict]) -> ProviderResponse:
        return self.request.provider.complete(messages, cancel_event=ctx.cancel_event)

    # --- style / placement -------------------------------------------------

    def _place(self, ctx: JobContext, draft: Draft) -> None:
        spec = draft.style
        if "style" not in self.request.preset.stages and not self.request.preset.allow_reposition:
            for cue in draft.cues:
                if cue.role == ROLE_LABEL and cue.pos is None:
                    cue.flags = tuple(dict.fromkeys((*cue.flags, FLAG_PLACEMENT)))
            return
        boxes: list[tuple[int, int, int, int, int]] = []      # start_cs, end_cs, x, y, width
        moved = 0
        for cue in draft.cues:
            cue.flags = tuple(flag for flag in cue.flags if flag != FLAG_PLACEMENT)
            if cue.role != ROLE_LABEL or not cue.has_text():
                continue
            spec = draft.style_for(cue)
            width = _estimate_width(cue.text, spec)
            if cue.locked and cue.pos is not None:
                cue.pos, shifted = _clamp(cue.pos, width, draft.play_res, spec)
            else:
                anchor = cue.pos or (draft.play_res[0] // 2, int(draft.play_res[1] * 0.8))
                if self.request.preset.allow_reposition:
                    cue.pos, shifted = _clamp(anchor, width, draft.play_res, spec)
                else:
                    cue.pos, shifted = anchor, False
            if shifted:
                moved += 1
            usable = draft.play_res[0] - 2 * spec.margin_lr
            if width > usable:
                cue.flags = tuple(dict.fromkeys((*cue.flags, FLAG_PLACEMENT)))
            if cue.pos is None:
                cue.flags = tuple(dict.fromkeys((*cue.flags, FLAG_PLACEMENT)))
                continue
            # Nudge a label clear of another label on screen at the same time.
            height = spec.resolved_size() + 6
            for start, end, x, y, other_width in boxes:
                if cue.start_cs <= end and start <= cue.end_cs:
                    if abs(cue.pos[0] - x) < (width + other_width) / 2 and abs(cue.pos[1] - y) < height:
                        candidate = (cue.pos[0], max(spec.margin_v, cue.pos[1] - height))
                        if candidate[1] != cue.pos[1]:
                            cue.pos = candidate
                            moved += 1
                        else:
                            cue.flags = tuple(dict.fromkeys((*cue.flags, FLAG_PLACEMENT)))
                        break
            boxes.append((cue.start_cs, cue.end_cs, cue.pos[0], cue.pos[1], width))
            longest = max((len(line) for line in cue.text.split("\n")), default=0)
            if longest > spec.max_chars:
                cue.flags = tuple(dict.fromkeys((*cue.flags, FLAG_TOO_LONG)))
        if moved:
            ctx.log(f"Styling: {moved} label position(s) adjusted\n")

    # --- helpers -----------------------------------------------------------

    def _excerpts(self, draft: Draft, terms: list[str]) -> list[novel.Excerpt]:
        request = self.request
        if not (request.novel_path and request.novel_enabled):
            return []
        try:
            book = novel.load(request.novel_path)
        except novel.NovelError as exc:
            draft.novel.error = str(exc)
            logger.warning("agent novel unavailable: %s", exc)
            return []
        draft.novel.digest = book.digest
        draft.novel.chars = book.chars
        excerpts = book.search(terms)
        draft.novel.excerpts = len(excerpts)
        return excerpts

    def _save(self, ctx: JobContext, draft: Draft, status: str, *, total: int | None = None) -> None:
        draft.status = status
        store.save_draft(self.request.draft_path, draft)
        ctx.emit("agent_checkpoint", result={
            "path": self.request.draft_path,
            "revision": draft.revision,
            "completed": draft.completed,
            "total": total if total is not None else len(draft.cues),
            "status": status,
        })


# --------------------------------------------------------------------------
# Geometry: the app's own, deterministic choice
# --------------------------------------------------------------------------

def _estimate_width(text: str, spec: StyleSpec) -> int:
    """A conservative rendered width in PlayRes pixels, no font metrics.

    ASS fonts are not installed in the app's process and a QFontMetrics answer
    would differ from the player's libass anyway. The estimate over-counts
    Latin slightly and counts CJK as one full em, which is the direction that
    keeps a translated label inside the frame.
    """
    widest = 0
    size = spec.resolved_size()
    for line in text.split("\n"):
        width = 0.0
        for char in line:
            if char.isspace():
                width += size * 0.32
            elif ord(char) < 0x2E80:
                width += size * 0.58
            else:
                width += size * 1.0
        widest = max(widest, width)
    return int(widest)


def _clamp(pos: tuple[int, int], width: int, play_res: tuple[int, int],
           spec: StyleSpec) -> tuple[tuple[int, int], bool]:
    """Keep the anchor's bottom-centre box inside the frame, with margins."""
    screen_w, screen_h = play_res
    half = width / 2
    margin = max(4, spec.margin_lr)
    low = int(margin + half)
    high = int(screen_w - margin - half)
    x = pos[0]
    if low <= high:
        clamped_x = max(low, min(high, x))
    else:
        clamped_x = screen_w // 2
    y = max(spec.margin_v + spec.resolved_size(), min(screen_h - max(4, spec.margin_v), pos[1]))
    return (int(clamped_x), int(y)), (clamped_x != x or y != pos[1])