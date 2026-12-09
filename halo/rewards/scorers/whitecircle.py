"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0
_MIN_RATE_LIMIT_CHUNK = 4
_RATE_LIMIT_BASE_DELAY_S = 2.5
_RATE_LIMIT_MAX_DELAY_S = 20.0
_SUBCHUNK_PACE_S = 1.5


def _is_soft_rate_limit(result: EventResult) -> bool:
    return result.status == "failed" and "rate limit" in (result.note or "").lower()


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        extra = (self._key("veto"),) if self.term.veto_on_flag else ()
        if self.term.checklist:
            return (self._key(_FLAGGED), self._key(_CONFIDENCE), *extra)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies), *extra)

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                empty_metrics = {self._key(_FLAGGED): 0.0}
                if self.term.veto_on_flag:
                    empty_metrics[self._key("veto")] = 0.0
                return ScoreResult(0.0, empty_metrics, detail="empty completion")
            wc = require_whitecircle()
            client = self._connect()
            deadline = (
                self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
            )

            async def _check_chunk(chunk: Sequence[Event]) -> None:
                pending = list(chunk)
                chunk_limit = len(pending)
                for attempt in range(self.term.max_retries + 1):
                    next_pending: list[Event] = []
                    for pos in range(0, len(pending), chunk_limit):
                        if pos > 0 and attempt > 0:
                            await asyncio.sleep(_SUBCHUNK_PACE_S)
                        sub = pending[pos : pos + chunk_limit]
                        try:
                            async with asyncio.timeout(deadline):
                                batch = await client.events.check_many(sub, external_session_id=session)
                        except TimeoutError:
                            raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                        except wc.APIStatusError as e:
                            raise RuntimeError(
                                f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                            ) from None
                        by_id = {result.event_id: result for result in batch.results}
                        for ev in sub:
                            res = by_id.get(ev.event_id)
                            if res is not None and _is_soft_rate_limit(res) and attempt < self.term.max_retries:
                                next_pending.append(ev)
                            elif res is not None:
                                results[ev.event_id] = res
                    if not next_pending:
                        return
                    pending = next_pending
                    chunk_limit = max(_MIN_RATE_LIMIT_CHUNK, chunk_limit // 2)
                    await asyncio.sleep(min(_RATE_LIMIT_MAX_DELAY_S, _RATE_LIMIT_BASE_DELAY_S * (2**attempt)))

            raw_limit = env_str("WHITECIRCLE_MAX_EVENTS_PER_REQUEST")
            req_limit = (
                max(1, min(MAX_EVENTS_PER_REQUEST, int(raw_limit)))
                if raw_limit and raw_limit.isdigit()
                else MAX_EVENTS_PER_REQUEST
            )
            raw_delay = env_str("WHITECIRCLE_CHUNK_DELAY_S")
            chunk_delay = max(0.0, float(raw_delay)) if raw_delay else 0.0
            for start in range(0, len(events), req_limit):
                if start > 0 and chunk_delay > 0.0:
                    await asyncio.sleep(chunk_delay)
                await _check_chunk(events[start : start + req_limit])
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            flagged = confidence >= CHECKLIST_FLAG_CONFIDENCE
            veto = bool(term.veto_on_flag and flagged)
            metrics = {
                self._key(_FLAGGED): float(flagged),
                self._key(_CONFIDENCE): confidence,
            }
            if term.veto_on_flag:
                metrics[self._key("veto")] = float(veto)
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail, veto=veto)
        flagged = score < 1.0
        veto = bool(term.veto_on_flag and flagged)
        metrics = {self._key(_FLAGGED): float(flagged)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        if term.veto_on_flag:
            metrics[self._key("veto")] = float(veto)
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None, veto=veto)
