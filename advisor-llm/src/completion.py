from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
import json
import math
from numbers import Real
from pathlib import Path
import signal
import threading
from time import perf_counter
from types import SimpleNamespace

import re

from openai import APITimeoutError

from config import (
    LLM_REQUEST_TIMEOUT_SECONDS,
    STRUCTURED_OUTPUT_PARAMETERS,
    current_llm_provider,
    llm_provider_configuration,
)


_USAGE_EVENTS = ContextVar("llm_usage_events", default=None)
_RESPONSE_STORE = ContextVar("llm_response_store", default=None)
_RESPONSE_SCOPE = ContextVar("llm_response_scope", default=None)


class LlmReplayError(RuntimeError):
    pass


class LlmRequestTimeoutError(RuntimeError):
    pass


class LlmCreditExhaustedError(RuntimeError):
    pass


@contextmanager
def _request_deadline(actor, task, model):
    """Enforce a wall-clock deadline when the synchronous client leaves a socket open."""
    if (
        threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "SIGALRM")
    ):
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def expire(_signal_number, _frame):
        raise LlmRequestTimeoutError(
            f"LLM request timed out after {LLM_REQUEST_TIMEOUT_SECONDS:g}s "
            f"for {actor}/{task} using {model}"
        )

    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, LLM_REQUEST_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        previous_delay, previous_interval = previous_timer
        if previous_delay:
            signal.setitimer(signal.ITIMER_REAL, previous_delay, previous_interval)


class _LlmResponseStore:
    def __init__(self, mode, directory, allow_existing=False):
        if mode not in {"live", "record", "replay"}:
            raise ValueError(f"Unknown LLM response mode: {mode}")
        if allow_existing and mode != "record":
            raise ValueError("allow_existing is valid only in record mode")
        self.mode = mode
        self.directory = Path(directory) if directory is not None else None
        self.positions = {}

        if mode == "live":
            if self.directory is not None:
                raise ValueError("Live LLM mode does not use a response directory")
            return
        if self.directory is None:
            raise ValueError(f"LLM {mode} mode requires a response directory")
        if mode == "record":
            self.directory.mkdir(parents=True, exist_ok=True)
            if any(self.directory.iterdir()) and not allow_existing:
                raise ValueError(
                    f"LLM record directory is not empty: {self.directory}"
                )
        elif not self.directory.is_dir():
            raise ValueError(
                f"LLM replay directory does not exist: {self.directory}"
            )

    def _request(self, actor, task, kwargs):
        scope = _RESPONSE_SCOPE.get()
        if not scope:
            raise LlmReplayError(
                f"LLM {self.mode} mode requires an active response scope"
            )
        request = {
            "provider": current_llm_provider(),
            "actor": actor,
            "task": task,
            "kwargs": kwargs,
        }
        try:
            canonical = json.dumps(
                request,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except TypeError as error:
            raise LlmReplayError(
                f"LLM request is not JSON serializable: {error}"
            ) from error
        key = sha256(canonical.encode("utf-8")).hexdigest()
        path = self.directory / scope / f"{key}.jsonl"
        return request, key, path

    def _append(self, actor, task, kwargs, entry):
        request, _, path = self._request(actor, task, kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"request": request, **entry}
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def record_response(self, actor, task, kwargs, response):
        self._append(actor, task, kwargs, {
            "status": "OK",
            "response": {
                "content": response.choices[0].message.content,
                "model": getattr(response, "model", None),
                "finish_reason": getattr(
                    response.choices[0],
                    "finish_reason",
                    None,
                ),
                "usage": response_usage(response),
            },
        })

    def record_error(self, actor, task, kwargs, error):
        self._append(actor, task, kwargs, {
            "status": "ERROR",
            "error": {
                "type": type(error).__name__,
                "message": str(error),
            },
        })

    def replay(self, actor, task, kwargs):
        _, key, path = self._request(actor, task, kwargs)
        if not path.is_file():
            raise LlmReplayError(
                f"Missing recorded LLM response for {actor}/{task}: {key}"
            )
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        position_key = (str(path.parent), key)
        position = self.positions.get(position_key, 0)
        if position >= len(records):
            raise LlmReplayError(
                f"Recorded LLM responses exhausted for {actor}/{task}: {key}"
            )
        # Technical failures are retained for audit but are not model outputs.
        while position < len(records) and records[position]["status"] == "ERROR":
            position += 1
        if position >= len(records):
            record = records[-1]
            error = record["error"]
            raise LlmReplayError(
                f"Recorded {error['type']} for {actor}/{task}: "
                f"{error['message']}"
            )
        self.positions[position_key] = position + 1
        record = records[position]

        stored = record["response"]
        usage = stored.get("usage") or {}
        response = SimpleNamespace(
            model=stored.get("model"),
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=stored.get("content")),
                finish_reason=stored.get("finish_reason"),
            )],
            usage=SimpleNamespace(
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                prompt_tokens_details=SimpleNamespace(
                    cached_tokens=usage.get("cached_tokens"),
                ),
                completion_tokens_details=SimpleNamespace(
                    reasoning_tokens=usage.get("reasoning_tokens"),
                ),
                cost=0.0,
            ),
        )
        _attach_response_usage(response, {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
            "cache_read_tokens": usage.get(
                "cache_read_tokens",
                usage.get("cached_tokens"),
            ),
            "cache_write_tokens": usage.get("cache_write_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "cache_read_cost_usd": 0.0,
            "cache_write_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "cost_usd": 0.0,
        })
        return response


def _field(value, name):
    if isinstance(value, dict):
        return value.get(name)
    field = getattr(value, name, None)
    if field is not None:
        return field
    model_extra = getattr(value, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get(name)
    return None


def _usage_value(usage, *names):
    for name in names:
        value = _field(usage, name)
        if isinstance(value, int):
            return value
    return None


def _usage_token_value(usage, details, *names):
    return _usage_value(details, *names) or _usage_value(usage, *names)


def _usage_cost(usage):
    value = _field(usage, "cost")
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)
    return None


def _header_cost(headers, name):
    if headers is None:
        return None
    value = headers.get(name)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _attach_response_usage(response, usage):
    """Keep transport-only accounting available to response recorders."""
    try:
        setattr(response, "_advisor_usage", usage)
    except (AttributeError, TypeError, ValueError):
        object.__setattr__(response, "_advisor_usage", usage)


def response_usage(response, response_headers=None):
    """Return the provider-reported usage in a JSON-safe form."""
    recorded = getattr(response, "_advisor_usage", None)
    if isinstance(recorded, dict):
        return deepcopy(recorded)

    usage = getattr(response, "usage", None)
    prompt_details = _field(usage, "prompt_tokens_details")
    completion_details = _field(usage, "completion_tokens_details")
    input_tokens = _usage_value(usage, "prompt_tokens", "input_tokens")
    output_tokens = _usage_value(usage, "completion_tokens", "output_tokens")
    total_tokens = _usage_value(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    total_cost = _usage_cost(usage)
    input_cost = None
    output_cost = None
    cache_read_cost = None
    cache_write_cost = None
    if response_headers is not None:
        input_cost = _header_cost(
            response_headers,
            "x-litellm-response-cost-input",
        )
        output_cost = _header_cost(
            response_headers,
            "x-litellm-response-cost-output",
        )
        cache_read_cost = _header_cost(
            response_headers,
            "x-litellm-response-cost-cache-read",
        )
        cache_write_cost = _header_cost(
            response_headers,
            "x-litellm-response-cost-cache-creation",
        )
        reported_total_cost = _header_cost(
            response_headers,
            "x-litellm-response-cost",
        )
        if reported_total_cost is not None:
            total_cost = reported_total_cost
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": _usage_token_value(
            usage,
            prompt_details,
            "cached_tokens",
            "cache_read_input_tokens",
        ),
        "cache_read_tokens": _usage_token_value(
            usage,
            prompt_details,
            "cached_tokens",
            "cache_read_input_tokens",
        ),
        "cache_write_tokens": _usage_token_value(
            usage,
            prompt_details,
            "cache_write_tokens",
            "cache_creation_input_tokens",
        ),
        "cache_read_cost_usd": cache_read_cost,
        "cache_write_cost_usd": cache_write_cost,
        "reasoning_tokens": _usage_value(completion_details, "reasoning_tokens"),
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": total_cost,
        # Kept for compatibility with prior artifacts and readers.
        "cost_usd": total_cost,
    }


def record_reused_llm_usage(actor, task, model, max_tokens, usage):
    """Account for a cached external answer as modeled, but not paid, work."""
    if not isinstance(usage, dict):
        raise ValueError("Reused LLM response must contain recorded usage")
    fields = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "cost_usd",
    )
    if any(field not in usage for field in fields):
        raise ValueError("Reused LLM response has incomplete recorded usage")
    optional_cost_fields = (
        "input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
    )
    values = {
        field: usage.get(field)
        for field in (*fields, *optional_cost_fields)
    }
    values["cache_read_tokens"] = usage.get(
        "cache_read_tokens",
        usage.get("cached_tokens"),
    )
    values["cache_write_tokens"] = usage.get("cache_write_tokens")
    values["cache_read_cost_usd"] = usage.get("cache_read_cost_usd")
    values["cache_write_cost_usd"] = usage.get("cache_write_cost_usd")
    if any(
        value is not None
        and (not isinstance(value, Real) or isinstance(value, bool))
        for value in values.values()
    ):
        raise ValueError("Reused LLM response has invalid recorded usage")
    events = _USAGE_EVENTS.get()
    if events is not None:
        events.append({
            "actor": actor,
            "task": task,
            "model": model,
            "max_tokens": max_tokens,
            "source": "RECOMMENDER_LEDGER",
            "status": "OK",
            "duration_seconds": 0.0,
            **values,
        })


def record_reused_llm_response(actor, task, kwargs, response, usage):
    """Record a ledger-served response in record mode for later replay."""
    store = _RESPONSE_STORE.get()
    if store is None or store.mode != "record":
        return
    _attach_response_usage(response, usage)
    store.record_response(actor, task, kwargs, response)


@contextmanager
def capture_llm_usage(events):
    token = _USAGE_EVENTS.set(events)
    try:
        yield events
    finally:
        _USAGE_EVENTS.reset(token)


def current_llm_usage_events():
    """Return the active usage sink, if this call runs inside an LLM scope."""
    return _USAGE_EVENTS.get()


@contextmanager
def use_llm_response_store(mode="live", directory=None, allow_existing=False):
    store = _LlmResponseStore(mode, directory, allow_existing)
    token = _RESPONSE_STORE.set(store)
    try:
        yield store
    finally:
        _RESPONSE_STORE.reset(token)


@contextmanager
def llm_response_scope(name):
    if not isinstance(name, str) or not name:
        raise ValueError("LLM response scope must be a non-empty string")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
    if any(character not in allowed for character in name):
        raise ValueError(f"Invalid LLM response scope: {name}")
    token = _RESPONSE_SCOPE.set(name)
    try:
        yield name
    finally:
        _RESPONSE_SCOPE.reset(token)


def _complete(client, actor, task, **kwargs):
    extra_body = deepcopy(
        llm_provider_configuration()["request_extra_body"]
    )
    extra_body.update(kwargs.get("extra_body") or {})
    if extra_body:
        kwargs["extra_body"] = extra_body
    else:
        kwargs.pop("extra_body", None)

    started = perf_counter()
    event = {
        "actor": actor,
        "task": task,
        "model": kwargs.get("model"),
        "max_tokens": kwargs.get("max_tokens"),
    }
    store = _RESPONSE_STORE.get()
    mode = store.mode if store is not None else "live"
    event["source"] = mode.upper()
    try:
        response_headers = None
        if mode == "replay":
            response = store.replay(actor, task, kwargs)
        else:
            with _request_deadline(actor, task, kwargs.get("model")):
                if current_llm_provider() == "litellm":
                    raw_response = (
                        client.with_raw_response.chat.completions.create(**kwargs)
                    )
                    response_headers = raw_response.headers
                    response = raw_response.parse()
                else:
                    response = client.chat.completions.create(**kwargs)
            usage = response_usage(response, response_headers)
            _attach_response_usage(response, usage)
            if mode == "record":
                store.record_response(actor, task, kwargs, response)
    except Exception as error:
        timeout = isinstance(error, (APITimeoutError, LlmRequestTimeoutError))
        credit_exhausted = getattr(error, "status_code", None) == 402
        if mode == "record":
            store.record_error(actor, task, kwargs, error)
        event.update({
            "status": "ERROR",
            "duration_seconds": perf_counter() - started,
            "error": (
                f"TIMEOUT: {error}"
                if timeout
                else f"{type(error).__name__}: {error}"
            ),
        })
        events = _USAGE_EVENTS.get()
        if events is not None:
            events.append(event)
        if timeout:
            raise LlmRequestTimeoutError(
                f"LLM request timed out for {actor}/{task} using "
                f"{kwargs.get('model')}"
            ) from error
        if credit_exhausted:
            raise LlmCreditExhaustedError(
                f"{current_llm_provider()} rejected the request because credits "
                "are unavailable "
                f"for {actor}/{task} using {kwargs.get('model')}. "
                "The experiment was stopped; add credits or wait for the account "
                "limit to clear, then resume."
            ) from error
        raise

    usage = response_usage(response, response_headers)
    event.update({
        "status": "OK",
        "duration_seconds": perf_counter() - started,
        "provider": current_llm_provider(),
        "provider_request_id": (
            response_headers.get("x-litellm-call-id")
            if response_headers is not None
            else None
        ),
        "provider_model": (
            response_headers.get("x-litellm-model-name")
            if response_headers is not None
            else None
        ),
        **usage,
    })
    events = _USAGE_EVENTS.get()
    if events is not None:
        events.append(event)
    return response


def complete(client, actor, task, *, schema_name=None, schema=None, **kwargs):
    if (schema_name is None) != (schema is None):
        raise ValueError("schema_name and schema must be supplied together")
    if schema is not None:
        kwargs["response_format"] = {
            "type": STRUCTURED_OUTPUT_PARAMETERS["type"],
            "json_schema": {
                "name": schema_name,
                "strict": STRUCTURED_OUTPUT_PARAMETERS["strict"],
                "schema": schema,
            },
        }
        extra_body = deepcopy(
            llm_provider_configuration()["structured_output_extra_body"]
        )
        extra_body.update(kwargs.get("extra_body") or {})
        if extra_body:
            kwargs["extra_body"] = extra_body
    return _complete(client, actor, task, **kwargs)


def complete_request_snapshot(
    *,
    actor,
    task,
    context,
    messages,
    schema_name,
    schema,
    options,
    decision_rule,
    repetitions=1,
):
    """Freeze the exact logical request before it reaches a provider.

    This is technical audit data.  The supplied context must already be an
    Advisor-public role context; callers must never pass User-private state.
    """
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    final_options = deepcopy(options)
    final_options["response_format"] = {
        "type": STRUCTURED_OUTPUT_PARAMETERS["type"],
        "json_schema": {
            "name": schema_name,
            "strict": STRUCTURED_OUTPUT_PARAMETERS["strict"],
            "schema": deepcopy(schema),
        },
    }
    extra_body = deepcopy(llm_provider_configuration()["structured_output_extra_body"])
    extra_body.update(final_options.get("extra_body") or {})
    if extra_body:
        final_options["extra_body"] = extra_body
    payload = {
        "actor": actor,
        "task": task,
        "context": deepcopy(context),
        "messages": deepcopy(messages),
        "schema_name": schema_name,
        "schema": deepcopy(schema),
        "options": final_options,
        "repetitions": repetitions,
        "decision_rule": decision_rule,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "context_sha256": sha256(json.dumps(
            payload["context"], ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "messages": payload["messages"],
        "messages_sha256": sha256(json.dumps(
            payload["messages"], ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "schema_name": schema_name,
        "schema": payload["schema"],
        "schema_sha256": sha256(json.dumps(
            payload["schema"], ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "options": final_options,
        "repetitions": repetitions,
        "decision_rule": decision_rule,
        "request_sha256": sha256(canonical.encode("utf-8")).hexdigest(),
    }


def parse_json_object(raw):
    if not isinstance(raw, str):
        raise ValueError("structured output must be a string")

    fenced = re.fullmatch(
        r"\s*```(?:json)?\s*(.*?)\s*```\s*",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        raw = fenced.group(1)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("structured output must be a JSON object")
    return parsed


_CACHE_EVENTS = ContextVar("cache_usage_events", default=None)


@contextmanager
def capture_cache_usage(events):
    token = _CACHE_EVENTS.set(events)
    try:
        yield events
    finally:
        _CACHE_EVENTS.reset(token)


def record_cache_usage(cache, hit):
    events = _CACHE_EVENTS.get()
    if events is not None:
        events.append({"cache": cache, "hit": bool(hit)})


def cache_usage_metrics(events):
    by_cache = {}
    for event in events:
        cache = by_cache.setdefault(event["cache"], {"hits": 0, "misses": 0})
        cache["hits" if event["hit"] else "misses"] += 1
    return {
        "cache_hit_count": sum(event["hit"] for event in events),
        "cache_miss_count": sum(not event["hit"] for event in events),
        "cache_by_type": by_cache,
    }


def usage_snapshot(llm_events, cache_events):
    llm_events = deepcopy(llm_events)
    cache_events = deepcopy(cache_events)
    metrics = {
        **llm_usage_metrics(llm_events),
        **cache_usage_metrics(cache_events),
    }
    if not llm_events:
        metrics["llm_total_tokens"] = 0
        metrics["llm_cost_usd"] = 0.0
        metrics["llm_input_cost_usd"] = 0.0
        metrics["llm_output_cost_usd"] = 0.0
        metrics["llm_cache_read_cost_usd"] = 0.0
        metrics["llm_cache_write_cost_usd"] = 0.0
        metrics["llm_total_cost_usd"] = 0.0
    return {
        **metrics,
        "llm_events": llm_events,
        "cache_events": cache_events,
    }


def paid_usage(llm_events):
    paid_events = [
        event
        for event in llm_events
        if event.get("source") in {None, "LIVE", "RECORD"}
    ]
    return usage_snapshot(paid_events, [])


def usage_cost_totals(usages):
    """Sum reported input, output, cache, and total costs across snapshots."""
    fields = {
        "input_cost_usd": "llm_input_cost_usd",
        "output_cost_usd": "llm_output_cost_usd",
        "cache_read_cost_usd": "llm_cache_read_cost_usd",
        "cache_write_cost_usd": "llm_cache_write_cost_usd",
        "total_cost_usd": "llm_total_cost_usd",
    }
    totals = {}
    for output, source in fields.items():
        values = [
            (
                usage.get("llm_cost_usd")
                if source == "llm_total_cost_usd"
                and usage.get(source) is None
                else usage.get(source)
            )
            for usage in usages
        ]
        totals[output] = (
            sum(values)
            if all(
                isinstance(value, Real) and not isinstance(value, bool)
                for value in values
            )
            else None
        )
    # Compatibility alias for existing readers.
    totals["cost_usd"] = totals["total_cost_usd"]
    return totals


def llm_usage_metrics(events):
    successful = [event for event in events if event["status"] == "OK"]
    known_tokens = [
        event["total_tokens"]
        for event in successful
        if event.get("total_tokens") is not None
    ]
    def reported_costs(field):
        return [
            (
                event.get("total_cost_usd", event.get("cost_usd"))
                if field == "total_cost_usd"
                else event.get(field)
            )
            for event in successful
            if (
                event.get("total_cost_usd", event.get("cost_usd"))
                if field == "total_cost_usd"
                else event.get(field)
            ) is not None
        ]

    known_costs = reported_costs("total_cost_usd")
    known_input_costs = reported_costs("input_cost_usd")
    known_output_costs = reported_costs("output_cost_usd")
    known_cache_read_costs = reported_costs("cache_read_cost_usd")
    known_cache_write_costs = reported_costs("cache_write_cost_usd")
    metrics = {
        "llm_call_count": len(events),
        "llm_live_call_count": sum(
            event.get("source") in {None, "LIVE", "RECORD"}
            for event in events
        ),
        "llm_replay_call_count": sum(
            event.get("source") == "REPLAY"
            for event in events
        ),
        "llm_recommender_ledger_reuse_count": sum(
            event.get("source") == "RECOMMENDER_LEDGER"
            for event in events
        ),
        "llm_success_count": len(successful),
        "llm_error_count": len(events) - len(successful),
        "llm_input_tokens": sum(
            event.get("input_tokens") or 0 for event in successful
        ),
        "llm_output_tokens": sum(
            event.get("output_tokens") or 0 for event in successful
        ),
        "llm_total_tokens": sum(known_tokens) if known_tokens else None,
        "llm_cached_tokens": sum(
            event.get("cached_tokens") or 0 for event in successful
        ),
        "llm_cache_read_tokens": sum(
            event.get("cache_read_tokens") or 0 for event in successful
        ),
        "llm_cache_write_tokens": sum(
            event.get("cache_write_tokens") or 0 for event in successful
        ),
        "llm_reasoning_tokens": sum(
            event.get("reasoning_tokens") or 0 for event in successful
        ),
        "llm_cost_usd": (
            sum(known_costs)
            if len(known_costs) == len(successful) and successful
            else None
        ),
        "llm_total_cost_usd": (
            sum(known_costs)
            if len(known_costs) == len(successful) and successful
            else None
        ),
        "llm_input_cost_usd": (
            sum(known_input_costs)
            if len(known_input_costs) == len(successful) and successful
            else None
        ),
        "llm_output_cost_usd": (
            sum(known_output_costs)
            if len(known_output_costs) == len(successful) and successful
            else None
        ),
        "llm_cache_read_cost_usd": (
            sum(known_cache_read_costs)
            if len(known_cache_read_costs) == len(successful) and successful
            else None
        ),
        "llm_cache_write_cost_usd": (
            sum(known_cache_write_costs)
            if len(known_cache_write_costs) == len(successful) and successful
            else None
        ),
        "llm_reported_cost_call_count": len(known_costs),
        "llm_duration_seconds": sum(
            event["duration_seconds"] for event in events
        ),
    }
    for field, output_name in (
        ("actor", "llm_by_actor"),
        ("task", "llm_by_task"),
        ("model", "llm_by_model"),
    ):
        groups = {}
        for event in events:
            name = event[field]
            group = groups.setdefault(name, {
                "calls": 0,
                "errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "reasoning_tokens": 0,
                "cost_usd": 0.0,
                "input_cost_usd": 0.0,
                "output_cost_usd": 0.0,
                "cache_read_cost_usd": 0.0,
                "cache_write_cost_usd": 0.0,
                "total_cost_usd": 0.0,
                "reported_cost_calls": 0,
                "duration_seconds": 0.0,
            })
            group["calls"] += 1
            group["errors"] += event["status"] == "ERROR"
            group["input_tokens"] += event.get("input_tokens") or 0
            group["output_tokens"] += event.get("output_tokens") or 0
            group["total_tokens"] += event.get("total_tokens") or 0
            group["cached_tokens"] += event.get("cached_tokens") or 0
            group["cache_read_tokens"] += event.get("cache_read_tokens") or 0
            group["cache_write_tokens"] += event.get("cache_write_tokens") or 0
            group["reasoning_tokens"] += event.get("reasoning_tokens") or 0
            for cost_field in ("input_cost_usd", "output_cost_usd"):
                if event.get(cost_field) is not None:
                    group[cost_field] += event[cost_field]
            for cost_field in (
                "cache_read_cost_usd",
                "cache_write_cost_usd",
            ):
                if event.get(cost_field) is not None:
                    group[cost_field] += event[cost_field]
            total_cost = event.get("total_cost_usd")
            if total_cost is None:
                total_cost = event.get("cost_usd")
            if total_cost is not None:
                group["total_cost_usd"] += total_cost
                group["cost_usd"] += total_cost
                group["reported_cost_calls"] += 1
            group["duration_seconds"] += event["duration_seconds"]
        metrics[output_name] = groups
    return metrics
