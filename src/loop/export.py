"""Read-only views of finished runs (ATIF-v1.8, HTML replay, terminal) through `core.redact()`:
`kernel` refused; replay adds `all` (all seats' private events & thoughts, never `kernel`)."""

from __future__ import annotations

import html
import io
import itertools
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.text import Text

from loop import __version__
from loop.core import Event, redact, scrub_tokens
from loop.store import EVENTS_FILE, bundled_text, read_events, read_jsonl, read_result, trial_dirs

ATIF_VERSION = "ATIF-v1.8"
SIDECARS = ("trajectory.json", "calls.jsonl", "turns.jsonl", "stdout.log")
STDOUT_TAIL = 2000  # lines of a seat's stdout.log a replay embeds

# ------------------------------------------------ vendored ATIF-v1.8 schema
# Mirrors Harbor's pydantic models (`harbor/models/trajectories/*.py`, all `extra="forbid"`).
def _obj(props: dict[str, Any], *required: str, nullable: bool = False) -> dict[str, Any]:
    return {"type": ["object", "null"] if nullable else "object", "properties": props,
            "required": list(required), "additionalProperties": False}


def _opt(*kinds: str) -> dict[str, Any]:
    return {"type": [*kinds, "null"]}


_EXTRA = _opt("object")
_SOURCE = _obj({"media_type": {"type": "string"}, "path": {"type": "string"},
                "duration_sec": _opt("number")}, "media_type", "path")
_CONTENT = {"anyOf": [{"type": "string"}, {"type": "array", "items": _obj(
    {"type": {"enum": ["text", "image", "audio"]}, "text": _opt("string"),
     "source": {"anyOf": [_SOURCE, {"type": "null"}]}}, "type")}]}
_INTS = {"type": ["array", "null"], "items": {"type": "integer"}}
_SUBAGENT_REF = _obj({"trajectory_id": _opt("string"), "session_id": _opt("string"),
                      "trajectory_path": _opt("string"), "extra": _EXTRA})
_OBSERVATION = _obj({"results": {"type": "array", "items": _obj({
    "source_call_id": _opt("string"), "content": {"anyOf": [_CONTENT, {"type": "null"}]},
    "subagent_trajectory_ref": {"type": ["array", "null"], "items": _SUBAGENT_REF},
    "extra": _EXTRA})}}, "results", nullable=True)
_TOOL_CALL = _obj({"tool_call_id": {"type": "string"}, "function_name": {"type": "string"},
                   "arguments": {"type": "object"}, "extra": _EXTRA},
                  "tool_call_id", "function_name", "arguments")
_METRICS = _obj({"prompt_tokens": _opt("integer"), "completion_tokens": _opt("integer"),
                 "cached_tokens": _opt("integer"), "cost_usd": _opt("number"),
                 "prompt_token_ids": _INTS, "completion_token_ids": _INTS,
                 "logprobs": {"type": ["array", "null"], "items": {"type": "number"}},
                 "extra": _EXTRA}, nullable=True)
_AGENT_ONLY = ("model_name", "reasoning_effort", "reasoning_content", "tool_calls", "metrics")
_STEP = {**_obj({"step_id": {"type": "integer", "minimum": 1}, "timestamp": _opt("string"),
                 "source": {"enum": ["system", "user", "agent"]}, "model_name": _opt("string"),
                 "reasoning_effort": _opt("string", "number"), "message": _CONTENT,
                 "reasoning_content": _opt("string"), "observation": _OBSERVATION,
                 "metrics": _METRICS, "extra": _EXTRA, "llm_call_count": _opt("integer"),
                 "tool_calls": {"type": ["array", "null"], "items": _TOOL_CALL},
                 "is_copied_context": _opt("boolean")}, "step_id", "source", "message"),
         # Harbor: LLM-only fields exist only on `source: "agent"` steps.
         "if": {"properties": {"source": {"const": "agent"}}},
         "else": {"properties": dict.fromkeys(_AGENT_ONLY, {"type": "null"})}}
ATIF_SCHEMA: dict[str, Any] = {"$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Agent Trajectory Interchange Format (ATIF-v1.8)",
    **_obj({"schema_version": {"const": ATIF_VERSION}, "session_id": _opt("string"),
        "trajectory_id": _opt("string"),
        "agent": _obj({"name": {"type": "string"}, "version": {"type": "string"},
                       "model_name": _opt("string"), "extra": _EXTRA, "tool_definitions": {
                           "type": ["array", "null"], "items": {"type": "object"}}},
                      "name", "version"),
        "steps": {"type": "array", "items": _STEP}, "notes": _opt("string"),
        "final_metrics": _obj({**dict.fromkeys(("total_prompt_tokens", "total_completion_tokens",
                                                "total_cached_tokens", "total_steps"),
                                               _opt("integer")),
                               "total_cost_usd": _opt("number"), "extra": _EXTRA}, nullable=True),
        "continued_trajectory_ref": _opt("string"), "extra": _EXTRA,
        "subagent_trajectories": {"type": ["array", "null"], "items": {"$ref": "#"}},
    }, "schema_version", "agent", "steps")}


def validate_atif(traj: dict[str, Any]) -> None:
    """Raise `jsonschema.ValidationError` unless `traj` is a strict ATIF-v1.8 trajectory."""
    import jsonschema

    jsonschema.validate(traj, ATIF_SCHEMA, cls=jsonschema.Draft202012Validator)
    ids = [step["step_id"] for step in traj["steps"]]
    if ids != list(range(1, len(ids) + 1)):
        raise jsonschema.ValidationError(f"step_id must run 1..N in order, got {ids}")


# ------------------------------------------------ redacted reads
def _seat_of(lens: str) -> str | None:
    """The one lens gate: `redact()` itself refuses `kernel` and anything malformed."""
    redact((), lens)
    return lens.partition(":")[2] or None


def _scrub(obj: Any) -> Any:
    return json.loads(scrub_tokens(json.dumps(obj)))


def _view(trial_dir: Path, lens: str) -> tuple[list[Event], dict[str, Any] | None]:
    """The trial's events through `lens` and its outcome's public projection (if sealed)."""
    outcome = read_result(trial_dir)
    raw = read_events(trial_dir / EVENTS_FILE) if (trial_dir / EVENTS_FILE).is_file() else []
    seen = [e for e in raw if e.vis == "public" or isinstance(e.vis, tuple)] if lens == "all" else (
        redact(raw, lens))  # `all` is only ever reached from `render_html`
    events = [Event.from_dict(_scrub(e.to_dict()) | {"seq": i}) for i, e in enumerate(seen)]
    return events, None if outcome is None else _scrub(outcome.public())


def _sidecars(trial_dir: Path, seat_id: str) -> dict[str, Any]:
    """One seat's own `seats/<seat_id>/` logs, capability URLs scrubbed."""
    out: dict[str, Any] = {}
    seat_dir = trial_dir / "seats" / seat_id
    for name, path in ((n, seat_dir / n) for n in SIDECARS):
        if any(p.is_symlink() for p in (seat_dir.parent, seat_dir, path)):
            raise ValueError(f"refusing symlinked seat log: {path}")
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")  # `.log`: plain lines, inert
        out[name] = _scrub(text.splitlines()[-STDOUT_TAIL:] if name.endswith(".log") else
                           read_jsonl(path) if name.endswith(".jsonl") else json.loads(text))
    return out


# ------------------------------------------------ ATIF export
def _step(event: Event, owners: dict[str, int]) -> dict[str, Any]:
    step: dict[str, Any] = {"step_id": event.seq + 1, "source": "agent" if event.seat else "system",
        "message": f"{event.kind} {json.dumps(event.data, sort_keys=True)}",
        "extra": {"seq": event.seq, "kind": event.kind, "seat": event.seat, "data": event.data}}
    if event.ts:
        step["timestamp"] = event.ts
    if event.kind == "action" and event.seat and isinstance(event.data.get("payload"), dict):
        aid = str(event.data.get("action_id"))
        while owners.setdefault(aid, event.seq) != event.seq:
            aid = f"{aid}:{event.seq}"
        step["tool_calls"] = [{"tool_call_id": aid, "function_name": str(event.data.get("name")),
                               "arguments": event.data["payload"]}]
    return step


def export_trial_atif(trial_dir: Path, lens: str = "public") -> dict[str, Any]:
    """One trial as a validated ATIF-v1.8 trajectory seen through `lens`."""
    seat_id, trial_dir = _seat_of(lens), Path(trial_dir)
    events, outcome = _view(trial_dir, lens)
    extra: dict[str, Any] = {"lens": lens} | (
        {} if seat_id is None else {"seat_sidecars": _sidecars(trial_dir, seat_id)})
    # Reserve each visible action ID for its first use before allocating retry IDs.
    owners = {str(e.data.get("action_id")): e.seq for e in reversed(events)
              if e.kind == "action" and e.seat and isinstance(e.data.get("payload"), dict)}
    traj = {"schema_version": ATIF_VERSION, "session_id": trial_dir.name,
            "agent": {"name": "loop", "version": __version__},
            "steps": [_step(e, owners) for e in events],
            "final_metrics": {"total_steps": len(events), "extra": {"outcome": outcome}},
            "extra": extra}
    validate_atif(traj)
    return traj


def export_atif(target: Path, lens: str = "public") -> dict[str, Any]:
    """Every trial of a job (or the one trial at `target`) as ATIF-v1.8 through `lens`."""
    _seat_of(lens)
    job_id, dirs = trial_dirs(Path(target))
    return {"schema_version": ATIF_VERSION, "job_id": job_id, "lens": lens,
            "trajectories": [export_trial_atif(d, lens) for d in dirs]}


# ------------------------------------------------ HTML replay (`loop view`)
def _inert_json(obj: Any) -> str:
    """JSON safe inside a `<script>` block: no `<`, `>` or `&` survives to end or open a tag."""
    text = json.dumps(obj, allow_nan=False)  # no sort_keys: the contract's metric order stays
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(target: Path, lens: str = "public") -> str:
    """A self-contained HTML replay of a job (or one trial) through `lens`; writes nothing."""
    seat_id = None if lens == "all" else _seat_of(lens)
    job_id, dirs = trial_dirs(Path(target))
    trials = []
    for trial_dir in dirs:
        events, outcome = _view(trial_dir, lens)
        entry: dict[str, Any] = {"trial_id": trial_dir.name, "outcome": outcome,
            "metric_order": list((outcome or {}).get("metrics") or {}), "events": [
                {"seq": e.seq, "kind": e.kind, "seat": e.seat, "ts": e.ts, "data": e.data,
                 "private": e.vis != "public"} | ({"owners": list(e.vis)} if lens == "all" and
                                                  e.vis != "public" else {}) for e in events]}
        if seat_id is not None:
            entry["sidecars"] = _sidecars(trial_dir, seat_id)
        if lens == "all":  # every seat's own thought stream, token-scrubbed like a seat lens
            seats = next((e.data.get("seats") for e in events if e.kind == "trial.start"), None)
            entry["all_sidecars"] = {s: {"calls": c.get("calls.jsonl", []), "stdout": c.get(
                "stdout.log", [])} for s in map(str, seats or ()) if re.fullmatch(r"\w[\w.-]*", s)
                for c in [_sidecars(trial_dir, s)]}
        trials.append(entry)
    page = bundled_text("viewer.html", "src/loop/viewer.html")
    fill = {"JOB": html.escape(job_id), "LENS": html.escape(lens), "COUNT": str(len(trials)),
            "VERSION": html.escape(__version__),
            "DATA": _inert_json({"job_id": job_id, "lens": lens, "trials": trials})}
    # One pass: a value (a job dir named `__LOOP_DATA__`) is never itself scanned for tokens.
    return re.sub(r"__LOOP_(JOB|LENS|COUNT|VERSION|DATA)__", lambda m: fill[m[1]], page)


# ------------------------------------------------ terminal formatting (human + AI)
# Every line is a Rich `Text` of `clean()`ed strings (never markup; `markup=False`), so event
# text can neither inject styles nor drive the terminal; ANSI only when `color` (TTY, no NO_COLOR).

_TONE = {**dict.fromkeys(("error", "fault", "failed", "crash", "timeout"), "red"),
         **dict.fromkeys(("rejected", "reject", "collapse", "void", "illegal"), "yellow"),
         **dict.fromkeys(("trade", "settle", "settled", "end", "win", "deal", "cleared",
                          "receipt", "completed"), "green")}
_ACTOR_KEYS = ("seat", "by", "from", "player")
_TAG_KEYS = ("template", "type", "kind")
_FLAT_KEYS = frozenset({"payload", "content", "fields", "args", "params"})
_INVARIANT = re.compile(r"(?:^|_)(?:conserved|solvent|valid|ok|balanced|consistent)$")
_VIOLATION = re.compile(r"(?:^|_)(?:violations?|conservation_error)$")
_SEAT_KEY = re.compile(r"^(.+?)_((?:seat|player|agent|firm|worker)_?\d+)$")
_USAGE = (("input_tokens", "input_tokens"), ("cache_read_tokens", "cache_read_input_tokens"),
          ("cache_write_tokens", "cache_creation_input_tokens"), ("output_tokens", "output_tokens"))
_BOUND = re.compile(r"^max_(.+)$|^(.+)_(?:limit|max)$")  # `max_rounds`, `outbreak_limit`
_OF_BOUND = ("", "s", "_played", "_found", "_used", "_spent", "_taken")  # of `max_rounds`...
_LEAD = ("pnl", "score", "profit", "reward", "payoff", "points", "return", "wealth", "best")
_WON = re.compile(r"^(.+)_won$")
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_NAMED = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _width() -> int:
    return max(40, shutil.get_terminal_size((100, 24)).columns)


def _render(rows: list[Any], color: bool, width: int | None = None) -> list[str]:
    """Rich renderables as lines: ANSI only when `color`, never markup, emoji or highlighting."""
    buf = io.StringIO()
    con = Console(file=buf, width=width or _width(), color_system="standard" if color else None,
                  force_terminal=color, markup=False, highlight=False, emoji=False)
    for row in rows:
        con.print(row, soft_wrap=isinstance(row, Text))
    return [line.rstrip() for line in buf.getvalue().splitlines()]


def clean(text: Any) -> str:
    """`text` with every control character (ANSI/OSC escapes, newlines, C1) made visible, so
    untrusted event text can neither forge terminal lines nor drive the terminal."""
    return _CONTROL.sub(lambda m: _NAMED.get(m[0], f"\\x{ord(m[0]):02x}"), str(text))


def _pair(val: Any) -> str | None:
    """An `[actor, number]` pair (an order book's best bid) as `seat_1@15`."""
    if (isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)
            and isinstance(val[1], int | float) and not isinstance(val[1], bool)):
        return f"{clean(val[0])}@{_short(val[1])}"
    return None


def _parts(val: dict[str, Any] | list[Any], limit: int) -> list[str]:
    """A container's items: `10×trader` for a uniform map, `k:v` pairs, nested ones braced."""
    def nest(v: Any) -> str:
        if not isinstance(v, dict | list):
            return _short(v, limit)
        return _pair(v) or "{["[isinstance(v, list)] + _short(v, limit) + "}]"[isinstance(v, list)]
    if isinstance(val, list):
        return [pair] if (pair := _pair(val)) else [nest(v) for v in val]
    vals = list(val.values())
    if len(vals) >= 3 and all(v == vals[0] for v in vals) and not isinstance(vals[0], dict | list):
        return [f"{len(vals)}×{_short(vals[0], limit)}"]
    return [f"{clean(k)}:{nest(v)}" for k, v in val.items()]


def _short(val: Any, limit: int = 64) -> str:
    """One value, compact; nested data is cut at item boundaries (`…+3`), never mid-token."""
    if isinstance(val, bool) or val is None:
        return str(val).lower()
    if isinstance(val, int | float):
        return str(val) if isinstance(val, int) else f"{val:{'.4g' if abs(val) < 1e4 else '.0f'}}"
    if not isinstance(val, dict | list) or limit < 8:
        text = clean(val) if not isinstance(val, dict | list) else "…"
        return text if len(text) <= limit else text[:max(1, limit - 1)] + "…"
    out, parts = "", _parts(val, max(8, limit // 2))
    for i, part in enumerate(parts):
        if out and len(out) + len(part) + 1 > limit:
            return f"{out} …+{len(parts) - i}"
        out = f"{out} {part}" if out else part
    return out or ("[]" if isinstance(val, list) else "{}")


def _items(data: dict[str, Any], drop: Any = (), limit: int = 64,
           depth: int = 0) -> list[tuple[str, str]]:
    """`(key, value)` items minus empties; wrappers flatten: `content={fields:{p:60},template:x}`
    reads `x p=60`."""
    out: list[tuple[str, str]] = []
    for k, v in data.items():
        if k in drop or v in ({}, [], ""):
            continue
        tkey = next((t for t in _TAG_KEYS if isinstance(v, dict) and isinstance(v.get(t), str)), "")
        if isinstance(v, dict) and depth < 3 and (tkey or k in _FLAT_KEYS or (
                len(v) == 1 and isinstance(next(iter(v.values())), dict))):
            out += [("", clean(v[tkey]))] if tkey else []
            out += _items(v, {tkey}, limit, depth + 1)
        else:
            out.append((clean(k), _short(v, limit)))
    return out


def _parts_of(kind: str, data: dict[str, Any], seat: str | None, drop: Any = (),
              limit: int = 64) -> tuple[str | None, list[tuple[str, str]]]:
    """(actor, items): the actor is `seat`, else `data.seat|by|from|player`, never repeated."""
    actor = seat or next((v for k in _ACTOR_KEYS if isinstance(v := data.get(k), str) and v), None)
    skip = {k for k in _ACTOR_KEYS if data.get(k) == actor} | set(drop) | (
        {"metrics"} if kind == "trial.end" else set())  # the outcome already shows them
    lead = []
    if kind == "action":  # the kernel's action events: `order side=YES shares=5`
        skip |= {"action_id", "name"}
        lead = [("", clean(data["name"]))] if "name" in data else []
    return actor, lead + _items(data, skip, limit)


def _tone(kind: str) -> str:
    """Colour by whole word (`trial.end` is green, `spend` is not)."""
    return next((_TONE[w] for w in re.split(r"[^a-z]+", kind.lower()) if w in _TONE), "cyan")


def _texts(items: list[tuple[str, str]]) -> list[Text]:
    return [Text.assemble((f"{k}=", "dim"), v) if k else Text(v, style="bold") for k, v in items]


def _event_row(kind: str, data: dict[str, Any], seat: str | None, seq: int | None, prefix: str,
               drop: Any = (), limit: int = 64) -> tuple[Text, list[Text]]:
    """A fixed-width head (`seq kind actor`) and the body's items."""
    lead = f"[{clean(prefix)}] " if prefix else (f"  {seq:>4} " if seq is not None else "  ")
    if kind == "tick":
        awaiting = data.get("awaiting")
        extra = f" · awaiting {len(awaiting)}" if isinstance(awaiting, list) else ""
        return Text(f"{lead}── tick {clean(data.get('tick', '?'))}{extra} ──", style="dim"), []
    actor, items = _parts_of(kind, data, seat, drop, limit)
    return Text.assemble(lead, (f"{clean(kind):<16}", _tone(kind)), " ",
                         (f"{clean(actor or ''):<8}", "bold"), " "), _texts(items)


def _wrap(head: Text, items: list[Text], width: int) -> list[Text]:
    """Pack items after `head`; continuation lines hang under the body, never at column 0."""
    pad, lines, used = head.cell_len, [head.copy()], 0
    room = max(20, width - pad)
    for item in items:
        cuts, at = [], 0
        while len(item) - at > room:  # an over-long item breaks at its last space that fits
            at = (item.plain.rfind(" ", at + 1, at + room) + 1) or at + room
            cuts.append(at)
        for chunk in item.divide(cuts):
            if used and used + 1 + chunk.cell_len > room:
                lines.append(Text(" " * pad))
                used = 0
            elif used:
                lines[-1].append(" ")
                used += 1
            lines[-1].append_text(chunk)
            used += chunk.cell_len
    return lines


def format_event_line(kind: str, data: dict[str, Any], *, seat: str | None = None,
                      seq: int | None = None, prefix: str = "", color: bool | None = None) -> str:
    """One event as one aligned terminal line (`loop run`'s live stream)."""
    head, items = _event_row(kind, data, seat, seq, prefix)  # every field, nothing dropped
    return _render([head + Text(" ").join(items)], use_color() if color is None else color)[0]


def _burst(run: list[dict[str, Any]]) -> tuple[Text, list[Text]]:
    """3+ same-shape events as one row: shared items once, then `actor value` per event."""
    rows = [_parts_of(e["kind"], e["data"], e.get("seat"), limit=120) for e in run]
    common = [it for it in rows[0][1] if all(it in items for _, items in rows)]
    varying = [[it for it in items if it not in common] for _, items in rows]
    keys = {k for v in varying for k, _ in v}
    single = len(keys) == 1 and all(len(v) == 1 for v in varying)
    each = [Text.assemble((f"{clean(actor)} " if actor else "", "bold"), " ".join(
        v if single else f"{k}={v}" if k else v for k, v in its) or "·", (" ·", "dim"))
            for (actor, _), its in zip(rows, varying, strict=True)]
    each[-1].right_crop(2)
    kind = run[0]["kind"]
    return Text.assemble(f"  {run[0]['seq']:>4} ", (f"{clean(kind):<16}", _tone(kind)), " ", (
        f"×{len(run):<7}", "bold"), " "), _texts(common) + (
        [Text(f"{keys.pop()}:", style="dim")] if single else []) + each


def _repeats(prev: dict[str, Any] | None, data: dict[str, Any]) -> set[str]:
    """Keys a snapshot repeats from its last same-kind event, if one is nested (an order book)."""
    same = {k for k, v in data.items() if prev and k in prev and prev[k] == v}
    return same if any(isinstance(data[k], dict | list) and data[k] for k in same) else set()


def format_events(events: list[dict[str, Any]], *, color: bool = False,
                  width: int | None = None) -> list[str]:
    """`loop inspect`'s event stream: bursts folded, repeated snapshots reduced to the diff."""
    w, rows, last = width or _width(), [], {}
    for run in [list(r) for _, r in itertools.groupby(events, lambda e: (  # same kind and keys
            e["kind"], tuple(sorted(e["data"])), e["seq"] if e["kind"] == "tick" else 0))]:
        if len(run) >= 3:
            rows += _wrap(*_burst(run), w)
            continue
        for e in run:
            key = (e["kind"], e.get("seat"))
            same = _repeats(last.get(key), e["data"]) if e["kind"] != "tick" else set()
            last[key] = e["data"]
            head, items = _event_row(e["kind"], e["data"], e.get("seat"), e["seq"], "", same, 120)
            note = "(unchanged)" if same and len(same) == len(e["data"]) else f"(+{len(same)} same)"
            rows += _wrap(head, items + ([Text(note, style="dim")] if same else []), w)
    return _render(rows, color, w)


def _split_metrics(metrics: dict[str, Any], seats: tuple = ()) -> tuple[dict, dict, dict]:
    """(invariants -> ok, seat groups by prefix, named scores first, the rest), contract order.
    A group's keys end in a real seat id (`score_alice`; `seats` longest first) or `_seat_3`."""
    inv, groups, rest = {}, {}, {}
    for k, v in metrics.items():
        num = isinstance(v, int | float) and not isinstance(v, bool)
        seat = next((s for s in seats if k.endswith("_" + s)), None) or (
            (m := _SEAT_KEY.match(k)) and m[2])
        if num and _VIOLATION.search(k):
            inv[k] = v == 0
        elif _INVARIANT.search(k) and isinstance(v, int | float) and v in (0, 1):
            inv[k] = bool(v)
        elif num and seat:
            groups.setdefault(k[:-len(seat) - 1], {})[seat] = v
        else:
            rest[k] = v
    return inv, dict(sorted(groups.items(), key=lambda kv: _rank(kv[0]))), rest


def _rank(name: str) -> int:
    """How surely a seat group is a score (`pnl` 0, `score` 1, ...); other names rank last."""
    return next((i for i, w in enumerate(_LEAD) if w in name.split("_")), len(_LEAD))


def _grid(metrics: dict[str, Any], width: int) -> list[Text]:
    """Aligned `key value` cells packed into `width` columns: a cell is never split."""
    cells = [(clean(k), "none" if k == "winner" and v == -1 else _short(v, 24),
              "dim" if k == "winner" and v == -1 else
              "red" if isinstance(v, int | float) and v < 0 else "bold")
             for k, v in metrics.items()]
    vw = max((len(v) for _, v, _ in cells), default=0)
    kw = max(4, min(max((len(k) for k, _, _ in cells), default=0), 30, width - vw - 8))
    return _wrap(Text("  "), [Text.assemble((f"{k if len(k) <= kw else k[:kw - 1] + '…':<{kw}} ",
        "dim"), (f"{v:>{vw}}  ", tone)) for k, v, tone in cells], width)


def format_metrics_lines(metrics: dict[str, Any], *, color: bool | None = None, width: int | None
                         = None, seats: tuple[str, ...] = (), collapse: bool = True) -> list[str]:
    """Metrics in contract order: invariants ✓/✗, ranked seat standings, a width-fit grid."""
    if not metrics:
        return []
    w = width or _width()
    inv, groups, rest = _split_metrics(metrics, seats)
    rows: list[Text] = [Text("  metrics:", style="bold")]
    if bad := [k for k, ok in inv.items() if not ok]:
        rows.append(Text(f"  ✗ invariants {len(inv) - len(bad)}/{len(inv)}: " + " ".join(
            f"{clean(k)}={_short(metrics[k])}" for k in bad), style="bold red"))
    elif inv:
        rows.append(Text(f"  ✓ invariants {len(inv)}/{len(inv)} ({', '.join(map(clean, inv))})",
                         style="green"))
    c = use_color() if color is None else color
    for prefix, vals in groups.items():
        rows += _standings(clean(prefix), vals, c, w, collapse)
    return _render(rows + (_grid(rest, w) if rest else []), c, w)


def _standings(name: str, vals: dict[str, float], bars: bool, width: int,
               collapse: bool = True) -> list[Text]:
    """0/1 flags as ✓/✗ chips; else best first (past 10, if `collapse`: top 5, `(+N more)`,
    bottom 3), on a TTY barred, diverging from a `│` zero axis when any value is negative."""
    if all(v in (0, 1) for v in vals.values()):
        return _wrap(Text(f"  {name}: ", style="bold"), [Text(f"{mark} " + " ".join(
            clean(s) for s, v in vals.items() if v == want), tone) for mark, want, tone in (
                ("✓", 1, "green"), ("✗", 0, "dim")) if want in vals.values()], width)
    shown = {s: ("+" if v > 0 else "") + _short(v) for s, v in vals.items()}
    pad, vpad = (max(map(len, vals)), max(map(len, shown.values()))) if bars else (0, 0)
    neg, top = any(v < 0 for v in vals.values()), max(map(abs, vals.values())) or 1
    half = max(4, min(30, width - pad - vpad - 8)) // (2 if neg else 1)

    def cell(seat: str, v: float) -> Text:
        n, tone = max(v != 0, round(abs(v) / top * half)), "green" if v > 0 else "red" * (v < 0)
        axis = (" " * (half - n) + "█" * n if v < 0 else " " * half) + "│" if neg else ""
        bar = f" {axis}{'█' * n * (v > 0 or not neg)}" if bars else ""
        return Text.assemble(f"{clean(seat):<{pad}} ", (f"{shown[seat]:>{vpad}}", tone),
                             (bar.rstrip(), tone))
    cells = [cell(*kv) for kv in sorted(vals.items(), key=lambda kv: -kv[1])]
    if collapse and len(cells) > 10:
        cells[5:-3] = [Text(f"(+{len(cells) - 8} more)", "dim")]
    if bars:
        return [Text(f"  {name}:", "bold"), *(Text("    ") + c for c in cells)]
    return _wrap(Text(f"  {name}: ", style="bold"), cells, width)


def _verdict(metrics: dict[str, Any], final: dict[str, Any]) -> tuple[str, bool]:
    """(`MAFIA WON` | `TEAM LOST` | '', lost) from the final event or the sealed metrics only:
    an earlier event's `winner` (an auction round's) never names the trial's."""
    win, team = final.get("winner"), final.get("team_won")
    if isinstance(win, str) and win:
        return ("DRAW" if win == "draw" else f"{clean(win).upper()} WON"), False
    if isinstance(team, bool):
        return ("TEAM WON" if team else "TEAM LOST"), not team
    flags = {m[1]: v for k, v in metrics.items() if (m := _WON.match(k)) and v in (0, 1)}
    won, lost = [k for k, v in flags.items() if v == 1], flags == {"team": 0}
    return (f"{clean(won[0]).upper()} WON" if len(won) == 1 else "TEAM LOST" if lost else ""), lost


def _lead(name: str, vals: dict[str, float]) -> str:
    """`leader seat_1 pnl +147 (+30 over seat_3)`, `(tied)` when the top two are level."""
    (seat, v), *rest = sorted(vals.items(), key=lambda kv: -kv[1])
    gap = "" if not rest else " (tied)" if v == rest[0][1] else (
        f" (+{_short(v - rest[0][1])} over {clean(rest[0][0])})")
    return f"leader {clean(seat)} {name} {'+' if v > 0 else ''}{_short(v)}{gap}"


def _outcome(r: dict[str, Any], events: list[dict[str, Any]], seats: tuple = ()) -> list[Text]:
    """`▶ MAFIA WON · Mafia reached parity · leader seat_1 pnl +147`, then each exactly capped
    metric's gauge (`outbreaks 10/6 ████████████▶`): red only once a limit breaks or loses."""
    metrics, status = r.get("metrics") or {}, r.get("status")
    final = next((e["data"] for e in reversed(events) if e["kind"] not in ("trial.end", "tick")
                  ), {})  # the trial's last word: only it (or the sealed metrics) names a winner
    (verdict, lost), why = _verdict(metrics, final), final.get("reason") or final.get("cause")
    _, groups, rest = _split_metrics(metrics, seats)
    lead = next(((k, v) for k, v in groups.items() if _rank(k) < len(_LEAD) and not all(
        x in (0, 1) for x in v.values())), None)  # never `errors`: it may be lower-is-better
    bits = [f"{clean(r.get('fault'))} fault" if status == "error" else
            "" if status == "completed" else clean(status).upper(), verdict,
            (clean(why).replace("_", " ").capitalize() if re.fullmatch(r"[a-z0-9_]+", why)
             else clean(why)) if isinstance(why, str) and why != r.get("reason") else "",
            _lead(clean(lead[0]), lead[1]) if lead else ""]
    tone = "bold red" if status == "error" or lost else "bold green"
    out = [Text("  ▶ " + " · ".join(b for b in bits if b), tone)] if any(bits) else []
    caps = {m[1] or m[2]: v for e in events for k, v in e["data"].items() if isinstance(
        v, int | float) and not isinstance(v, bool) and v > 0 and (m := _BOUND.match(k))}
    for k, v in rest.items():
        cap = next((c for n, c in caps.items() if n == k + "s" or k in [n + x for x in _OF_BOUND]),
                   None)  # exact: `max_bid` never caps `bid_volume`; `max_rounds` does `rounds`
        if isinstance(v, int | float) and not isinstance(v, bool) and cap:
            full, over = max(0, min(12, round(v / cap * 12))), v > cap
            tone = "red" if over or (lost and v >= cap) else "cyan"
            out.append(Text.assemble(f"  {clean(k)} ", (f"{_short(v)}/{_short(cap)} ", "bold"), (
                "█" * full, tone), ("░" * (12 - full), "dim"), ("▶" * over, tone)))
    return out


def _token_totals(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {k: sum(int(r.get(k) or 0) for r in rows)
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}


def format_calls_lines(calls: dict[str, list[dict[str, Any]]], *, color: bool = False) -> list[str]:
    """Render per-seat LLM call totals plus compact turn digests."""
    rows: list[Text] = []
    for seat_id, seat_calls in sorted(calls.items()):
        pt, ct, cached = _token_totals(seat_calls).values()
        pct = f" ({round(100 * cached / pt)}% cached)" if pt and cached else ""
        tok = f" · {pt} in{pct}, {ct} out" if (pt or ct) else ""
        rows.append(Text(f"  {clean(seat_id)}: {len(seat_calls)} model call(s){tok}", "bold"))
        for idx, row in enumerate(seat_calls[:12], 1):
            note = str(row.get("reasoning") or row.get("thinking") or row.get("text") or "").strip()
            snippet = f" — {_short(note.splitlines()[0], 72)}" if note else ""
            rows.append(Text(f"    #{idx} {clean(row.get('model', ''))}{snippet}".rstrip(), "dim"))
        if len(seat_calls) > 12:
            rows.append(Text(f"    ... +{len(seat_calls) - 12} more in "
                             f"seats/{clean(seat_id)}/calls.jsonl", "dim"))
    return _render(rows, color)


def _blocks(obj: dict[str, Any]) -> list[dict[str, Any]]:
    msg = obj.get("message") if obj.get("type") == "assistant" else None
    content = msg.get("content") if isinstance(msg, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def stream_digest(lines: list[str]) -> dict[str, Any]:
    """A seat's `stdout.log` (claude-code stream-json): turns, tools, tokens, cost, stop, last."""
    tools, kinds, turns, last, plain, res = Counter(), Counter(), set(), "", "", {}
    for line in lines:
        try:
            obj = json.loads(line)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            plain = str(line).strip() or plain
            continue
        res = obj if obj.get("type") == "result" else res
        for b in (blocks := _blocks(obj)):
            kinds[b.get("type")] += 1
            tools.update([re.sub(r"^mcp__[^_]+__", "", str(b.get("name")))] * (
                b.get("type") == "tool_use"))
            last = str(b.get("text") or "").strip() or last
        if blocks:
            turns.add(str(obj["message"].get("id") or f"#{len(turns)}"))
    usage = res.get("usage") if isinstance(res.get("usage"), dict) else {}
    digest = {"lines": len(lines), "turns": len(turns), "tool_calls": sum(tools.values()),
              "tools": dict(tools.most_common()), "thoughts": kinds["thinking"],
              "messages": kinds["text"], **{k: usage.get(u) for k, u in _USAGE},
              "cost_usd": res.get("total_cost_usd"), "duration_ms": res.get("duration_ms"),
              "stop": res.get("subtype"), "stop_reason": res.get("stop_reason"),
              "last": (last or str(res.get("result") or "") or plain)[:240]}
    return {k: v for k, v in digest.items() if v not in (None, {}, "")}


def _usage_bits(d: dict[str, Any]) -> list[str]:
    def k(n: Any) -> str:
        return f"{n / 1000:.1f}k" if isinstance(n, int | float) and n >= 1000 else clean(n)
    bits = [f"{k(d[key])} {key[:-7].replace('_', '-')}" for key, _ in _USAGE if key in d]
    if isinstance(cost := d.get("cost_usd"), int | float):
        bits.append(f"${cost:.4f}")
    if isinstance(ms := d.get("duration_ms"), int | float):
        bits.append(f"{ms / 1000:.1f}s")
    stops = " / ".join(clean(d[k]) for k in ("stop", "stop_reason") if k in d)
    return bits + [f"stop: {stops}"] if stops else bits


def format_agent_lines(stdout: dict[str, list[str]], *, color: bool = False) -> list[str]:
    """Each seat's `stdout.log` digest (claude-code / exec seats): turns, tools, tokens, cost."""
    rows: list[Text] = []
    for seat_id, lines in sorted(stdout.items()):
        d = stream_digest(lines)
        tools = ", ".join(f"{clean(k)}×{n}" for k, n in d.get("tools", {}).items())
        rows.append(Text(f"  {clean(seat_id)} agent: " + (
            f"{d['turns']} turns · {d.get('tool_calls', 0)} tool calls"
            + (f" ({tools})" if tools else "") + f" · {d.get('thoughts', 0)} thoughts"
            if d.get("turns") else f"{d['lines']} log lines"), style="bold"))
        if bits := _usage_bits(d):
            rows.append(Text("    " + " · ".join(bits), style="dim"))
        if d.get("last"):
            rows.append(Text(f"    last: {_short(d['last'], 110)}", style="dim"))
    return _render(rows, color)


def action_tally(events: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per seat: `action` counts by name and `name:variant` (the payload's first string)."""
    out: dict[str, Counter[str]] = {}
    for e in events:
        if e["kind"] != "action" or not e.get("seat"):
            continue
        name, payload = str(e["data"].get("name", "?")), e["data"].get("payload")
        variant = next((v for k, v in payload.items() if isinstance(v, str)
                        and not k.endswith("id")), "") if isinstance(payload, dict) else ""
        out.setdefault(e["seat"], Counter()).update([name] + [f"{name}:{variant}"] * bool(variant))
    return {seat: dict(c) for seat, c in out.items()}


def summarize_trial(view: dict[str, Any]) -> dict[str, Any]:
    """Compact machine-readable trial digest for AI agents (`loop inspect --summary --json`)."""
    r = view["result"] or {"status": "unsealed", "fault": None, "reason": "", "metrics": {}}
    counts = Counter(e["kind"] for e in view["events"])
    calls_summary = {seat: {"calls": len(rows), **_token_totals(rows)}
                     for seat, rows in view["calls"].items()}
    return {"trial_id": view["trial_id"], "status": r.get("status"), "fault": r.get("fault"),
            "reason": r.get("reason") or "", "metrics": r.get("metrics") or {},
            "total_events": len(view["events"]), "ticks": counts.get("tick", 0),
            "event_counts": dict(counts), "calls": calls_summary,
            "actions": action_tally(view["events"]),
            "agent": {s: stream_digest(lines) for s, lines in view.get("stdout", {}).items()}}


def aggregate_metrics(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-numeric-metric mean, sample std, min, max and n over the completed trials (of
    `summarize_trial` digests or `trial_view` dicts)."""
    def metrics_of(t: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        r = t["result"] if "result" in t else t
        return (r or {}).get("status"), (r or {}).get("metrics") or {}
    cols: dict[str, list[float]] = {}
    for status, metrics in map(metrics_of, trials):
        for k, v in (metrics.items() if status == "completed" else ()):
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
                cols.setdefault(k, []).append(float(v))
    stats = {k: {"mean": statistics.fmean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
                 "min": min(xs), "max": max(xs), "n": len(xs)} for k, xs in cols.items()}
    done = sum(metrics_of(t)[0] == "completed" for t in trials)
    return {"trials": len(trials), "completed": done, "metrics": stats}


def format_aggregate_lines(agg: dict[str, Any]) -> list[str]:
    """The `aggregate (N trials):` block of `loop inspect --summary`."""
    return [f"aggregate ({agg['trials']} trials, {agg['completed']} completed):", *(
        f"  {clean(k)}: mean={_short(m['mean'])} std={_short(m['std'])} min={_short(m['min'])} "
        f"max={_short(m['max'])} n={m['n']}" for k, m in agg["metrics"].items())]


def _trial_block(t: dict[str, Any], lens: str, summary: bool, raw: bool, c: bool) -> list[str]:
    r, start = t["result"] or {"status": "unsealed"}, next((e["data"] for e in t["events"] if e[
        "kind"] == "trial.start"), {})  # the trial's own seat ids, longest first: `bob_2`, `bob`
    seats = tuple(sorted(map(str, start.get("seats") or ()), key=len, reverse=True))
    lines = [clean(f"{t['trial_id']}: {r['status']} ({lens} lens) {r.get('reason') or ''}"
                   ).rstrip(), *format_metrics_lines(r.get("metrics") or {}, color=c, seats=seats,
                                                     collapse=summary)]
    if summary:
        lines[1:1] = _render(_outcome(r, t["events"], seats), c)  # line 0 stays the status line
        counts = Counter(e["kind"] for e in t["events"])  # first-appearance (game) order
        lines += _render(_wrap(Text("  events: "), [Text(f"{clean(k)}={v}")
                                                    for k, v in counts.items()], _width()), c)
        lines += ["  actions:", *(f"    {clean(seat)}: " + " ".join(  # `seat_0: order×6 (pass×6)`
            f"({clean(k.partition(':')[2])}×{n})" if ":" in k else f"{clean(k)}×{n}" for k, n in
            counts.items()) for seat, counts in tally.items())] if (
                tally := action_tally(t["events"])) else []
    elif raw:
        lines.extend(f"  {e['seq']:>4} {clean(e['kind'])} "
                     f"{json.dumps(e['data'], sort_keys=True)}" for e in t["events"])
    else:
        lines += format_events(t["events"], color=c)
    return (lines + format_calls_lines(t["calls"], color=c)
            + format_agent_lines(t.get("stdout") or {}, color=c))


def render_inspect_text(trials: list[dict[str, Any]], lens: str, *, summary: bool = False,
                        raw: bool = False, color: bool | None = None) -> list[str]:
    """Render `loop inspect` human-readable output (preserving exact line-0 status contract)."""
    c = use_color() if color is None else color
    lines = [line for t in trials for line in _trial_block(t, lens, summary, raw, c)]
    if summary and len(trials) > 1:
        lines.extend(format_aggregate_lines(aggregate_metrics(trials)))
    return lines


def write_out(text: str, output: Path | None, *sealed: Path) -> None:
    """Print an export, or write it to `output`: never inside any `sealed` run directory."""
    if output is None:
        return print(text)
    here, real = Path(os.path.abspath(output)), output.resolve()
    if any(real.is_relative_to(s.resolve()) or any(  # samefile: case-insensitive disks, links
            p.exists() and s.exists() and os.path.samefile(p, s)
            for p in (here, *here.parents, *real.parents)) for s in sealed):
        raise ValueError(f"refusing to write {output} inside sealed runs directory")
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(text + "\n")
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def open_html_view(run: Path, lens: str, output: Path | None, *sealed: Path) -> Path:
    """Write a trial/job HTML replay outside sealed `runs/` and open it in the default browser."""
    dest = output or Path(tempfile.gettempdir()) / f"loop-view-{run.name}.html"
    write_out(render_html(run, lens), dest, *sealed)
    webbrowser.open(dest.resolve().as_uri())
    return dest
