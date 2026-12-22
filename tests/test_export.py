"""S6b tests for `loop.export` — ATIF-v1.8 export and the zero-dep HTML replay (`loop view`).

API: `export_atif(target, lens="public") -> {"schema_version", "job_id", "lens", "trajectories"}`
for a job dir or a single trial dir; `export_trial_atif(trial_dir, lens) -> dict` (one ATIF-v1.8
trajectory); `ATIF_SCHEMA` (vendored, `additionalProperties: false`) + `validate_atif(traj)`
(raises `jsonschema.ValidationError`); `render_html(target, lens="public") -> str`.
Everything is read strictly through `core.redact()`: `lens="kernel"` is a `ValueError`, steps
carry the redacted `seq` (0..N-1) in `step["extra"]["seq"]`, and `seats/<id>/` sidecars are
embedded only under the matching `seat:<id>` lens.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loop.core import ActionAck, ActionSpec, EnvContext, Event, Outcome, SeatSpec, Trial

SEED = 987654321
CANARY = {"seat_0": "CANARY-SEAT0-7f3a1c", "seat_1": "CANARY-SEAT1-9b2c4d"}
SIDECAR = {"seat_0": "SIDECAR-SEAT0-e1", "seat_1": "SIDECAR-SEAT1-e2"}
XSS = "</script><img src=x onerror=alert(1)>"
CAP_URL = "http://127.0.0.1:9999/mcp/" + "A" * 40


class HiddenBid:
    """Two seats each get a private canary; one public free-text message carries an XSS probe."""

    def __init__(self) -> None:
        self.bids: dict[str, int] = {}
        self.done = asyncio.Event()

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return (SeatSpec("seat_0", "buyer"), SeatSpec("seat_1", "seller"))

    async def start(self, ctx: EnvContext) -> None:
        ctx.emit("chat", {"text": XSS}, seat="seat_0")
        for seat_id, canary in CANARY.items():
            ctx.emit("secret", {"value": canary}, vis=(seat_id,))

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        schema = {"type": "object", "properties": {"amount": {"type": "integer", "minimum": 1,
                  "maximum": 9}}, "required": ["amount"], "additionalProperties": False}
        return (ActionSpec("bid", "Place a bid.", schema),)

    def awaiting(self, seat_id: str) -> bool:
        return seat_id not in self.bids

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck:
        self.bids[seat_id] = payload["amount"]
        if len(self.bids) == 2:
            self.done.set()
        return ActionAck("accepted")

    async def wait(self, ctx: EnvContext) -> Outcome:
        await self.done.wait()
        ctx.emit("reveal", {"winner": max(self.bids, key=self.bids.__getitem__)})
        return Outcome("completed", metrics={"bids": len(self.bids)})

    async def close(self, ctx: EnvContext) -> None:
        return None


def _run_trial(trial_dir: Path) -> None:
    from loop.core import random_seat, run_trial
    from loop.store import EventWriter, write_result

    trial_dir.mkdir(parents=True)
    trial = Trial(trial_dir.name, "hidden_bid", {}, SEED, "main",
                  (("seat_0", "policy:random"), ("seat_1", "policy:random")))
    with EventWriter(trial_dir / "events.jsonl") as writer:
        outcome = asyncio.run(run_trial(HiddenBid(), trial, {s: random_seat for s in CANARY},
                                        writer.append, trial_timeout_sec=5.0))
    assert outcome.status == "completed", outcome
    for seat_id in CANARY:
        seat_dir = trial_dir / "seats" / seat_id
        seat_dir.mkdir(parents=True)
        mark = SIDECAR[seat_id]
        (seat_dir / "calls.jsonl").write_text(json.dumps(
            {"call": f"{mark}-call", "mcp": CAP_URL, "secret": CANARY[seat_id]}) + "\n")
        (seat_dir / "turns.jsonl").write_text(json.dumps({"turn": f"{mark}-turn"}) + "\n")
        (seat_dir / "trajectory.json").write_text(json.dumps(
            {"schema_version": "ATIF-v1.6", "notes": f"{mark}-traj"}))
    write_result(trial_dir, outcome, {"seed": SEED})


@pytest.fixture(scope="module")
def job(tmp_path_factory: pytest.TempPathFactory) -> Path:
    job_dir = tmp_path_factory.mktemp("runs") / "20261214-000000-000000-hidden_bid"
    job_dir.mkdir()
    (job_dir / "config.json").write_text(json.dumps({"job_id": job_dir.name, "seed": SEED}))
    _run_trial(job_dir / "t0000")
    _run_trial(job_dir / "t0001")
    return job_dir


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _dump(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False)


# ------------------------------------------------------------------ ATIF export


def test_public_export_is_valid_atif_with_redacted_contiguous_seq(job: Path) -> None:
    from loop.export import export_atif, validate_atif

    out = export_atif(job, "public")
    assert out["schema_version"] == "ATIF-v1.8"
    assert out["job_id"] == job.name and out["lens"] == "public"
    assert len(out["trajectories"]) == 2
    for traj in out["trajectories"]:
        validate_atif(traj)
        assert traj["schema_version"] == "ATIF-v1.8"
        steps = traj["steps"]
        assert [s["step_id"] for s in steps] == list(range(1, len(steps) + 1))
        assert [s["extra"]["seq"] for s in steps] == list(range(len(steps)))
        kinds = [s["extra"]["kind"] for s in steps]
        assert kinds[0] == "trial.start" and kinds[-1] == "trial.end"
        assert "trial.meta" not in kinds and "secret" not in kinds and "action" not in kinds


def test_public_export_leaks_no_canary_seed_meta_or_sidecar(job: Path) -> None:
    from loop.export import export_atif

    text = _dump(export_atif(job, "public"))
    for seat_id in CANARY:
        assert CANARY[seat_id] not in text
        assert SIDECAR[seat_id] not in text
    assert str(SEED) not in text and "trial.meta" not in text
    assert "/mcp/AAAA" not in text


def test_seat_export_embeds_only_own_sidecars_and_canary(job: Path) -> None:
    from loop.export import export_atif, validate_atif

    out = export_atif(job, "seat:seat_0")
    assert out["lens"] == "seat:seat_0"
    for traj in out["trajectories"]:
        validate_atif(traj)
        seqs = [s["extra"]["seq"] for s in traj["steps"]]
        assert seqs == list(range(len(seqs)))
    text = _dump(out)
    assert CANARY["seat_0"] in text
    for part in ("call", "turn", "traj"):
        assert f"{SIDECAR['seat_0']}-{part}" in text
    assert CANARY["seat_1"] not in text and SIDECAR["seat_1"] not in text
    assert "/mcp/AAAA" not in text, "capability URLs must be scrubbed from embedded sidecars"
    assert str(SEED) not in text


def test_seat_lens_sees_own_action_as_tool_call(job: Path) -> None:
    from loop.export import export_atif

    traj = export_atif(job, "seat:seat_1")["trajectories"][0]
    acting = [s for s in traj["steps"] if s.get("tool_calls")]
    assert len(acting) == 1
    step = acting[0]
    assert step["source"] == "agent"
    (call,) = step["tool_calls"]
    assert call["function_name"] == "bid" and 1 <= call["arguments"]["amount"] <= 9


def test_trial_dir_target_and_export_trial_atif(job: Path) -> None:
    from loop.export import export_atif, export_trial_atif, validate_atif

    trial_dir = job / "t0001"
    out = export_atif(trial_dir, "public")
    assert [t["session_id"] for t in out["trajectories"]] == ["t0001"]
    traj = export_trial_atif(trial_dir, "public")
    validate_atif(traj)
    assert traj == out["trajectories"][0]
    outcome = traj["final_metrics"]["extra"]["outcome"]
    assert outcome["status"] == "completed" and outcome["metrics"] == {"bids": 2}
    assert traj["final_metrics"]["total_steps"] == len(traj["steps"])


@pytest.mark.parametrize("lens", ["kernel", "seat:../seat_1", "seat:", "everyone"])
def test_bad_lens_is_refused_by_every_entry_point(job: Path, tmp_path: Path, lens: str) -> None:
    from loop.export import export_atif, export_trial_atif, render_html

    for target in (job, job / "t0000", tmp_path):  # even an empty dir never bypasses the gate
        with pytest.raises(ValueError):
            export_atif(target, lens)
        with pytest.raises(ValueError):
            render_html(target, lens)
    with pytest.raises(ValueError):
        export_trial_atif(job / "t0000", lens)


def test_export_never_writes_into_runs(job: Path) -> None:
    from loop.export import export_atif, render_html

    before = _snapshot(job)
    for lens in ("public", "seat:seat_0", "seat:seat_1"):
        export_atif(job, lens)
        render_html(job, lens)
    assert _snapshot(job) == before


# ------------------------------------------------------------------ vendored schema


def _harbor_shaped() -> dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.8", "session_id": "s1",
        "agent": {"name": "terminus", "version": "1.0", "model_name": "m", "extra": {"k": 1}},
        "steps": [
            {"step_id": 1, "source": "user", "message": "hi",
             "timestamp": "2026-12-14T00:00:00Z"},
            {"step_id": 2, "source": "agent", "message": "ok", "reasoning_content": "think",
             "tool_calls": [{"tool_call_id": "c1", "function_name": "ls", "arguments": {}}],
             "observation": {"results": [{"source_call_id": "c1", "content": "a b"}]},
             "metrics": {"prompt_tokens": 3, "completion_tokens": 4, "cost_usd": 0.1}},
        ],
        "final_metrics": {"total_prompt_tokens": 3, "total_steps": 2},
        "notes": "n", "extra": {"x": 1},
    }


def test_schema_accepts_harbor_shaped_trajectory() -> None:
    from loop.export import validate_atif

    validate_atif(_harbor_shaped())


@pytest.mark.parametrize("mutate", [
    lambda t: t.update(unknown=1),
    lambda t: t["agent"].update(unknown=1),
    lambda t: t["steps"][0].update(unknown=1),
    lambda t: t["steps"][1]["tool_calls"][0].update(unknown=1),
    lambda t: t["steps"][1]["observation"].update(unknown=1),
    lambda t: t["steps"][1]["metrics"].update(unknown=1),
    lambda t: t["final_metrics"].update(unknown=1),
    lambda t: t.update(schema_version="ATIF-v9.9"),
    lambda t: t["steps"][0].update(source="robot"),
    lambda t: t["steps"][0].update(step_id=0),
    lambda t: t["steps"][0].update(tool_calls=[]),  # agent-only field on a user step
    lambda t: t.pop("agent"),
    lambda t: t["agent"].pop("version"),
    lambda t: t["steps"][1].pop("message"),
])
def test_schema_forbids_unknown_or_malformed_fields(mutate: Any) -> None:
    from loop.export import ATIF_SCHEMA, validate_atif

    traj = _harbor_shaped()
    mutate(traj)
    with pytest.raises(jsonschema.ValidationError):
        validate_atif(traj)
    assert ATIF_SCHEMA["additionalProperties"] is False


# ------------------------------------------------------------------ HTML replay


def _data(html: str) -> dict[str, Any]:
    m = re.search(r'<script type="application/json" id="loop-data">(.*?)</script>', html, re.S)
    assert m, "the replay embeds its data as one inert JSON script block"
    return json.loads(m.group(1))


def test_html_is_self_contained_and_xss_safe(job: Path) -> None:
    from loop.export import render_html

    html = render_html(job, "public")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html
    assert "<link" not in html.lower() and "src=" not in html.replace("src=x", "")
    assert XSS not in html and "<img" not in html
    assert html.lower().count("</script") == html.lower().count("<script")
    data = _data(html)
    texts = [e["data"].get("text") for t in data["trials"] for e in t["events"]]
    assert XSS in texts, "the payload is shown as inert text, not dropped"


def test_html_public_hides_canaries_seed_and_meta(job: Path) -> None:
    from loop.export import render_html

    html = render_html(job, "public")
    for seat_id in CANARY:
        assert CANARY[seat_id] not in html and SIDECAR[seat_id] not in html
    assert str(SEED) not in html and "trial.meta" not in html
    data = _data(html)
    assert data["job_id"] == job.name and data["lens"] == "public"
    assert [t["trial_id"] for t in data["trials"]] == ["t0000", "t0001"]
    for trial in data["trials"]:
        assert [e["seq"] for e in trial["events"]] == list(range(len(trial["events"])))
        assert trial["outcome"]["status"] == "completed"


def test_html_seat_lens_shows_only_own_canary(job: Path) -> None:
    from loop.export import render_html

    html = render_html(job, "seat:seat_0")
    assert CANARY["seat_0"] in html and CANARY["seat_1"] not in html
    assert SIDECAR["seat_1"] not in html and str(SEED) not in html
    for trial in _data(html)["trials"]:
        assert [e["seq"] for e in trial["events"]] == list(range(len(trial["events"])))


def test_html_hides_raw_error_reason(tmp_path: Path) -> None:
    from loop.export import render_html
    from loop.store import EventWriter, write_result

    trial_dir = tmp_path / "job" / "t0000"
    trial_dir.mkdir(parents=True)
    with EventWriter(trial_dir / "events.jsonl") as w:
        w.append(Event(0, "trial.start", {"seats": ["seat_0"]}))
    write_result(trial_dir, Outcome("error", "env", reason="contract: KeyError: SECRET-TRACE"))
    html = render_html(tmp_path / "job")
    assert "SECRET-TRACE" not in html and "env error" in html


@settings(max_examples=60, deadline=None)
@given(text=st.text(max_size=40))
def test_html_never_breaks_out_of_its_script_block(tmp_path_factory: Any, text: str) -> None:
    from loop.export import render_html
    from loop.store import EventWriter

    trial_dir = tmp_path_factory.mktemp("prop") / "t0000"
    trial_dir.mkdir()
    payload = f"</ScRiPt>{text}<!--{text}</script"
    with EventWriter(trial_dir / "events.jsonl") as w:
        w.append(Event(0, "chat", {"text": payload}, seat="seat_0"))
        w.append(Event(1, "secret", {"text": text + "x"}, vis=("seat_1",)))
    html = render_html(trial_dir)
    assert html.lower().count("</script") == html.lower().count("<script")
    (trial,) = _data(html)["trials"]
    assert [e["data"]["text"] for e in trial["events"]] == [payload]
    assert trial["outcome"] is None


def test_events_and_outcomes_scrub_mcp_tokens_and_atif_accepts_null_agent_fields(
    tmp_path: Path,
) -> None:
    from loop.export import export_atif, render_html, validate_atif
    from loop.store import EventWriter, write_result

    tok = "Z" * 44
    url = f"http://host.docker.internal:9999/mcp/{tok}"
    trial_dir = tmp_path / "job" / "t0000"
    trial_dir.mkdir(parents=True)
    with EventWriter(trial_dir / "events.jsonl") as w:
        w.append(Event(0, "chat", {"msg": f"connect {url}"}, seat="seat_0"))
    write_result(trial_dir, Outcome("completed", metrics={"url": url}, reason=f"done {url}"))
    atif = export_atif(tmp_path / "job", lens="public")
    html = render_html(tmp_path / "job", lens="public")
    assert tok not in json.dumps(atif) and tok not in html
    assert "/mcp/<REDACTED>" in json.dumps(atif)
    assert "/mcp/<REDACTED>" in json.dumps(_data(html))
    traj = atif["trajectories"][0]
    traj["steps"].append({
        "step_id": len(traj["steps"]) + 1, "source": "system", "message": "ok",
        "model_name": None, "reasoning_effort": None, "reasoning_content": None,
        "tool_calls": None, "metrics": None,
    })
    validate_atif(traj)


# ------------------------------------------------------------------ v0.2.5 hardening


def _one_trial(tmp_path: Path, events: list[Event]) -> Path:
    from loop.store import EventWriter, write_result

    trial_dir = tmp_path / "job" / "t0000"
    trial_dir.mkdir(parents=True)
    with EventWriter(trial_dir / "events.jsonl") as w:
        for event in events:
            w.append(event)
    write_result(trial_dir, Outcome("completed"))
    return trial_dir


def test_capability_urls_are_scrubbed_from_event_kind_too(tmp_path: Path) -> None:
    from loop.export import export_atif, render_html

    tok = "Q" * 40
    trial_dir = _one_trial(tmp_path, [Event(0, f"dial /mcp/{tok}", {"ok": 1}, seat="seat_0")])
    assert tok not in json.dumps(export_atif(trial_dir)) and tok not in render_html(trial_dir)
    assert "/mcp/<REDACTED>" in json.dumps(export_atif(trial_dir))


def test_retried_action_ids_become_unique_tool_call_ids(tmp_path: Path) -> None:
    from loop.export import export_trial_atif, validate_atif

    act = {"action_id": "a1", "name": "bid", "payload": {"amount": 1}}
    retried = [act, act, {**act, "action_id": "a2"}]
    trial_dir = _one_trial(tmp_path, [Event(i, "action", d, seat="seat_0")
                                      for i, d in enumerate(retried)])
    traj = export_trial_atif(trial_dir)
    ids = [c["tool_call_id"] for s in traj["steps"] for c in s.get("tool_calls", [])]
    assert ids == ["a1", "a1:1", "a2"] and len(set(ids)) == len(ids)
    validate_atif(traj)


def test_seat_export_refuses_symlinked_seat_dirs_and_sidecars(job: Path, tmp_path: Path) -> None:
    import shutil

    from loop.export import export_trial_atif

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "calls.jsonl").write_text('{"stolen": "OUTSIDE-SECRET"}\n')
    trial = tmp_path / "t0000"
    shutil.copytree(job / "t0000", trial)
    shutil.rmtree(trial / "seats" / "seat_0")
    (trial / "seats" / "seat_0").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        export_trial_atif(trial, "seat:seat_0")
    assert "OUTSIDE-SECRET" not in json.dumps(export_trial_atif(trial, "seat:seat_1"))

    (trial / "seats" / "seat_0").unlink()
    (trial / "seats" / "seat_0").mkdir()
    (trial / "seats" / "seat_0" / "calls.jsonl").symlink_to(outside / "calls.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        export_trial_atif(trial, "seat:seat_0")


def test_write_out_replaces_atomically_and_never_truncates_a_hardlinked_inode(
        tmp_path: Path) -> None:
    import os

    from loop.export import write_out

    (tmp_path / "runs").mkdir()
    original = tmp_path / "keep.txt"
    original.write_text("sealed bytes")
    target = tmp_path / "out.html"
    os.link(original, target)
    write_out("new", target, tmp_path / "runs")
    assert target.read_text() == "new\n" and original.read_text() == "sealed bytes"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_write_out_refuses_sealed_dirs_by_identity_not_spelling(tmp_path: Path) -> None:
    from loop.export import write_out

    runs = tmp_path / "runs"
    (runs / "job").mkdir(parents=True)
    link = tmp_path / "alias"
    link.symlink_to(runs, target_is_directory=True)
    for bad in (runs / "job" / "x.html", link / "job" / "x.html", link / "new" / "x.html"):
        with pytest.raises(ValueError, match="sealed"):
            write_out("x", bad, runs, runs / "job")
    upper = tmp_path / "RUNS"
    if upper.exists():  # a case-insensitive disk (macOS default): same directory, other spelling
        with pytest.raises(ValueError, match="sealed"):
            write_out("x", upper / "job" / "x.html", runs, runs / "job")
    assert not (runs / "job" / "x.html").exists()
    write_out("fine", tmp_path / "ok.html", runs, runs / "job")
    assert (tmp_path / "ok.html").read_text() == "fine\n"


def test_retry_ids_respect_visible_action_ids(tmp_path: Path) -> None:
    from loop.export import export_trial_atif

    # Both a preceding and a later action claim potential retry IDs.
    actions = ["a:2", "a", "a", "a:2:2", "a:2:2:2"]
    events = [Event(i, "action", {"action_id": aid, "name": "bid", "payload": {}},
                    vis=("seat_1",) if i == 4 else "public", seat="seat_0")
              for i, aid in enumerate(actions)]
    trial = _one_trial(tmp_path, events)
    for lens, original in (("public", actions[:4]), ("seat:seat_1", actions)):
        steps = export_trial_atif(trial, lens)["steps"]
        ids = [s["tool_calls"][0]["tool_call_id"] for s in steps]
        assert len(set(ids)) == len(original)
        assert ids[:2] + ids[3:] == original[:2] + original[3:]
        assert [s["extra"]["data"]["action_id"] for s in steps] == original
        if lens == "public":
            assert ids[2] == "a:2:2:2"  # hidden actions cannot affect public allocation


@settings(max_examples=40, deadline=None)
@given(actions=st.lists(st.sampled_from(["a", "a:1", "a:2", "a:2:2", "b", "b:3"]),
                        min_size=1, max_size=16))
def test_atif_ids_keep_first_occurrences(tmp_path_factory: Any, actions: list[str]) -> None:
    from loop.export import export_trial_atif

    trial = _one_trial(tmp_path_factory.mktemp("retry"), [
        Event(i, "action", {"action_id": aid, "name": "bid", "payload": {}}, seat="seat_0")
        for i, aid in enumerate(actions)
    ])
    ids = [s["tool_calls"][0]["tool_call_id"] for s in export_trial_atif(trial)["steps"]]
    assert len(ids) == len(set(ids)) == len(actions)
    assert all(ids[actions.index(aid)] == aid for aid in set(actions))
