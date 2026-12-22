"""S6c + S7 end-to-end tests: the integrated `loop` CLI, driven as a real subprocess.

- Exactly 7 commands; `loop run` shows exactly 12 options (the cloud-worker flags are hidden);
  importing `loop.cli` pulls in none of kit / export / cloud / harbor / mcp / llm.
- S6 exit gate: `loop init` -> `loop run` -> `loop inspect latest --json` -> `loop view latest`
  -> `loop export atif latest`, with `view` / `export` never adding a file under `runs/`.
- `examples/bazaar.py` conserves its ledger, straight through and across `--stop-at` -> `--from`.
- A `human` seat is played over piped stdin and sees only its own seat's view.
- `--swap a,b` pairs every trial with a twin sharing `(seed, branch)` and swapped agents.
- `--single-trial <spec> --out <dir>` is exactly `cloud.worker_command`, so `--cloud` dispatch
  and the worker connect end to end (file and multi-file directory contracts).
- A local `suite.toml` runs its contracts in sequence.
- `--lens kernel` is refused by `view` and `export`.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SEALED_BID = ROOT / "examples" / "sealed_bid.py"
BAZAAR = ROOT / "examples" / "bazaar.py"
LOOP = Path(sys.executable).parent / "loop"
RANDOM = ("-s", "2@policy:random")
VISIBLE_RUN_OPTIONS = ["seat", "n", "n_concurrent", "cloud", "seed", "swap", "stop_at",
                       "from_state", "set_", "unsafe_host_seats", "quiet", "plan_only"]

# A directory contract whose `contract.py` needs a sibling module (as cloud bundles ship it).
RULES_PY = "ROUNDS = 2\nSEATS = ('north', 'south')\n"
CONTRACT_PY = '''
from rules import ROUNDS, SEATS

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit


class Pick(Action):
    """Pick a number from 0 to 9."""
    number: int


class Picks(TickKit):
    name, actions = "picks", (Pick,)

    def seats(self, params):
        return tuple(SeatSpec(seat, "player") for seat in SEATS)

    def step(self, state, actions, rng, emit):
        emit("picked", {"tick": state.tick, "sum": sum(a.number for a in actions.values())})
        return Outcome("completed", None, {"ticks": ROUNDS}) if state.tick == ROUNDS - 1 else None
'''
# A `py=` seat that always bids the maximum: easy to tell apart from `policy:random`.
MAX_BOT_PY = '''
async def always_max(seat_id, port, rng):
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            await port.act(seat_id, obs.action_token, "bid", {"amount": 100})
'''
# Stands in for the Daytona SDK: each "sandbox" is a local directory, and the worker script
# runs unchanged except that its fixed `/tmp/loop*` paths are moved under that directory.
FAKE_DAYTONA_PY = '''
import os, subprocess, tempfile
from pathlib import Path


class _Sandbox:
    def __init__(self):
        self.root = tempfile.mkdtemp(dir=os.environ["FAKE_DAYTONA_ROOT"])
        self.fs, self.process = self, self

    def _local(self, text):
        return text.replace("/tmp/loop", self.root + "/loop")

    def upload_file(self, data, path):
        Path(self._local(path)).write_bytes(data)

    def download_file(self, path):
        return Path(self._local(path)).read_bytes()

    def exec(self, command, env=None, timeout=None):
        subprocess.run(self._local(command), shell=True, check=False, timeout=timeout,
                       env={**os.environ, **(env or {})}, capture_output=True)


class Daytona:
    def create(self):
        return _Sandbox()

    def delete(self, sandbox):
        Path(sandbox.root, "deleted").touch()
'''


def _loop(cwd: Path, *args: str, stdin: str | None = None,
          env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True, timeout=180,
                          input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                          env={**os.environ, **(env or {})})


def _ok(cwd: Path, *args: str, **kwargs: Any) -> subprocess.CompletedProcess:
    proc = _loop(cwd, *args, **kwargs)
    assert proc.returncode == 0, f"loop {' '.join(args)}\n{proc.stdout}\n{proc.stderr}"
    return proc


def _clean_failure(proc: subprocess.CompletedProcess, *needles: str) -> None:
    assert proc.returncode != 0, proc.stdout
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.stderr.startswith("error: "), proc.stderr
    for needle in needles:
        assert needle in proc.stderr, proc.stderr


def _jobs(cwd: Path) -> list[Path]:
    runs = cwd / "runs"
    return sorted(p for p in runs.iterdir() if p.is_dir()) if runs.exists() else []


def _tree(cwd: Path) -> dict[str, bytes]:
    return {str(p.relative_to(cwd)): p.read_bytes() for p in (cwd / "runs").rglob("*")
            if p.is_file()}


def _events(trial_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (trial_dir / "events.jsonl").read_text().splitlines()]


def _story(trial_dir: Path) -> list[tuple[str, Any, Any]]:
    """What happened, minus wall-clock time and where the trial was resumed from."""
    return [(e["kind"], e["seat"], e["data"]) for e in _events(trial_dir)]


def _result(trial_dir: Path) -> dict[str, Any]:
    return json.loads((trial_dir / "result.json").read_text())


def _picks_dir(parent: Path) -> Path:
    contract = parent / "picks"
    contract.mkdir()
    (contract / "contract.py").write_text(CONTRACT_PY)
    (contract / "rules.py").write_text(RULES_PY)
    return contract


# ------------------------------------------------------------------ command surface


def test_exactly_seven_commands_and_twelve_visible_run_options() -> None:
    import typer

    from loop.cli import app

    commands = typer.main.get_command(app).commands
    assert sorted(commands) == ["doctor", "export", "init", "inspect", "kit", "run", "view"]
    options = [p for p in commands["run"].params
               if p.param_type_name == "option" and p.name != "help"]
    assert [p.name for p in options if not p.hidden] == VISIBLE_RUN_OPTIONS
    assert sorted(p.name for p in options if p.hidden) == ["limit", "out", "single_trial"]


def test_run_help_hides_the_worker_flags(tmp_path: Path) -> None:
    raw = _ok(tmp_path, "run", "--help", env={"COLUMNS": "200", "NO_COLOR": "1"}).stdout
    text = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    for flag in ("--cloud", "--swap", "--stop-at", "--from", "--plan-only"):
        assert flag in text
    assert "--single-trial" not in text and "--out" not in text


def test_importing_the_cli_loads_no_optional_module() -> None:
    code = ("import sys, loop.cli; print([m for m in ('loop.kit', 'loop.export', 'loop.cloud', "
            "'loop.harbor', 'loop.mcp', 'loop.llm', 'pydantic', 'jsonschema', 'aiohttp', 'httpx', "
            "'litellm') if m in sys.modules])")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and proc.stdout.strip() == "[]", proc.stdout + proc.stderr


# ------------------------------------------------------------------ loop kit


def test_kit_json_and_readable_catalog_cover_all_six_primitives(tmp_path: Path) -> None:
    from loop.kit import kit_catalog

    names = ["TurnContract", "LiveContract", "PublicBoard", "PrivateDMs", "AtomicLedger",
             "Marketplace"]
    catalog = json.loads(_ok(tmp_path, "kit", "--json").stdout)
    assert [entry["name"] for entry in catalog] == names
    assert catalog == kit_catalog()
    text = _ok(tmp_path, "kit").stdout
    for entry in catalog:
        assert f"{entry['name']}: {entry['summary']}" in text
        assert f"visibility: {entry['visibility']}" in text
        for label in ("option", "action"):
            for key, value in entry[f"{label}s"].items():
                assert f"  {label} {key}: {value}" in text
        for line in entry["snippet"].splitlines():  # copyable: indented, otherwise verbatim
            assert f"    {line}".rstrip() in text


# ------------------------------------------------------------------ S6 exit gate


def test_init_run_inspect_view_export_chain(tmp_path: Path) -> None:
    from loop.export import validate_atif

    init = _ok(tmp_path, "init", "tmp")
    assert "Next: loop run tmp -s 4@policy:random && loop inspect latest" in init.stdout
    scaffold = (tmp_path / "tmp" / "contract.py").read_text()
    assert sorted(p.name for p in (tmp_path / "tmp").iterdir()) == ["contract.py", "contract.toml"]
    assert "Figgie" in scaffold and 'name = "tmp"' in scaffold

    again = _loop(tmp_path, "init", "tmp")  # never overwrites an existing contract
    _clean_failure(again, "already exists")
    assert (tmp_path / "tmp" / "contract.py").read_text() == scaffold

    _ok(tmp_path, "run", "tmp", "-s", "4@policy:random", "--seed", "42")
    (job,) = _jobs(tmp_path)
    seen = json.loads(_ok(tmp_path, "inspect", "latest", "--json").stdout)
    assert seen["job"] == job.name and seen["lens"] == "public"
    (trial,) = seen["trials"]
    assert trial["result"]["status"] == "completed" and trial["result"]["fault"] is None
    assert trial["result"]["metrics"]["ledger_conserved"] == 1.0
    assert trial["result"]["metrics"]["total_cards"] == 40
    assert any(e["kind"] == "round.settled" for e in trial["events"])
    assert not any(e["kind"] == "private.hand" for e in trial["events"])

    sealed = _tree(tmp_path)
    html = _ok(tmp_path, "view", "latest").stdout
    assert html.startswith("<!doctype html>") and job.name in html
    assert "<script src" not in html and "<link" not in html and "http" not in html.lower()
    atif = json.loads(_ok(tmp_path, "export", "atif", "latest").stdout)
    assert atif["job_id"] == job.name and len(atif["trajectories"]) == 1
    for trajectory in atif["trajectories"]:
        validate_atif(trajectory)

    _ok(tmp_path, "view", job.name, "-o", "replay.html")
    _ok(tmp_path, "export", "atif", str(job / "trial-000"), "-o", "trial.json")
    assert (tmp_path / "replay.html").read_text().startswith("<!doctype html>")
    validate_atif(json.loads((tmp_path / "trial.json").read_text())["trajectories"][0])
    for args in (("view", "latest", "-o", f"runs/{job.name}/replay.html"),
                 ("export", "atif", "latest", "-o", "runs/atif.json")):
        _clean_failure(_loop(tmp_path, *args), "runs")
    assert _tree(tmp_path) == sealed  # view and export added nothing under runs/

    _clean_failure(_loop(tmp_path, "export", "csv", "latest"), "atif")
    _clean_failure(_loop(tmp_path, "view", "no-such-job"), "no such job")


def test_init_scaffold_default_dir_pauses_and_resumes_with_ledger(tmp_path: Path) -> None:
    _ok(tmp_path, "init")  # default directory is ./figgie
    assert (tmp_path / "figgie" / "contract.py").is_file()
    _ok(tmp_path, "run", "figgie", "-s", "4@policy:random", "--seed", "1",
        "--stop-at", "tick=2", "--quiet")
    (paused,) = _jobs(tmp_path)
    state = json.loads((paused / "trial-000" / "state.json").read_text())
    assert list(state["env_state"]["helpers"]) == ["ledger"]
    _ok(tmp_path, "run", "figgie", "-s", "4@policy:random",
        "--from", str(paused / "trial-000"), "--quiet")
    resumed = _jobs(tmp_path)[-1]
    assert _result(resumed / "trial-000")["metrics"]["ledger_conserved"] == 1.0
    assert _result(_jobs(tmp_path)[-1] / "trial-000")["status"] == "completed"


# ------------------------------------------------------------------ examples/bazaar.py


def _assert_bazaar_conserved(trial_dir: Path, earlier_trades: float = 0) -> dict[str, Any]:
    result = _result(trial_dir)
    assert result["status"] == "completed" and result["fault"] is None, result
    balances = result["metrics"]["balances"]
    assert sorted(balances) == ["buyer", "seller"] and sum(balances.values()) == 100
    traded = sum(e["data"]["total"] for e in _events(trial_dir) if e["kind"] == "trade")
    assert balances["seller"] == traded + earlier_trades  # each order settled exactly once
    return result


def test_bazaar_runs_and_conserves_the_ledger(tmp_path: Path) -> None:
    from loop.export import validate_atif

    assert "free_text" not in BAZAAR.read_text().split('"""', 2)[2]  # safe for exec: seats
    _ok(tmp_path, "run", str(BAZAAR), *RANDOM, "-n", "4", "--seed", "7", "--quiet")
    (job,) = _jobs(tmp_path)
    trades = 0
    for trial_dir in sorted(job.glob("trial-*")):
        result = _assert_bazaar_conserved(trial_dir)
        events = _events(trial_dir)
        posts = [e["data"]["content"]["template"] for e in events if e["kind"] == "board.post"]
        assert posts == ["ask", "bid"] * 3 and all(
            e["vis"] == "public" for e in events if e["kind"] in ("board.post", "trade"))
        assert result["metrics"]["trades"] == len([e for e in events if e["kind"] == "trade"])
        trades += result["metrics"]["trades"]
    assert trades > 0  # the seeds exercise real settlements, not just empty markets

    html = _ok(tmp_path, "view", "latest", "--lens", "seat:buyer").stdout
    assert html.startswith("<!doctype html>") and "board.post" in html
    atif = json.loads(_ok(tmp_path, "export", "atif", "latest", "--lens", "seat:seller").stdout)
    assert len(atif["trajectories"]) == 4 and atif["lens"] == "seat:seller"
    for trajectory in atif["trajectories"]:
        validate_atif(trajectory)


def test_bazaar_pauses_at_tick_one_and_resumes_conserving_the_ledger(tmp_path: Path) -> None:
    _ok(tmp_path, "run", str(BAZAAR), *RANDOM, "--seed", "7", "--stop-at", "tick=1")
    (paused_job,) = _jobs(tmp_path)
    paused = paused_job / "trial-000"
    assert _result(paused)["status"] == "paused"
    state = json.loads((paused / "state.json").read_text())
    assert state["boundary"] == {"label": "tick", "value": 1}
    assert state["env_state"]["state"]["tick"] == 1
    ledger = state["env_state"]["helpers"]["ledger"]
    assert sum(ledger["balances"].values()) == 100 and ledger["escrows"] == {}
    first_tick_trades = sum(e["data"]["total"] for e in _events(paused) if e["kind"] == "trade")
    assert ledger["balances"]["seller"] == first_tick_trades

    _ok(tmp_path, "run", str(BAZAAR), *RANDOM, "--from", str(paused))
    resumed = _jobs(tmp_path)[-1] / "trial-000"
    assert resumed.parent != paused_job
    ticks = [e["data"]["tick"] for e in _events(resumed) if e["kind"] == "tick"]
    assert ticks == [1, 2]  # tick 0 is not replayed
    _assert_bazaar_conserved(resumed, earlier_trades=first_tick_trades)
    assert _result(resumed)["provenance"]["trial"]["from_state"] == str(paused)
    assert "<!doctype html>" in _ok(tmp_path, "view", "latest").stdout
    assert json.loads(_ok(tmp_path, "export", "atif", "latest").stdout)["trajectories"]


# ------------------------------------------------------------------ human seat


def test_human_seat_plays_over_piped_stdin_and_sees_only_its_own_view(tmp_path: Path) -> None:
    proc = _ok(tmp_path, "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
               "--seed", "42", stdin='{"amount": 37}\n')
    (job,) = _jobs(tmp_path)
    events = _events(job / "trial-000")
    (bid,) = [e for e in events if e["kind"] == "action" and e["seat"] == "seat_0"]
    assert bid["data"]["payload"] == {"amount": 37}
    assert _result(job / "trial-000")["status"] == "completed"
    canary = {e["seat"]: e["data"]["canary"] for e in events if e["kind"] == "private.valuation"}
    assert canary["seat_0"] in proc.stdout and canary["seat_1"] not in proc.stdout
    assert "[seat_0] tool bid:" in proc.stdout and '"maximum": 100' in proc.stdout
    assert "[seat_0] auction.cleared" in proc.stdout
    assert "[trial-000]" not in proc.stdout  # the seat's view replaces the public stream


def test_human_seat_names_the_tool_and_is_reprompted_after_a_bad_line(tmp_path: Path) -> None:
    typed = "\n".join(["this is not a move",           # not JSON
                       'bid {"quantity": 1, "limit": 5}',  # the seller may only ask
                       'ask {"price": 4}', 'ask {"price": 5}', 'ask {"price": 6}']) + "\n"
    proc = _ok(tmp_path, "run", str(BAZAAR), "-s", "1@policy:random", "-s", "1@human",
               "--seed", "3", stdin=typed)
    (job,) = _jobs(tmp_path)
    asks = [e["data"]["content"]["fields"]["price"] for e in _events(job / "trial-000")
            if e["kind"] == "board.post" and e["seat"] == "seller"]
    assert asks == [4, 5, 6]
    assert "rejected: not JSON" in proc.stdout and "rejected: illegal_action" in proc.stdout
    assert "your move (ask | bid):" in proc.stdout
    _assert_bazaar_conserved(job / "trial-000")


def test_human_seat_leaving_at_eof_voids_the_trial(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
                 stdin="")
    assert proc.returncode == 0, proc.stderr  # a void trial is an agent fault, not an error
    result = _result(_jobs(tmp_path)[0] / "trial-000")
    assert (result["status"], result["fault"]) == ("void", "agent")


# ------------------------------------------------------------------ --swap


def test_swap_plans_paired_trials_sharing_seed_and_branch(tmp_path: Path) -> None:
    plan = json.loads(_ok(tmp_path, "run", str(SEALED_BID), "-s", "1@policy:random",
                          "-s", "1@anthropic/some-model", "-n", "3", "--seed", "10",
                          "--swap", "seat_0,seat_1", "--plan-only").stdout)
    trials = plan["trials"]
    assert len(trials) == 6 and len({t["trial_id"] for t in trials}) == 6
    assert not (tmp_path / "runs").exists()
    for i in range(3):
        orig, swapped = trials[2 * i], trials[2 * i + 1]
        assert (orig["seed"], orig["branch"]) == (swapped["seed"], swapped["branch"]) == (
            10 + i, "main")
        assert orig["seats"] == [["seat_0", "policy:random"], ["seat_1", "anthropic/some-model"]]
        assert swapped["seats"] == [["seat_0", "anthropic/some-model"],
                                    ["seat_1", "policy:random"]]
        assert orig["tags"] == {"swap": "seat_0,seat_1", "pair": str(i), "arm": "orig"}
        assert swapped["tags"] == {"swap": "seat_0,seat_1", "pair": str(i), "arm": "swapped"}


def test_swap_runs_both_arms_with_the_agents_trading_seats(tmp_path: Path) -> None:
    (tmp_path / "maxbot.py").write_text(MAX_BOT_PY)
    _ok(tmp_path, "run", str(SEALED_BID), "-s", "1@policy:random", "-s", "1@py=maxbot:always_max",
        "--seed", "5", "--swap", "seat_0,seat_1", "--quiet")
    (job,) = _jobs(tmp_path)
    arms = {}
    for trial_dir in sorted(p for p in job.iterdir() if p.is_dir()):
        result = _result(trial_dir)
        assert result["status"] == "completed"
        tags = result["provenance"]["trial"]["tags"]
        events = _events(trial_dir)
        (max_seat,) = {e["seat"] for e in events
                       if e["kind"] == "action" and dict(result["provenance"]["trial"]["seats"])[
                           e["seat"]] == "py:maxbot:always_max"}
        bids = {e["seat"]: e["data"]["payload"]["amount"] for e in events if e["kind"] == "action"}
        assert bids[max_seat] == 100
        deals = {e["seat"]: e["data"] for e in events if e["kind"] == "private.valuation"}
        arms[tags["arm"]] = (max_seat, tags["pair"], deals)
    assert arms["orig"][:2] == ("seat_1", "0") and arms["swapped"][:2] == ("seat_0", "0")
    assert arms["orig"][2] == arms["swapped"][2]  # same (seed, branch): the same deal
    assert json.loads((job / "result.json").read_text())["counts"] == {"completed": 2}


@pytest.mark.parametrize("swap", ["seat_0,seat_0", "seat_0,nobody", "seat_0", ","])
def test_swap_rejects_anything_but_two_distinct_seats(tmp_path: Path, swap: str) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), *RANDOM, "--swap", swap)
    _clean_failure(proc, "--swap", "seat_0")
    assert not (tmp_path / "runs").exists()


# ------------------------------------------------------------------ cloud worker round trip


def _unpack(archive: bytes, into: Path) -> Path:
    into.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(into, filter="data")
    return into


def _run_worker(bundle: dict[str, Any], sandbox: Path) -> Path:
    """What every provider's remote script does: unpack, then run `cloud.worker_command`."""
    from loop.cloud import SPEC_FILE, worker_command

    _unpack(bundle["archive"], sandbox)
    argv = worker_command(str(sandbox / SPEC_FILE), str(sandbox / "trial"))
    assert argv[:2] == ["loop", "run"]
    proc = subprocess.run([str(LOOP), *argv[1:]], cwd=sandbox, capture_output=True, text=True,
                          timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return sandbox / "trial"


def test_single_trial_worker_matches_a_local_run_of_a_file_contract(tmp_path: Path) -> None:
    from loop.cloud import package_bundle
    from loop.core import Trial

    seats = (("seat_0", "policy:random"), ("seat_1", "policy:random"))
    trial = Trial("trial-000", "sealed_bid", {}, 42, "main", seats, tags={"k": "v"})
    out = _run_worker(package_bundle(SEALED_BID, trial, {"trial_timeout_sec": 30.0}),
                      tmp_path / "sandbox")
    result = _result(out)
    assert result["status"] == "completed"
    assert result["artifacts"] == ["events.jsonl"]
    assert result["provenance"]["trial"]["tags"] == {"k": "v"}
    assert not (out / "state.json").exists()

    _ok(tmp_path, "run", str(SEALED_BID), *RANDOM, "--seed", "42", "--quiet")
    local = _jobs(tmp_path)[0] / "trial-000"
    assert _story(out) == _story(local)  # the worker is the same referee
    assert result["metrics"] == _result(local)["metrics"]


def test_single_trial_worker_runs_a_directory_contract_and_seals_a_pause(tmp_path: Path) -> None:
    from loop.cloud import package_bundle
    from loop.core import Trial

    contract = _picks_dir(tmp_path)
    seats = (("north", "policy:random"), ("south", "policy:random"))
    trial = Trial("t-7", "picks", {}, 9, "main", seats)
    bundle = package_bundle(contract, trial, {}, stop_at=("tick", 1))
    assert bundle["spec"]["contract_relpath"] == "contract.py"
    out = _run_worker(bundle, tmp_path / "sandbox")
    assert (tmp_path / "sandbox" / "rules.py").is_file()  # the sibling module travelled
    assert _result(out)["status"] == "paused"
    state = json.loads((out / "state.json").read_text())
    assert state["contract"] == "picks" and state["env_state"]["state"]["tick"] == 1
    assert state["boundary"] == {"label": "tick", "value": 1}

    resumed = package_bundle(contract, trial, {}, initial_state=state["env_state"])
    done = _run_worker(resumed, tmp_path / "sandbox-2")
    assert _result(done)["status"] == "completed"
    assert [e["data"]["tick"] for e in _events(done) if e["kind"] == "picked"] == [1]


def test_single_trial_worker_fails_cleanly_on_a_bad_spec(tmp_path: Path) -> None:
    (tmp_path / "trial_spec.json").write_text('{"trial": {}}')
    proc = _loop(tmp_path, "run", "--single-trial", "trial_spec.json", "--out", "out")
    _clean_failure(proc, "bad trial spec")
    assert not (tmp_path / "out").exists()


async def test_run_cloud_job_dispatches_real_workers_through_the_cli(tmp_path: Path) -> None:
    import asyncio

    from loop.cloud import run_cloud_job
    from loop.core import Trial

    contract = _picks_dir(tmp_path)
    seats = (("north", "policy:random"), ("south", "policy:random"))
    trials = [Trial(f"trial-{i:03d}", "picks", {}, i, "main", seats) for i in range(3)]

    async def local_worker(bundle: dict[str, Any], trial_dir: Path) -> None:
        sandbox = tmp_path / f"sandbox-{bundle['trial_id']}"
        sealed = await asyncio.to_thread(_run_worker, bundle, sandbox)
        shutil.copytree(sealed, trial_dir)

    job_dir = tmp_path / "runs" / "cloud-job"
    outcomes = await run_cloud_job("modal", contract, trials, job_dir, n_concurrent=3,
                                   worker=local_worker)
    assert [o.status for o in outcomes] == ["completed"] * 3
    seen = json.loads(_ok(tmp_path, "inspect", "cloud-job", "--json").stdout)
    assert [t["result"]["status"] for t in seen["trials"]] == ["completed"] * 3


def test_cloud_flag_dispatches_each_trial_to_its_own_remote_worker(tmp_path: Path) -> None:
    _picks_dir(tmp_path)
    sdk, sandboxes = tmp_path / "sdk", tmp_path / "sandboxes"
    sdk.mkdir()
    sandboxes.mkdir()
    (sdk / "daytona.py").write_text(FAKE_DAYTONA_PY)
    env = {"PYTHONPATH": str(sdk), "FAKE_DAYTONA_ROOT": str(sandboxes),
           "PATH": f"{LOOP.parent}{os.pathsep}{os.environ['PATH']}"}
    _ok(tmp_path, "run", "picks", *RANDOM, "-n", "2", "--n-concurrent", "2", "--seed", "3",
        "--cloud", "daytona", "--swap", "north,south", env=env)
    (job,) = _jobs(tmp_path)
    config = json.loads((job / "config.json").read_text())
    assert config["cloud"] == "daytona" and len(config["trials"]) == 4
    assert json.loads((job / "result.json").read_text())["counts"] == {"completed": 4}
    workers = sorted(p for p in sandboxes.iterdir() if p.is_dir())
    assert len(workers) == 4 and all((w / "deleted").exists() for w in workers)  # 1 trial each

    cloud_stories = {d.name: _story(d) for d in job.iterdir() if d.is_dir()}
    assert sorted(cloud_stories) == ["trial-000", "trial-000-swap", "trial-001", "trial-001-swap"]
    for trial in config["trials"]:
        assert _result(job / trial["trial_id"])["provenance"]["trial"]["tags"] == trial["tags"]
    shutil.rmtree(tmp_path / "runs")
    _ok(tmp_path, "run", "picks", *RANDOM, "-n", "2", "--seed", "3", "--swap", "north,south",
        "--quiet")  # the same plan, refereed locally, tells the same story
    (local_job,) = _jobs(tmp_path)
    assert {d.name: _story(d) for d in local_job.iterdir() if d.is_dir()} == cloud_stories


def test_cloud_flag_fails_fast_on_an_unknown_provider_or_a_human_seat(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), *RANDOM, "--cloud", "azure")
    _clean_failure(proc, "azure", "daytona | aws | modal")
    proc = _loop(tmp_path, "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
                 "--cloud", "modal", stdin="")
    _clean_failure(proc, "human")
    assert not (tmp_path / "runs").exists()


def test_cloud_worker_failure_is_sealed_as_an_infra_error(tmp_path: Path) -> None:
    sdk = tmp_path / "sdk"  # an "SDK" whose sandbox never comes up
    sdk.mkdir()
    (sdk / "daytona.py").write_text("class Daytona:\n    def create(self):\n"
                                    "        raise RuntimeError('quota exceeded')\n")
    proc = _loop(tmp_path, "run", str(SEALED_BID), *RANDOM, "--cloud", "daytona",
                 env={"PYTHONPATH": str(sdk)})
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    result = _result(_jobs(tmp_path)[0] / "trial-000")
    assert (result["status"], result["fault"]) == ("error", "infra")
    assert "quota exceeded" in result["reason"]


def test_infra_failure_points_first_time_users_at_the_kernel_lens_and_job_log(
        tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), "-s", "1@anthropic/claude-haiku-5-5",
                 "-s", "1@policy:random", env={"ANTHROPIC_API_KEY": ""})
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    job = _jobs(tmp_path)[0].name
    assert "fault=infra" in proc.stdout and "ANTHROPIC_API_KEY" not in proc.stdout  # public
    assert f"Next: loop inspect {job} --lens kernel\n" in proc.stdout
    assert f"Log:  runs/{job}/job.log" in proc.stdout
    kernel = _ok(tmp_path, "inspect", job, "--lens", "kernel").stdout.splitlines()[0]
    assert "missing ANTHROPIC_API_KEY" in kernel  # following the hint finds the real cause
    for safe_lens in ("public", "seat:seat_0"):
        assert "ANTHROPIC_API_KEY" not in _ok(tmp_path, "inspect", job, "--lens", safe_lens).stdout
    assert "missing ANTHROPIC_API_KEY" in (tmp_path / "runs" / job / "job.log").read_text()
    ok = _ok(tmp_path, "run", str(SEALED_BID), *RANDOM)
    assert f"Next: loop inspect {_jobs(tmp_path)[-1].name} --lens public" in ok.stdout
    assert "--lens kernel" not in ok.stdout


# ------------------------------------------------------------------ suite.toml


def test_suite_toml_runs_its_contracts_in_sequence(tmp_path: Path) -> None:
    suite = tmp_path / "my suite"
    suite.mkdir()
    _picks_dir(suite)
    shutil.copy(SEALED_BID, suite / "sealed_bid.py")
    (suite / "suite.toml").write_text('contracts = ["sealed_bid.py", "picks"]\n')
    for i, target in enumerate((suite / "suite.toml", suite)):  # the file, or its directory
        proc = _ok(tmp_path, "run", str(target), *RANDOM, "--seed", "4")
        jobs = _jobs(tmp_path)[2 * i:]
        assert [job.name.rsplit("-", 1)[1] for job in jobs] == ["sealed_bid", "picks"]
        for job in jobs:
            assert _result(job / "trial-000")["status"] == "completed"
            assert f"Next: loop inspect {job.name}" in proc.stdout
    assert json.loads(_ok(tmp_path, "inspect", "latest", "--json").stdout)["job"] == jobs[-1].name
    plan = _ok(tmp_path, "run", str(suite), *RANDOM, "--plan-only").stdout
    assert plan.count('"job_id"') == 2 and len(_jobs(tmp_path)) == 4


@pytest.mark.parametrize("text", ["", "contracts = []\n", 'contracts = "picks"\n', "not toml ["])
def test_suite_toml_without_a_contract_list_fails_cleanly(tmp_path: Path, text: str) -> None:
    (tmp_path / "suite.toml").write_text(text)
    _clean_failure(_loop(tmp_path, "run", "suite.toml", *RANDOM), "contracts")
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("entries", ['["picks", 3]', '["picks", {a = 1}]', '[""]',
                                     '["picks", "  "]'])
def test_suite_toml_with_a_non_string_or_blank_entry_fails_cleanly(
        tmp_path: Path, entries: str) -> None:
    _picks_dir(tmp_path)
    (tmp_path / "suite.toml").write_text(f"contracts = {entries}\n")
    _clean_failure(_loop(tmp_path, "run", "suite.toml", *RANDOM), "contracts = [")
    assert not (tmp_path / "runs").exists()


# ------------------------------------------------------------------ contract.toml [params]

PARAMS_PY = '''
from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit


class Pick(Action):
    """Pick a number from 0 to 9."""
    number: int


class Paramed(TickKit):
    name, actions = "paramed", (Pick,)

    def seats(self, params):
        return tuple(SeatSpec(f"s{i}", "player") for i in range(params.get("n", 2)))

    def setup(self, ctx):
        self.bonus = ctx.trial.params.get("bonus", 0)
        return self.State()

    def step(self, state, actions, rng, emit):
        result = {"bonus": self.bonus, "acted": len(actions)}
        return Outcome("completed", None, result) if state.tick == 1 else None
'''


def _paramed_dir(parent: Path, params: str) -> Path:
    contract = parent / "paramed"
    contract.mkdir(exist_ok=True)
    (contract / "contract.py").write_text(PARAMS_PY)
    (contract / "contract.toml").write_text(f'[contract]\nid = "paramed"\nseats = 2\n\n{params}')
    return contract


def test_contract_toml_params_reach_seats_and_trial_params_but_never_override_a_resume(
        tmp_path: Path) -> None:
    contract = _paramed_dir(tmp_path, "[params]\nn = 3\nbonus = 7\n")
    plan = json.loads(_ok(tmp_path, "run", "paramed", "-s", "3@policy:random",
                          "--plan-only").stdout)
    assert plan["trials"][0]["params"] == {"n": 3, "bonus": 7}
    assert [s for s, _ in plan["trials"][0]["seats"]] == ["s0", "s1", "s2"]
    _ok(tmp_path, "run", "paramed", "-s", "3@policy:random", "--quiet")
    (job,) = _jobs(tmp_path)
    assert _result(job / "trial-000")["metrics"] == {"bonus": 7, "acted": 3}

    _ok(tmp_path, "run", "paramed", "-s", "3@policy:random", "--stop-at", "tick=1", "--quiet")
    paused = _jobs(tmp_path)[-1] / "trial-000"
    assert json.loads((paused / "state.json").read_text())["params"] == {"n": 3, "bonus": 7}
    (contract / "contract.toml").write_text("[params]\nn = 2\nbonus = 99\n")  # edited later
    _ok(tmp_path, "run", "paramed", "-s", "3@policy:random", "--from", str(paused), "--quiet")
    assert _result(_jobs(tmp_path)[-1] / "trial-000")["metrics"] == {"bonus": 7, "acted": 3}


def test_misplaced_contract_params_fail_cleanly(tmp_path: Path) -> None:
    _paramed_dir(tmp_path, "[contract.params]\nn = 3\n")
    _clean_failure(_loop(tmp_path, "run", "paramed", *RANDOM), "top level", "[params]")
    assert not (tmp_path / "runs").exists()


# ------------------------------------------------------------------ suite import isolation

HELPER_PY = '''
from helper import VAL

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit


class Pick(Action):
    """Pick a number from 0 to 9."""
    number: int


class Helped(TickKit):
    name, actions = "{name}", (Pick,)

    def seats(self, params):
        return (SeatSpec("p0", "player"), SeatSpec("p1", "player"))

    def step(self, state, actions, rng, emit):
        import helper  # a lazy import must see this contract's helper too
        return Outcome("completed", None, {{"val": VAL, "lazy": helper.VAL}})
'''


def _helped_dir(parent: Path, name: str, val: int) -> Path:
    contract = parent / name
    contract.mkdir(parents=True)
    (contract / "contract.py").write_text(HELPER_PY.format(name=name))
    (contract / "helper.py").write_text(f"VAL = {val}\n")
    return contract


def test_suite_contracts_each_import_their_own_same_named_sibling_helper(tmp_path: Path) -> None:
    _helped_dir(tmp_path, "alpha", 1)
    _helped_dir(tmp_path, "beta", 2)
    want = {"alpha": {"val": 1, "lazy": 1}, "beta": {"val": 2, "lazy": 2}}
    for order in (["alpha", "beta"], ["beta", "alpha"]):
        (tmp_path / "suite.toml").write_text(f"contracts = {json.dumps(order)}\n")
        before = len(_jobs(tmp_path))
        _ok(tmp_path, "run", "suite.toml", *RANDOM, "--quiet")
        jobs = _jobs(tmp_path)[before:]
        got = {json.loads((j / "config.json").read_text())["contract"]["name"]:
               _result(j / "trial-000")["metrics"] for j in jobs}
        assert got == want, order
        plan = _ok(tmp_path, "run", "suite.toml", *RANDOM, "--plan-only").stdout
        assert plan.count('"job_id"') == 2


def test_namespaced_contract_name_gets_a_flat_job_dir_but_keeps_its_logical_name(
        tmp_path: Path) -> None:
    from loop.store import job_slug

    assert job_slug("classics/lmsr_prediction_market") == "classics-lmsr_prediction_market"
    assert job_slug("../../etc") == "etc" and job_slug("/") == "contract"
    assert job_slug("a/../b") == "a-b" and len(job_slug("x" * 260)) == 80
    assert job_slug("a b\x00c") == "a-b-c" and job_slug("sealed_bid") == "sealed_bid"
    contract = _helped_dir(tmp_path, "demo", 1)
    (contract / "contract.py").write_text(HELPER_PY.format(name="classics/demo_market"))
    _ok(tmp_path, "run", "demo", *RANDOM, "--quiet")
    (job,) = _jobs(tmp_path)
    assert job.name.endswith("-classics-demo_market") and job.parent == tmp_path / "runs"
    seen = json.loads(_ok(tmp_path, "inspect", "latest", "--json").stdout)
    assert seen["job"] == job.name and seen["trials"][0]["result"]["status"] == "completed"
    config = json.loads((job / "config.json").read_text())
    assert config["contract"]["name"] == config["trials"][0]["contract"] == "classics/demo_market"


def test_sibling_isolation_handles_symlinks_namespace_pkgs_and_never_purges_loop_or_venv(
        tmp_path: Path) -> None:
    # 1. PEP 420 namespace package (`helpers/util.py`, no `__init__.py`) + symlinked contract entry
    ns_body = (
        "from helpers import util\n"
        "from loop.core import Outcome, SeatSpec\n"
        "from loop.kit import Action, TickKit\n"
        "class Go(Action):\n    x: int = 0\n"
        "class C(TickKit):\n    name, actions = {name!r}, (Go,)\n"
        "    def seats(self, params): return (SeatSpec('a', 'p'), SeatSpec('b', 'p'))\n"
        "    def step(self, s, a, r, e): return Outcome('completed', None, {{'v': util.V}})\n"
    )
    for tag, val in (("one", 1), ("two", 2)):
        d = tmp_path / "real" / tag
        (d / "helpers").mkdir(parents=True)
        (d / "helpers" / "util.py").write_text(f"V = {val}\n")
        (d / "contract.py").write_text(ns_body.format(name=tag))
        (tmp_path / f"link_{tag}.py").symlink_to(d / "contract.py")
    (tmp_path / "suite.toml").write_text('contracts = ["link_one.py", "link_two.py"]\n')
    _ok(tmp_path, "run", "suite.toml", *RANDOM, "--quiet")
    got = {json.loads((j / "config.json").read_text())["contract"]["name"]:
           _result(j / "trial-000")["metrics"]["v"] for j in _jobs(tmp_path)}
    assert got == {"one": 1, "two": 2}

    # 2. Running a contract inside a repo root with `.venv`/`src/loop` must never purge loop/venv
    from loop import cli

    before = set(sys.modules) - {"loop.kit"}
    saved_path = sys.path[:]
    cli._purge_siblings(ROOT / "examples" / "sealed_bid.py", saved_path, before)
    cli._purge_siblings(ROOT / "README.md", saved_path, before)
    assert "loop.kit" in sys.modules and "pydantic" in sys.modules


def test_purge_drops_nested_namespace_packages_in_any_order(tmp_path: Path, monkeypatch) -> None:
    """A nested namespace package reads its parent from `sys.modules` to list its path, so the
    purge must not drop the parent first. Many siblings: some child follows its parent in any
    set order, whatever PYTHONHASHSEED is."""
    from loop import cli

    names = [f"purge_ns_{i}" for i in range(40)]
    for name in names:
        (tmp_path / name / "inner").mkdir(parents=True)
        (tmp_path / name / "inner" / "leaf.py").write_text("V = 1\n")
    (tmp_path / "contract.py").write_text("")
    before, old_path = set(sys.modules), sys.path[:]
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in names:
        importlib.import_module(f"{name}.inner.leaf")
    cli._purge_siblings(tmp_path, old_path, before)
    assert not [m for m in sys.modules if m.startswith("purge_ns_")]
    assert sys.path == old_path


def test_run_rejects_a_directory_without_a_contract(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    _clean_failure(_loop(tmp_path, "run", "empty", *RANDOM), "contract.py")
    _clean_failure(_loop(tmp_path, "run", str(SEALED_BID)), "-s")
    assert not (tmp_path / "runs").exists()


# ------------------------------------------------------------------ lens gate


def test_view_and_export_refuse_the_kernel_lens_and_keep_canaries_private(tmp_path: Path) -> None:
    _ok(tmp_path, "run", str(SEALED_BID), *RANDOM, "--seed", "42", "--quiet")
    (job,) = _jobs(tmp_path)
    canary = {e["seat"]: e["data"]["canary"] for e in _events(job / "trial-000")
              if e["kind"] == "private.valuation"}
    for command in (("view",), ("export", "atif")):
        for lens in ("kernel", "seat:", "everyone"):
            proc = _loop(tmp_path, *command, "latest", "--lens", lens, "-o", "leak.out")
            _clean_failure(proc, "lens")
            assert proc.stdout == "" and not (tmp_path / "leak.out").exists()
        public = _ok(tmp_path, *command, "latest").stdout
        assert canary["seat_0"] not in public and canary["seat_1"] not in public
        own = _ok(tmp_path, *command, "latest", "--lens", "seat:seat_0").stdout
        assert canary["seat_0"] in own and canary["seat_1"] not in own


def test_view_and_export_refuse_writing_into_target_job_from_other_cwd(tmp_path: Path) -> None:
    _ok(tmp_path, "run", str(SEALED_BID), *RANDOM, "--seed", "1", "--quiet")
    (job,) = _jobs(tmp_path)
    other = tmp_path / "subdir"
    other.mkdir()
    target_out = job / "trial-000" / "oops.html"
    for cmd in (("view", str(job), "-o", str(target_out)),
                ("export", "atif", str(job / "trial-000"), "-o", str(target_out))):
        proc = _loop(other, *cmd)
        _clean_failure(proc, "sealed")
        assert not target_out.exists()


def test_human_seat_exits_promptly_on_timeout_with_open_stdin_and_ignores_blank_enter(
    tmp_path: Path,
) -> None:
    # 1. Open stdin + short timeout must NOT hang in ThreadPoolExecutor shutdown
    proc = subprocess.Popen(
        [str(LOOP), "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
         "--limit", "trial_timeout_sec=0.25", "--seed", "1"],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )
    try:
        proc.wait(timeout=5.0)
    finally:
        if proc.stdin:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
    (job,) = _jobs(tmp_path)
    assert (job / "result.json").is_file()
    assert _result(job / "trial-000")["status"] == "void"

    # 2. Accidental blank Enter re-prompts instead of voiding the trial
    ok = _loop(tmp_path, "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
               "--seed", "2", stdin="\n\n{\"amount\": 41}\n")
    assert ok.returncode == 0, ok.stderr
    job2 = _jobs(tmp_path)[-1]
    assert _result(job2 / "trial-000")["status"] == "completed"


# ------------------------------------------------------------------ v0.2.5 hardening


@pytest.mark.parametrize("limit", ["trial_timeout_sec=nan", "trial_timeout_sec=inf",
                                   "connect_timeout_sec=-1", "trial_timeout_sec=0",
                                   "max_turns=0"])
def test_limit_values_must_be_finite_and_positive(tmp_path: Path, limit: str) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), *RANDOM, "--limit", limit)
    _clean_failure(proc, "bad --limit")
    assert not _jobs(tmp_path)


def test_a_valid_limit_still_runs(tmp_path: Path) -> None:
    _ok(tmp_path, "run", str(SEALED_BID), *RANDOM, "--limit", "trial_timeout_sec=30", "--quiet")


def test_two_human_seats_cannot_share_one_terminal(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), "-s", "2@human")
    _clean_failure(proc, "human")
    assert not _jobs(tmp_path)


def test_concurrent_trials_with_a_human_seat_are_refused(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(SEALED_BID), "-s", "1@human", "-s", "1@policy:random",
                 "-n", "2", "--n-concurrent", "2")
    _clean_failure(proc, "human")
    assert not _jobs(tmp_path)


def test_single_trial_refuses_a_nonempty_out_dir_and_leaves_it_untouched(tmp_path: Path) -> None:
    from loop.cloud import SPEC_FILE, package_bundle
    from loop.core import Trial

    seats = (("seat_0", "policy:random"), ("seat_1", "policy:random"))
    bundle = package_bundle(SEALED_BID, Trial("t", "sealed_bid", {}, 1, "main", seats), {})
    sandbox = _unpack(bundle["archive"], tmp_path / "sandbox")
    out = sandbox / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    proc = _loop(sandbox, "run", "--single-trial", SPEC_FILE, "--out", "mine")
    _clean_failure(proc, "refusing", "mine")
    assert [p.name for p in out.iterdir()] == ["notes.txt"]
    assert (out / "notes.txt").read_text() == "keep me"


def test_bazaar_resume_replays_board_posts_and_balances(tmp_path: Path) -> None:
    _ok(tmp_path, "run", str(BAZAAR), *RANDOM, "--seed", "7", "--stop-at", "tick=2")
    paused = _jobs(tmp_path)[0] / "trial-000"
    before = [e["data"] for e in _events(paused) if e["kind"] == "board.post"]
    assert len(before) == 4  # ask + bid on each of the two ticks played
    _ok(tmp_path, "run", str(BAZAAR), *RANDOM, "--from", str(paused), "--quiet")
    resumed = _jobs(tmp_path)[-1] / "trial-000"
    events = _events(resumed)
    kinds = [e["kind"] for e in events]
    replay = [e["data"] for e in events[:kinds.index("tick")] if e["kind"] == "board.post"]
    assert replay == before  # the earlier table talk is back, ahead of the first live tick
    opened = next(e for e in events if e["kind"] == "market.open")
    balances = json.loads((paused / "state.json").read_text())["env_state"]["helpers"][
        "ledger"]["balances"]
    assert opened["data"]["balances"] == balances and sum(balances.values()) == 100
    _assert_bazaar_conserved(resumed, earlier_trades=balances["seller"])
