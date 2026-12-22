"""`loop` command line: run contracts into `./runs/<job_id>/<trial_id>/`, inspect them by lens."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import json
import os
import re
import select
import sys
import textwrap
import tomllib
from datetime import UTC, datetime
from inspect import getsource
from pathlib import Path
from typing import Annotated, Any

import typer

from loop import __version__, load_contract, store
from loop.core import OBSERVE_SEC, Event, Outcome, SeatRunner, Trial, random_seat, run_trial

RUNS, Opt = Path("runs"), typer.Option
LIMITS = {"trial_timeout_sec": float, "connect_timeout_sec": float, "max_turns": int}
Target = Annotated[str, typer.Argument(help="Job id, job or trial directory, or 'latest'.")]
Lens = Annotated[str, Opt(help="public | seat:<id>")]
AsJson = Annotated[bool, Opt("--json", help="Print one JSON object.")]
OutFile = Annotated[Path | None, Opt("--output", "-o", help="Write here instead of stdout.")]
Template = Annotated[str | None, Opt("-t", "--template", help="figgie | mafia | pandemic | pit")]
TEMPLATES = {
    "figgie": (4, "[params]\nseats = 4  # 4 or 5\nrounds = 2\nticks = 25"),
    "mafia": (7, "[params]\nseats = 7\nmax_days = 8\nmax_debate_rounds = 4\nmax_vote_rounds = 3"),
    "pandemic": (4, '[params]\nmax_rounds = 12\noutbreak_limit = 6\ncube_supply = 16\n'
                    'actions_per_round = 2\ndifficulty = "normal"  # "hard"'),
    "pit": (4, "[params]\nseats = 4  # 3..5\nduration_s = 90.0\nmax_actions = 120")}
SCAFFOLD_TOML = '[contract]\nid = "{name}"\nversion = "0.1.0"\nseats = {seats}\n{params}\n'
MCP_SEATS = ("exec:", "harbor:", "claude-code")  # seats that play over the MCP bridge

app = typer.Typer(add_completion=False, no_args_is_help=True, help=(
    "Run multi-agent contracts — executable games and mechanisms with deterministic rules,"
    " sealed trials, and lens-enforced privacy. Quickstart: loop init pit && loop run pit"
    " -s 4@policy:random · Full reference: loop kit --llms"))


@dataclasses.dataclass(frozen=True)
class RunOpts:  # shared by every trial of one `loop run`
    limits: dict[str, Any]
    stop_at: tuple[str, Any] | None = None
    unsafe_host_seats: bool = False
    quiet: bool = True
    n_concurrent: int = 1
    cloud: str | None = None
    plan_only: bool = False


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(2)


@app.callback(invoke_without_command=True)
def _root(version: Annotated[bool, Opt("--version", "-V", help="Show version.")] = False) -> None:
    if version:
        typer.echo(f"loop {__version__} (package: loops-cli; python: {sys.executable})")


def _contracts(path: Path) -> list[Path]:
    """`path` itself, or every contract listed by a `suite.toml` (that file, or one in `path`)."""
    suite = path / "suite.toml" if path.is_dir() else path
    if suite.suffix != ".toml" or not suite.is_file():
        return [path]
    try:
        listed = tomllib.loads(suite.read_text(encoding="utf-8"))["contracts"]
        if (not isinstance(listed, list) or not listed
                or not all(isinstance(e, str) and e.strip() for e in listed)):
            raise ValueError(f"got {listed!r}")
        return [suite.parent / entry for entry in listed]  # relative to the suite file
    except (ValueError, KeyError, TypeError) as exc:
        raise _fail(f'{suite} must set contracts = ["<path>", ...]: {exc}') from exc


def _load_env_class(path: Path) -> type:
    try:
        return load_contract(path)
    except ValueError as exc:
        raise _fail(str(exc)) from exc


def _bind_seats(seat_ids: list[str], flags: list[str]) -> tuple[tuple[str, str], ...]:
    """Expand `-s [N@]AGENT` flags, in order, onto the contract's seats as `Trial.seats`."""
    agents: list[str] = []
    for flag in flags:
        count, agent = re.fullmatch(r"(?:(\d+)[@=])?(.*)", flag).groups()
        if not agent:
            raise _fail(f"bad seat flag {flag!r}; expected [N@]AGENT")
        agents += [re.sub(r"^(py|exec|harbor)=", r"\1:", agent)] * int(count or 1)
    if len(agents) != len(seat_ids):
        raise _fail(f"contract has {len(seat_ids)} seats but -s assigns {len(agents)}")
    return tuple(zip(seat_ids, agents, strict=True))


def _say(text: str) -> None:
    """Print to stdout; a closed pipe (`| head`) mutes output but never fails a trial."""
    try:
        typer.echo(text)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _parse_sets(pairs: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """`--set k=v` (or old `--limit`): a run limit for LIMITS keys, else a contract param."""
    limits: dict[str, Any] = {}
    sets: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if key not in LIMITS and sep and key:
            sets[key] = value
            continue
        try:
            limits[key] = v = LIMITS[key](value)
            if not 0 < v < float("inf"):  # finite and positive; False for nan
                raise ValueError(value)  # a clock must be a positive, finite number
        except (KeyError, ValueError) as exc:
            raise _fail(f"bad --limit/--set {pair!r}; expected k=v (limits {sorted(LIMITS)}"
                        " take a positive number)") from exc
    return limits, sets


def _apply_sets(params: dict[str, Any], sets: dict[str, str]) -> dict[str, Any]:
    """Override declared `[params]`: the key must exist, the value keeps the baseline's type."""
    if sets and (clash := LIMITS.keys() & params.keys()):
        raise ValueError(f"[params] {sorted(clash)} shadow run limits; rename them to use --set")
    for key, raw in sets.items():
        if key not in params:
            hint = f"known: {sorted(params)}" if params else "declare it in [params] first"
            raise ValueError(f"unknown --set param {key!r}; {hint}")
        base = params[key]
        try:
            new = raw if isinstance(base, str) else json.loads(raw)
            json.dumps(new, allow_nan=False)
        except ValueError as exc:
            raise ValueError(f"--set {key}: {raw!r} is not valid JSON: {exc}") from exc
        if type(new) is not type(base) and not (type(base) is float and type(new) is int):
            raise ValueError(f"--set {key}: expected {type(base).__name__}, got {raw!r}")
        params[key] = float(new) if type(base) is float else new
    return params


async def _readline() -> str:
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError):
        return next((ln for raw in iter(sys.stdin.readline, "") if (ln := raw.strip())), "")
    while True:
        buf = bytearray()
        while not buf.endswith(b"\n"):
            while not select.select([fd], [], [], 0.0)[0]:
                await asyncio.sleep(0.05)
            if not (ch := os.read(fd, 1)):
                break
            buf += ch
        if (line := buf.decode(sys.stdin.encoding or "utf-8", "replace").strip()) or not buf:
            return line  # "" only at EOF


async def _human_seat(seat_id: str, port: Any, _rng: Any) -> None:
    """`human`: play a seat at the terminal; JSON or `<tool> <json>`; Ctrl-D (EOF) leaves."""
    cursor = 0
    while (obs := await port.observe(seat_id, cursor, OBSERVE_SEC)).status != "ended":
        cursor = obs.cursor
        for event in obs.events:
            typer.echo(f"[{seat_id}] {event.kind} {json.dumps(event.data, sort_keys=True)}")
        if not obs.action_token:
            continue
        specs = {spec.name: spec for spec in port.action_specs(seat_id)}
        for spec in specs.values():
            typer.echo(f"[{seat_id}] tool {spec.name}: {spec.description} "
                       f"{json.dumps(spec.json_schema, sort_keys=True)}")
        typer.echo(f"[{seat_id}] your move ({' | '.join(specs)}):")
        if not (line := await _readline()):
            return
        name, _, raw = line.partition(" ")
        name, raw = (next(iter(specs)), line) if name not in specs and len(specs) == 1 else (
            name, raw)
        try:
            ack = await port.act(seat_id, obs.action_token, name, json.loads(raw))
            err = "" if ack.status == "accepted" else f"{ack.code} {ack.reason or ''}".rstrip()
        except ValueError as exc:
            err = f"not JSON ({exc})"
        if err:
            typer.echo(f"[{seat_id}] rejected: {err}; try again")


def _runner(agent: str, tdir: Path, opts: RunOpts, env_cls: type, bridge: Any = None) -> SeatRunner:
    """Resolve a seat: policy:random, human, py:<mod>:<fn>, exec:/harbor:/claude-code (MCP)
    or an LLM (`anthropic/<m>[?thinking=adaptive&effort=low]`)."""
    if agent in ("policy:random", "human"):
        return random_seat if agent == "policy:random" else _human_seat
    try:
        if agent.startswith("py:"):
            module, _, attr = agent[3:].partition(":")
            sys.path.insert(0, os.getcwd()) if os.getcwd() not in sys.path else None
            return getattr(importlib.import_module(module), attr)
        if agent.startswith(MCP_SEATS):
            from loop.harbor import make_seat
            return make_seat(agent, bridge, trial_dir=tdir,
                             free_text_contract=bool(getattr(env_cls, "free_text", False)),
                             unsafe_host_seats=opts.unsafe_host_seats)
        from loop.llm import make_llm_seat
        return make_llm_seat(agent, trial_dir=tdir, max_turns=opts.limits.get("max_turns", 8))
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        raise _fail(f"unknown seat agent {agent!r}: {exc}") from exc


def _parse_stop_at(raw: str | None) -> tuple[str, Any] | None:
    if raw is None:
        return None
    label, sep, val = raw.partition("=")
    if not (sep and label and val):
        raise _fail(f"bad --stop-at {raw!r}; expected label=value")
    with contextlib.suppress(ValueError):
        val = json.loads(val)
    return label, val


def _swap_pairs(trials: list[Trial], swap: str) -> list[Trial]:
    """Follow every trial with its mirror: same (seed, branch), seats `a` and `b` trade agents."""
    a, _, b = swap.partition(",")
    agents = dict(trials[0].seats)
    if a == b or not {a, b} <= set(agents):
        raise _fail(f"bad --swap {swap!r}; expected two distinct seats of {sorted(agents)}")
    mirror = tuple((seat, agents[{a: b, b: a}.get(seat, seat)]) for seat in agents)
    return [dataclasses.replace(trial, trial_id=trial.trial_id + suffix, seats=seats,
                                tags={"swap": f"{a},{b}", "pair": str(i), "arm": arm})
            for i, trial in enumerate(trials)
            for arm, suffix, seats in (("orig", "", trial.seats), ("swapped", "-swap", mirror))]


def _plan_trials(env_cls: type, path: Path, seat_flags: list[str], n: int, seed: int | None,
                 from_state: Path | None, swap: str | None,
                 sets: dict[str, str]) -> tuple[str, list[Trial], Any]:
    name = getattr(env_cls, "name", env_cls.__name__)
    try:  # a fresh run takes contract.toml [params]; a resumed one keeps its state.json params
        saved = None if from_state is None else store.read_state(from_state)
        if saved is not None and saved["contract"] != name:
            raise ValueError(f"state contract {saved['contract']!r} does not match {name!r}")
        if sets and saved is not None:
            raise ValueError("--set params conflict with --from: a resumed trial keeps its params")
        params = _apply_sets(store.read_contract_params(path), sets) if saved is None \
            else saved["params"]
        seats = _bind_seats([s.seat_id for s in env_cls().seats(params)], seat_flags)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    initial, from_ref = (saved["env_state"], str(from_state)) if saved else (None, None)
    base_seed = saved["seed"] if saved and seed is None else seed or 0
    trials = [Trial(f"trial-{i:03d}", name, params, base_seed if from_ref else base_seed + i,
                    "main" if (from_ref is None or n == 1) else f"g{i}", seats, from_state=from_ref)
              for i in range(n)]
    return name, _swap_pairs(trials, swap) if swap else trials, initial


async def _run_one(env_cls: type, trial: Trial, trial_dir: Path, opts: RunOpts,
                   initial_state: dict[str, Any] | None) -> Outcome:
    """Run one trial (with infra retry) and seal its directory."""
    clocks = {k: v for k, v in opts.limits.items() if k != "max_turns"}
    agents = [agent for _, agent in trial.seats]
    if has_harbor := any(a.startswith("harbor:") for a in agents):
        clocks.setdefault("connect_timeout_sec", 300.0)
    if "human" in agents:  # people think slower than the default 60s trial clock
        clocks.setdefault("trial_timeout_sec", 3600.0)
    live = not opts.quiet and "human" not in agents  # a human seat prints its own view instead
    boundary = opts.stop_at and {"label": opts.stop_at[0], "value": opts.stop_at[1]}
    if live:
        from loop.export import format_event_line
    async def play_with(directory: Path, bridge: Any) -> Outcome:
        for seat_id, _ in trial.seats:
            (directory / "seats" / seat_id).mkdir(parents=True)
        runners = {s: _runner(a, directory, opts, env_cls, bridge) for s, a in trial.seats}
        with store.EventWriter(directory / store.EVENTS_FILE) as writer:
            def sink(e: Event) -> None:
                writer.append(e)
                if live and e.vis == "public":  # the live stream is public-lens only
                    _say(format_event_line(e.kind, e.data, seat=e.seat, prefix=trial.trial_id))
            def on_pause(state: dict[str, Any]) -> None:
                store.write_state(directory, contract=trial.contract, params=trial.params,
                                  seed=trial.seed, env_state=state, boundary=boundary)
            return await run_trial(env_cls(), trial, runners, sink, stop_at=opts.stop_at,
                                   initial_state=initial_state, on_pause=on_pause, **clocks)
    async def attempt(directory: Path) -> Outcome:
        if not any(a.startswith(MCP_SEATS) for a in agents):
            return await play_with(directory, None)
        from loop.mcp import MCPBridge
        host = os.environ.get("LOOP_MCP_HOST", "0.0.0.0" if has_harbor else "127.0.0.1")
        async with MCPBridge(host=host) as bridge:
            return await play_with(directory, bridge)
    outcome = await store.run_with_retry(attempt, trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    extra = {"loop_version": __version__, "trial": dataclasses.asdict(trial)}
    store.write_result(trial_dir, outcome, extra)
    return outcome


async def _run_job(env_cls: type, trials: list[Trial], job_dir: Path, opts: RunOpts,
                   initial_state: dict[str, Any] | None) -> list[Outcome]:
    gate = asyncio.Semaphore(opts.n_concurrent)
    async def gated(trial: Trial) -> Outcome:
        async with gate:
            return await _run_one(env_cls, trial, job_dir / trial.trial_id, opts, initial_state)
    return list(await asyncio.gather(*(gated(t) for t in trials)))


def _run_worker(spec_file: Path, out: Path) -> None:
    """`loop.cloud.worker_command`: run a bundle's one `trial_spec.json` trial, sealed in `out`."""
    if any(out.glob("*")) or out.is_file():
        raise _fail(f"refusing to write into {out}: it already exists and is not empty")
    try:
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        trial = Trial(**{**spec["trial"], "seats": tuple(map(tuple, spec["trial"]["seats"]))})
        opts = RunOpts(spec["limits"], tuple(spec["stop_at"]) if spec["stop_at"] else None,
                       spec["unsafe_host_seats"])
        contract, initial = spec_file.parent / spec["contract_relpath"], spec["initial_state"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _fail(f"bad trial spec {spec_file}: {exc}") from exc
    outcome = asyncio.run(_run_one(_load_env_class(contract), trial, out, opts, initial))
    typer.echo(f"{trial.trial_id}: {outcome.status}")
    if outcome.status == "error":
        raise typer.Exit(1)


def _run_contract(path: Path, opts: RunOpts, *plan: Any) -> list[Outcome]:
    """Plan (`_plan_trials(env_cls, path, *plan)`) and run one contract's job in `./runs/`."""
    env_cls = _load_env_class(path)
    name, trials, initial_state = _plan_trials(env_cls, path, *plan)
    job_dir = RUNS / f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{store.job_slug(name)}"
    config = {"job_id": job_dir.name, "loop_version": __version__, "limits": opts.limits,
              "contract": {"name": name, "path": str(path)}, "n_concurrent": opts.n_concurrent,
              "cloud": opts.cloud, "trials": [dataclasses.asdict(t) for t in trials]}
    if opts.plan_only:
        _say(json.dumps(config, indent=2))
        return []
    humans = sum(a == "human" for _, a in trials[0].seats)  # each needs this one terminal
    if humans and (opts.cloud or humans * min(opts.n_concurrent, len(trials)) > 1):
        raise _fail("a human seat needs this terminal: no --cloud, one human seat at a time")
    if opts.cloud is None:
        for agent in {a for t in trials for _, a in t.seats}:  # fail up front on bad bindings
            _runner(agent, job_dir, opts, env_cls)
        job = _run_job(env_cls, trials, job_dir, opts, initial_state)
    else:
        from loop.cloud import run_cloud_job  # lazy: provider SDKs load only when dispatching
        job = run_cloud_job(opts.cloud, path, trials, job_dir, limits=opts.limits,
                            n_concurrent=opts.n_concurrent, stop_at=opts.stop_at,
                            unsafe_host_seats=opts.unsafe_host_seats, initial_state=initial_state)
    store.log_line(job_dir, f"job start: {len(trials)} trial(s) of {name}")  # creates job_dir
    store.write_json(job_dir / "config.json", config)
    outcomes = asyncio.run(job)
    store.write_job_result(job_dir, {t.trial_id: o for t, o in zip(trials, outcomes, strict=True)})
    if not opts.quiet:
        from loop import export as ex
        for trial, o in zip(trials, outcomes, strict=True):
            fault = f" fault={o.fault}" if o.fault else ""
            _say(f"{trial.trial_id}: {o.status}{fault} (seed={trial.seed}) "
                 f"{ex.clean(o.public()['reason'])}".rstrip())
        rows = [{"result": o.public()} for o in outcomes]  # one trial: its grid; many: aggregate
        for line in (ex.format_metrics_lines(rows[0]["result"]["metrics"]) if len(rows) == 1
                     else ex.format_aggregate_lines(ex.aggregate_metrics(rows))):
            _say(line)
        lens = "kernel" if any(o.status == "error" for o in outcomes) else "public"
        _say(f"Next: loop inspect {(j := job_dir.name)} --lens {lens}\nView: loop view {j} --open")
        if any(o.fault == "infra" for o in outcomes):
            _say(f"Log:  {job_dir}/job.log")
    return outcomes


def _purge_siblings(contract: Path, old_path: list[str], before: set[str]) -> None:
    """Restore `sys.path` and drop only new modules loaded from `contract`'s resolved dir."""
    sys.path[:] = old_path
    root = (contract / "contract.py" if contract.is_dir() else contract).resolve().parent
    skip = [Path(p).resolve() for p in (sys.prefix, sys.base_prefix, Path(store.__file__).parent)]
    skip += [q for e in old_path if e and root in (q := Path(e).resolve()).parents]
    for name in sorted(set(sys.modules) - before, reverse=True):  # children before parents
        if name != "loop" and not name.startswith("loop."):
            mod = sys.modules[name]
            raw = [f] if (f := getattr(mod, "__file__", None)) else getattr(mod, "__path__", ())
            if any((p := Path(x).resolve()).is_relative_to(root)
                   and not any(p.is_relative_to(s) for s in skip) for x in raw if x):
                del sys.modules[name]


@app.command()
def run(
    path: Annotated[Path | None, typer.Argument(help="Contract file/dir or suite.toml.")] = None,
    seat: Annotated[list[str] | None, Opt("--seat", "-s", help=(
        "[N@]AGENT, repeatable: policy:random | human | py=<mod>:<fn> | exec:<cmd> | "
        "claude-code:<model> | harbor:<agent> | anthropic/<m> | openai/<m> | litellm/<m>. "
        "All forms: loop kit --llms"))] = None,
    n: Annotated[int, Opt("-n", min=1, help="Number of trials.")] = 1,
    n_concurrent: Annotated[int, Opt(min=1, help="Trials run at once.")] = 1,
    cloud: Annotated[str | None, Opt(help="A remote worker per trial: daytona|aws|modal.")] = None,
    seed: Annotated[int | None, Opt(help="Base seed (default 0, or the --from state's).")] = None,
    swap: Annotated[str | None, Opt(help="a,b: pair each trial with a seat-swapped twin.")] = None,
    stop_at: Annotated[str | None, Opt(help="Pause at label=value and write state.json.")] = None,
    from_state: Annotated[Path | None, Opt("--from", help="Resume a trial dir/state.json.")] = None,
    set_: Annotated[list[str] | None, Opt("--set", help=(
        f"k=v, repeatable: a limit ({', '.join(LIMITS)}) or a contract.toml param "
        "(not with --from)."))] = None,
    limit: Annotated[list[str] | None, Opt(hidden=True)] = None,  # old spelling of --set
    unsafe_host_seats: Annotated[bool, Opt(
        "--unsafe-host-seats", help="Allow unsandboxed local exec: seats.")] = False,
    quiet: Annotated[bool, Opt("--quiet", help="No live event stream or summary.")] = False,
    plan_only: Annotated[bool, Opt("--plan-only", help="Print the plan; run nothing.")] = False,
    single_trial: Annotated[Path | None, Opt(hidden=True)] = None,
    out: Annotated[Path | None, Opt(hidden=True)] = None,
) -> None:
    """Run a contract (or a suite's contracts) into `./runs/<job_id>/<trial_id>/`, sealed."""
    if single_trial is not None:
        return _run_worker(single_trial, out or single_trial.parent / "trial")
    if path is None or not seat:
        raise _fail("loop run needs a contract PATH and at least one -s [N@]AGENT")
    if cloud not in (None, "daytona", "aws", "modal"):
        raise _fail(f"unknown --cloud {cloud!r}; expected daytona | aws | modal")
    limits, sets = _parse_sets([*(set_ or []), *(limit or [])])
    opts = RunOpts(limits, _parse_stop_at(stop_at), unsafe_host_seats, quiet, n_concurrent,
                   cloud, plan_only)
    outcomes: list[Outcome] = []
    for contract in _contracts(path):
        saved = sys.path[:], set(sys.modules)
        try:
            outcomes += _run_contract(contract, opts, seat, n, seed, from_state, swap, sets)
        finally:
            _purge_siblings(contract, *saved)
    if any(o.status == "error" for o in outcomes):
        raise typer.Exit(1)


@app.command()
def inspect(target: Target, as_json: AsJson = False,
            lens: Annotated[str, Opt(help="public | seat:<id> | kernel")] = "public",
            summary: Annotated[bool, Opt("--summary", help="Compact metrics & counts.")] = False,
            raw: Annotated[bool, Opt("--raw", help="Full uncollapsed text.")] = False) -> None:
    """Show a job's trials (or one trial) through a lens: --raw full text, --json one JSON."""
    from loop import export as ex
    try:
        job, trial_dirs = store.trial_dirs(store.find_run(RUNS, target))
        trials = [store.trial_view(d, lens) for d in trial_dirs]
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        body = [ex.summarize_trial(t) for t in trials] if summary else trials
        agg = {"aggregate": ex.aggregate_metrics(body)} if summary and len(body) > 1 else {}
        return _say(json.dumps({"job": job, "lens": lens, "trials": body, **agg}))
    for line in ex.render_inspect_text(trials, lens, summary=summary, raw=raw):
        _say(line)


def _emit_export(target: str, output: Path | None, build: Any,
                 open_lens: str | None = None) -> None:
    from loop import export as ex  # lazy: keeps CLI startup fast
    try:
        run = store.find_run(RUNS, target)
        sealed = (RUNS, run.parent if (run.parent / "config.json").is_file() else run)
        (_say(f"Opened {ex.open_html_view(run, open_lens, output, *sealed)}")
         if open_lens is not None else ex.write_out(build(ex, run), output, *sealed))
    except (ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc


@app.command()
def view(target: Target, lens: Annotated[str, Opt(help="public | all | seat:<id>")] = "public",
         output: OutFile = None,
         browser: Annotated[bool, Opt("--open", help="Save & open in browser.")] = False) -> None:
    """Render a self-contained HTML replay (`--lens all`: every hand and thought stream)."""
    _emit_export(target, output, lambda ex, run: ex.render_html(run, lens),
                 lens if browser else None)


@app.command()
def export(fmt: Annotated[str, typer.Argument(help="Export format: atif.")], target: Target,
           lens: Lens = "public", output: OutFile = None) -> None:
    """Export a job or trial as validated ATIF-v1.8 JSON."""
    if fmt != "atif":
        raise _fail(f"unknown export format {fmt!r}; expected 'atif'")
    _emit_export(target, output, lambda ex, run: json.dumps(ex.export_atif(run, lens)))


def _llms_section(heading: str) -> str:
    """The body of one llms.txt section, so `loop kit` and `loop kit --llms` never disagree."""
    body = store.bundled_text("llms.txt", "llms.txt").split(f"\n{heading}\n", 1)[1]
    return re.split(r"\n#{2,3} ", body, maxsplit=1)[0].strip("\n") + "\n"  # not a `# comment`


@app.command()
def kit(as_json: AsJson = False, llms: Annotated[bool, Opt(
        "--llms", help="Print llms.txt, the full LLM/agent reference.")] = False) -> None:
    """Describe the authoring kit: 3 contract styles, 4 helpers, copyable snippets."""
    if llms:
        return typer.echo(store.bundled_text("llms.txt", "llms.txt"), nl=False)
    from loop.kit import kit_catalog  # lazy: pulls in pydantic
    if as_json:
        return typer.echo(json.dumps(kit_catalog()))
    typer.echo(_llms_section("## Three contract styles"))  # one source with `--llms`: no drift
    for e in kit_catalog():
        rows = [f"{e['name']}: {e['summary']}\n  visibility: {e['visibility']}",
                *(f"  {t[:-1]} {k}: {v}" for t in ("options", "actions") for k, v in e[t].items())]
        typer.echo("\n".join(rows) + "\n" + textwrap.indent(e["snippet"], "    "))
    typer.echo(_llms_section("### Python seats") + textwrap.indent(getsource(random_seat), "    "))
    typer.echo("Full LLM/agent reference: loop kit --llms")


@app.command()
def init(directory: Annotated[Path | None, typer.Argument(help="Target dir.")] = None,
         template: Template = None) -> None:
    """Scaffold a starter: figgie (1vMany), mafia (ManyvMany), pandemic (ManyvWorld), pit (live).
    With no -t, a DIR named like a template (`loop init mafia`) picks it; else figgie."""
    named = directory is not None and directory.name in TEMPLATES
    template = template or (directory.name if named else "figgie")
    if template not in TEMPLATES:
        raise _fail(f"unknown template {template!r}; expected {', '.join(TEMPLATES)}")
    target = directory or Path(template)
    if target.exists() and not target.is_dir():
        raise _fail(f"{target} exists and is not a directory")
    if taken := [f for f in ("contract.py", "contract.toml") if (target / f).exists()]:
        raise _fail(f"{target / taken[0]} already exists; refusing to overwrite it")
    name = re.sub(r"\W+", "_", target.resolve().name).strip("_").lower() or template
    seats, params = TEMPLATES[template]
    body = store.bundled_text(f"{template}.template", f"examples/{template}.py")
    body = body.replace(f'name = "{template}"', f'name = "{name}"', 1)
    target.mkdir(parents=True, exist_ok=True)
    for fn, text in (("contract.toml", SCAFFOLD_TOML.format(name=name, seats=seats, params=params)),
                     ("contract.py", body)):
        (target / fn).write_text(text, encoding="utf-8")
    typer.echo(f"Next: loop run {target} -s {seats}@policy:random && loop inspect latest")


@app.command()
def doctor(target: Annotated[str, typer.Argument(help="Subsystem: harbor | claude.")] = "harbor",
           no_l1: Annotated[bool, Opt("--no-l1", help="Skip live L1 probe.")] = False,
           as_json: AsJson = False) -> None:
    """Verify local prerequisites for running external seat harnesses."""
    if target not in ("harbor", "claude"):
        raise _fail(f"unknown doctor target {target!r}; expected 'harbor' or 'claude'")
    from loop.harbor import doctor_claude, doctor_harbor
    rep = doctor_claude() if target == "claude" else asyncio.run(doctor_harbor(l1=not no_l1))
    typer.echo(json.dumps(rep) if as_json else "\n".join(
        f"[{'ok' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in rep["checks"]))
    if not rep["ok"]:
        raise typer.Exit(1)


main = app
