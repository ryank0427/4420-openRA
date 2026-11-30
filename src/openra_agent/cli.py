import argparse
import functools
import logging
import sys
import zlib
from collections import Counter
from pathlib import Path

import yaml

from openra_agent import __version__
from openra_agent.agents import VLA_PREFIX, agent_name, make_agent
from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.core.config import CONFIG_DIR, Config, ConfigError, load_config
from openra_agent.core.provenance import collect_meta
from openra_agent.eval.mixes import TRAINING_SEEDS

AGENT_HELP = "who plays our side: attack-nearest, random, teacher, teacher-labels, or vla:<checkpoint folder>"


def short_label(agent: str) -> str:
    """the agent's name for results and run folders; a vla:<checkpoint> path becomes vla-<run>-<step>"""
    if agent.startswith(VLA_PREFIX):
        from openra_agent.policies.agent import checkpoint_label

        return checkpoint_label(agent)
    return agent


def build_parser() -> argparse.ArgumentParser:
    config_options = argparse.ArgumentParser(add_help=False)
    config_options.add_argument(
        "--config", action="append", default=[], metavar="FILE", help="a config file applied after local.yaml"
    )
    config_options.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one setting, e.g. paths.data=d",
    )

    parser = argparse.ArgumentParser(prog="oa", description="OpenRA agent tools.")
    parser.add_argument("--version", action="version", version=f"oa {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")
    commands.add_parser(
        "config",
        parents=[config_options],
        help="show the resolved config and the provenance a run would record",
    )
    battle = commands.add_parser(
        "battle",
        parents=[config_options],
        help="play a battle on a real server and print what happens at each step: the place to start",
    )
    battle.add_argument("--seed", type=int, default=0, help="the same seed gives the same starting armies")
    battle.add_argument("--own", type=int, default=3, help="our units (default: 3)")
    battle.add_argument("--enemy", type=int, default=3, help="enemy units (default: 3)")
    battle.add_argument("--hold", action="store_true", help="the enemy stays put, rather than hunting us")
    battle.add_argument("--fog", action="store_true", help="we see only what's near our units")
    battle.add_argument("--agent", type=agent_name, default="attack-nearest", help=AGENT_HELP)
    battle.add_argument(
        "--battles", type=int, default=1, help="how many to play, with the seed going up by one"
    )
    battle.add_argument(
        "--preview",
        action="store_true",
        help="only draw how it starts: instant, plays nothing, no Docker needed",
    )

    choose = commands.add_parser(
        "choose",
        parents=[config_options],
        help="play every checkpoint of a training run on the validation suite and choose the best (needs the vla extra)",
    )
    choose.add_argument("--run", required=True, help="a training run folder in data/train/")
    choose.add_argument("--suite", default="val_v1", help="the suite to choose on (default: val_v1)")
    choose.add_argument(
        "--steps",
        default=None,
        help="only these checkpoints, by training step, e.g. 15000,20000,25000 (default: every checkpoint)",
    )
    choose.add_argument("--repeats", type=int, default=2, help="times each battle is played (default: 2)")
    choose.add_argument(
        "--check-frames",
        type=int,
        default=500,
        help="held-out frames to check each checkpoint on, for comparison; 0 skips it (default: 500)",
    )
    choose.add_argument("--check-dataset", default="holdout", help="the held-out dataset (default: holdout)")
    choose.add_argument("--pool", default="main", help="the running pool to play on (default: main)")
    choose.add_argument(
        "--url",
        action="append",
        default=[],
        help="play on this server instead of a pool; repeat for more workers",
    )

    evaluate = commands.add_parser(
        "eval",
        parents=[config_options],
        help="play every battle of a suite with an agent, on a running pool, and save the results",
    )
    evaluate.add_argument("--agent", type=agent_name, required=True, help=AGENT_HELP)
    evaluate.add_argument("--suite", required=True, help="a suite in configs/suites/, or a suite's folder")
    evaluate.add_argument("--repeats", type=int, default=2, help="times each battle is played (default: 2)")
    evaluate.add_argument(
        "--seed", type=int, default=0, help="the agent's own seed (battle seeds are the suite's)"
    )
    evaluate.add_argument("--label", default=None, help="the agent's name in the results (default: --agent)")
    evaluate.add_argument("--pool", default="main", help="the running pool to play on (default: main)")
    evaluate.add_argument(
        "--url",
        action="append",
        default=[],
        help="play on this server instead of a pool; repeat for more workers",
    )

    record = commands.add_parser(
        "record",
        parents=[config_options],
        help="record an agent playing battles from the training mix, on a running pool, as training data",
    )
    record.add_argument("--agent", type=agent_name, required=True, help=AGENT_HELP)
    record.add_argument(
        "--each", type=int, required=True, help="battles of each fog x enemy combination, so 4x this in all"
    )
    record.add_argument(
        "--first-seed",
        type=int,
        default=TRAINING_SEEDS,
        help=f"the mix's first seed, at least {TRAINING_SEEDS} so no battle is in a suite (default: {TRAINING_SEEDS})",
    )
    record.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="share of steps the teacher plays a random action (default: 0)",
    )
    record.add_argument("--seed", type=int, default=0, help="the agent's own seed")
    record.add_argument("--name", default=None, help="the run's name in data/runs/ (default: from the agent)")
    record.add_argument("--pool", default="main", help="the running pool to play on (default: main)")
    record.add_argument(
        "--url",
        action="append",
        default=[],
        help="play on this server instead of a pool; repeat for more workers",
    )

    export = commands.add_parser(
        "export",
        parents=[config_options],
        help="turn recorded runs into a LeRobot dataset in data/datasets/ (needs the vla extra)",
    )
    export.add_argument("runs", nargs="+", help="run folders from `oa record`")
    export.add_argument("--name", required=True, help="the dataset's name, its folder in data/datasets/")
    export.add_argument(
        "--workers",
        type=int,
        default=8,
        help="processes exporting shards of the battles in parallel (default: 8)",
    )

    train = commands.add_parser(
        "train",
        parents=[config_options],
        help="fine-tune SmolVLA on an exported dataset, into data/train/ (needs the cuda and vla extras)",
    )
    train.add_argument("--dataset", required=True, help="a dataset in data/datasets/ from `oa export`")
    train.add_argument("--steps", type=int, default=30_000, help="training steps (default: 30000)")
    train.add_argument(
        "--save-every", type=int, default=5_000, help="steps between checkpoints (default: 5000)"
    )
    train.add_argument("--batch-size", type=int, default=None, help="default: vla.batch_size")
    train.add_argument(
        "--num-workers", type=int, default=None, help="data loader workers; default: vla.num_workers"
    )
    train.add_argument("--precision", default=None, help="bf16, fp16 or fp32; default: vla.precision")
    train.add_argument("--device", default=None, help="default: vla.device")
    train.add_argument("--name", default=None, help="the run's name in data/train/ (default: the dataset's)")
    train.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help="actions predicted per decision; only the first is played (default: 50)",
    )

    vla_check = commands.add_parser(
        "vla-check",
        parents=[config_options],
        help="how often a checkpoint's actions match the labels of a dataset it didn't train on",
    )
    vla_check.add_argument("--checkpoint", required=True, help="a pretrained_model folder from `oa train`")
    vla_check.add_argument("--dataset", required=True, help="a dataset in data/datasets/, e.g. holdout")
    vla_check.add_argument(
        "--frames", type=int, default=1000, help="frames to check, spread evenly (default: 1000)"
    )

    stats = commands.add_parser("stats", help="summarize and check one or more recorded runs")
    stats.add_argument("runs", nargs="+", help="run folders from `oa record`")

    compare = commands.add_parser(
        "compare", help="compare two agents' results on the same suite, overall, battle by battle, and by tag"
    )
    compare.add_argument("baseline", help="a run folder from `oa eval`, or a results file")
    compare.add_argument("candidate", help="a run folder from `oa eval`, or a results file")

    server = commands.add_parser("server", help="the game server: its image, and pools of containers")
    server_commands = server.add_subparsers(dest="server_command", metavar="<server command>", required=True)
    build = server_commands.add_parser(
        "build",
        parents=[config_options],
        help="build the server image from server/pins.yaml and server/patches/",
    )
    build.add_argument("--push", action="store_true", help="push to server.repository and print the digest")
    build.add_argument("--platform", default=None, help="default: this machine's, e.g. linux/arm64")
    for name, help_text in (
        ("up", "start a pool of server.pool.containers x server.pool.sessions, each playing a reset first"),
        ("status", "check a pool's containers: the right image, and a reset that succeeds"),
        ("down", "remove a pool's containers, and nothing else"),
    ):
        pool_command = server_commands.add_parser(name, parents=[config_options], help=help_text)
        pool_command.add_argument("--name", default="main", help="the pool's name (default: main)")

    stop = commands.add_parser(
        "stop",
        help="end every game on this machine: this project's processes and server containers, including parallel ones",
    )
    stop.add_argument("--dry-run", action="store_true", help="only list what would be stopped")

    smoke = commands.add_parser(
        "smoke",
        parents=[config_options],
        help="test tiers 1-3 and the race check: real games on a new pool, settings in configs/smoke.yaml",
    )
    smoke.add_argument(
        "--tier",
        required=True,
        choices=["1", "2", "3", "races"],
        help="1: one battle; 2: a few minutes; 3: a full parallel run; races: repeated fresh containers",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "stop":
        from openra_agent.server.stop import stop as stop_everything

        return stop_everything(args.dry_run)
    if args.command == "compare":
        return _compare(args.baseline, args.candidate)
    if args.command == "stats":
        return _stats([Path(run) for run in args.runs])
    try:
        files = [CONFIG_DIR / "smoke.yaml", *args.config] if args.command == "smoke" else args.config
        config = load_config(files, args.set)
    except ConfigError as error:
        parser.error(str(error))

    if args.command == "config":
        if not (CONFIG_DIR / "local.yaml").exists():
            print(
                "note: configs/local.yaml not found; copy one of configs/machines/*.yaml to it",
                file=sys.stderr,
            )
        meta = collect_meta(config)
        meta.pop("config")
        print(yaml.safe_dump({"provenance": meta, "config": config.values}, sort_keys=False), end="")
    elif args.command == "battle":
        return _battle(config, args)
    elif args.command == "eval":
        return _eval(config, args)
    elif args.command == "choose":
        return _choose(config, args)
    elif args.command == "record":
        return _record(config, args)
    elif args.command == "export":
        return _export(config, [Path(run) for run in args.runs], args.name, args.workers)
    elif args.command == "train":
        return _train(config, args)
    elif args.command == "vla-check":
        return _vla_check(config, Path(args.checkpoint), args.dataset, args.frames)
    elif args.command == "server" and args.server_command == "build":
        return _server_build(config, args.push, args.platform)
    elif args.command == "server":
        return _server_pool(config, args.server_command, args.name)
    elif args.command == "smoke":
        return _smoke(config, args.tier)
    return 0


def _setup_logging() -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("openra_agent").setLevel(logging.INFO)


def _battle(config: Config, args: argparse.Namespace) -> int:
    from openra_agent.battle import show, watch_all

    _setup_logging()
    control = EnemyControl.HOLD if args.hold else EnemyControl.HUNT
    scenarios = [
        small_battle(args.seed + index, args.own, args.enemy, fog=args.fog, enemy_control=control)
        for index in range(args.battles)
    ]
    if args.preview:
        for scenario in scenarios:
            show(scenario)
            print()
        return 0
    try:
        summaries = watch_all(scenarios, make_agent(args.agent, args.seed), config)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        print("`uv run oa battle --preview` shows how a battle starts, with no server.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
    if len(summaries) > 1:
        outcomes = Counter(summary.outcome for summary in summaries)
        print(
            f"{len(summaries)} battles: "
            + ", ".join(f"{name} {count}" for name, count in sorted(outcomes.items()))
        )
    return 0


def _eval(config: Config, args: argparse.Namespace) -> int:
    from openra_agent.eval import run
    from openra_agent.eval.compare import agent_stats, stats_text
    from openra_agent.eval.suite import SuiteError, load_suite

    _setup_logging()
    label = args.label or short_label(args.agent)
    try:
        suite = load_suite(Path(args.suite) if Path(args.suite).is_dir() else args.suite)
    except (FileNotFoundError, SuiteError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.url:
        urls, server_pool = list(args.url), None
    else:
        found = _pool_urls(config, args.pool)
        if isinstance(found, str):
            print(f"error: {found}", file=sys.stderr)
            return 1
        urls, server_pool = found
    folder = run.new_run(config, suite, label, server_pool)
    total = len(suite.scenarios) * args.repeats
    print(
        f"{label} plays {suite.name} ({suite.fingerprint}) x{args.repeats}: {total} battles on {len(urls)} workers"
    )
    print(f"results: {folder}")
    played: list = []

    def report(result) -> None:
        played.append(result)
        outcome = result.summary.outcome if result.summary else f"failed: {result.error}"
        print(f"[{len(played)}/{total}] {result.scenario} repeat {result.repeat}: {outcome}", flush=True)

    try:
        results = run.evaluate(
            suite, args.agent, args.repeats, urls, seed=args.seed, label=label, on_result=report
        )
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped: nothing saved", file=sys.stderr)
        return 130
    run.save_run(results, folder)
    print(stats_text(agent_stats(results)))
    return 0


def _record(config: Config, args: argparse.Namespace) -> int:
    from openra_agent.battle import parallel
    from openra_agent.battle.parallel import BattleJob
    from openra_agent.core.types import StepSettings
    from openra_agent.eval.mixes import mix
    from openra_agent.record.recorder import check_run, new_recording, record_many

    _setup_logging()
    if args.each < 1:
        print(f"error: --each must be at least 1, not {args.each}", file=sys.stderr)
        return 1
    if args.first_seed < TRAINING_SEEDS:
        print(
            f"error: --first-seed must be at least {TRAINING_SEEDS}, so no battle is in a suite",
            file=sys.stderr,
        )
        return 1
    try:
        make = functools.partial(make_agent, args.agent, args.seed, args.noise)
        make()
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.url:
        urls, server_pool = list(args.url), None
    else:
        found = _pool_urls(config, args.pool)
        if isinstance(found, str):
            print(f"error: {found}", file=sys.stderr)
            return 1
        urls, server_pool = found
    scenarios = mix(args.each, args.first_seed)
    jobs = [
        BattleJob(scenario, seed=zlib.crc32(f"record/{scenario.name}".encode()) & 0x7FFFFFFF)
        for scenario in scenarios
    ]
    settings = StepSettings.from_config(
        load_config(local=False)
    )  # the suites' step settings, on every machine
    short = short_label(args.agent)
    label = f"{short}(noise={args.noise})" if args.noise else short
    name = args.name or (f"{short}_noise{args.noise}" if args.noise else short)
    folder = new_recording(config, name, server_pool)
    last = max(int(scenario.name.removeprefix("gen_")) for scenario in scenarios)
    print(f"{label} records {len(jobs)} battles (seeds {args.first_seed}-{last}) on {len(urls)} workers")
    print(f"recording: {folder}")
    done: list = []

    def report(result) -> None:
        done.append(result)
        outcome = (
            f"{result.summary.outcome} in {result.summary.steps} steps" if result.summary else result.error
        )
        print(f"[{len(done)}/{len(jobs)}] {result.job.scenario.name}: {outcome}", flush=True)

    try:
        record_many(
            folder,
            jobs,
            make,
            agent=label,
            urls=urls,
            settings=settings,
            make_client=parallel.live_client,
            processes=len(urls) > 1,
            on_result=report,
        )
    except (RuntimeError, ValueError, OSError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"stopped: the {len(done)} battles finished so far stay recorded in {folder}", file=sys.stderr)
        return 130
    print()
    code = _stats([folder])
    return code or (1 if check_run(folder) else 0)


def dataset_root(config: Config, name: str) -> Path:
    return config.path("paths.data") / "datasets" / name


def _export(config: Config, runs: list[Path], name: str, workers: int = 8) -> int:
    import time

    try:
        from openra_agent.policies.export import export
    except ImportError as error:
        print(
            f"error: {error}; export needs the vla extra (uv sync --extra cuda --extra vla)", file=sys.stderr
        )
        return 1
    root = dataset_root(config, name)
    print(f"exporting {', '.join(run.name for run in runs)} to {root}")
    started = time.monotonic()

    def progress(battles: int) -> None:
        if workers > 1 or battles % 100 == 0:
            print(f"  {battles} battles, {time.monotonic() - started:.0f} s", flush=True)

    try:
        notes = export(runs, root, name, on_battle=progress, workers=workers)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"stopped: {root} is incomplete; delete it before exporting again", file=sys.stderr)
        return 130
    print(
        f"{notes['battles']} battles, {notes['episodes']} episodes, {notes['frames']} frames "
        f"in {time.monotonic() - started:.0f} s; formats {notes['formats']}"
    )
    return 0


def _train(config: Config, args: argparse.Namespace) -> int:
    from datetime import UTC, datetime

    from openra_agent.policies.train import TrainSettings, train
    from openra_agent.render.inputs import input_formats

    root = dataset_root(config, args.dataset)
    if not (root / "export.json").is_file():
        print(
            f"error: no exported dataset {args.dataset} in {root.parent}; make one with `oa export`",
            file=sys.stderr,
        )
        return 1
    settings = TrainSettings(
        steps=args.steps,
        batch_size=args.batch_size if args.batch_size is not None else config.get("vla.batch_size"),
        save_every=min(args.save_every, args.steps),
        num_workers=args.num_workers if args.num_workers is not None else config.get("vla.num_workers"),
        device=args.device or config.get("vla.device"),
        precision=args.precision or config.get("vla.precision"),
        chunk_size=args.chunk_size,
    )
    found = settings.problems()
    if found:
        print("error: " + "; ".join(found), file=sys.stderr)
        return 1
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    folder = config.path("paths.data") / "train" / f"{stamp}_{args.name or args.dataset}"
    print(f"training on {args.dataset}: {settings}")
    print(f"run: {folder}")
    try:
        summary = train(folder, root, settings, collect_meta(config, input_formats()), on_line=print)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"stopped: checkpoints saved so far are in {folder}", file=sys.stderr)
        return 130
    print(
        f"done: {summary['seconds_per_step']} s per step, loss {summary['loss_first_last']}, "
        f"peak {summary['peak_gpu_gb']} GB; checkpoints: {len(summary['checkpoints'])}"
    )
    return 0


def _vla_check(config: Config, checkpoint: Path, dataset: str, frames: int) -> int:
    from openra_agent.policies.check import check

    root = dataset_root(config, dataset)
    if not (root / "export.json").is_file():
        print(f"error: no exported dataset {dataset} in {root.parent}", file=sys.stderr)
        return 1
    if not checkpoint.is_dir():
        print(f"error: no checkpoint at {checkpoint}", file=sys.stderr)
        return 1
    print(f"checking {checkpoint} on {frames} frames of {dataset}")
    result = check(checkpoint, root, frames, config.get("vla.device"), config.get("vla.precision"))
    print(result.text())
    return 0


def _stats(folders: list[Path]) -> int:
    from openra_agent.record.recorder import check_run
    from openra_agent.record.stats import battle_stats

    try:
        print(battle_stats(folders).text())
        problems = [f"{folder.name}: {problem}" for folder in folders for problem in check_run(folder)]
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("check: " + ("every stored action decodes to the action played" if not problems else ""))
    for problem in problems:
        print(f"  {problem}")
    return 1 if problems else 0


def _choose(config: Config, args: argparse.Namespace) -> int:
    from openra_agent.eval import run
    from openra_agent.eval.compare import agent_stats, stats_text
    from openra_agent.eval.suite import SuiteError, load_suite
    from openra_agent.policies.agent import checkpoint_label
    from openra_agent.policies.choose import CheckpointResult, best, save_choice, step_of, table
    from openra_agent.policies.train import checkpoints

    _setup_logging()
    train_run = Path(args.run)
    found = checkpoints(train_run)
    if not found:
        print(
            f"error: no checkpoints in {train_run}; give a training run folder from oa train", file=sys.stderr
        )
        return 1
    if args.steps:
        try:
            wanted = {int(step) for step in args.steps.split(",") if step.strip()}
        except ValueError:
            print(
                f"error: --steps must be training steps separated by commas, not {args.steps!r}",
                file=sys.stderr,
            )
            return 1
        missing = sorted(wanted - {step_of(checkpoint) for checkpoint in found})
        if missing:
            have = ", ".join(str(step_of(checkpoint)) for checkpoint in found)
            print(f"error: no checkpoint at step {missing}; {train_run.name} has {have}", file=sys.stderr)
            return 1
        found = [checkpoint for checkpoint in found if step_of(checkpoint) in wanted]
    try:
        suite = load_suite(Path(args.suite) if Path(args.suite).is_dir() else args.suite)
    except (FileNotFoundError, SuiteError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.url:
        urls, server_pool = list(args.url), None
    else:
        pool = _pool_urls(config, args.pool)
        if isinstance(pool, str):
            print(f"error: {pool}", file=sys.stderr)
            return 1
        urls, server_pool = pool
    print(f"choosing among {len(found)} checkpoints of {train_run.name} on {suite.name} x{args.repeats}")
    results: list[CheckpointResult] = []
    try:
        for checkpoint in found:
            agent = f"vla:{checkpoint}"
            label = checkpoint_label(agent)
            folder = run.new_run(config, suite, label, server_pool)
            played = run.evaluate(suite, agent, args.repeats, urls, label=label)
            run.save_run(played, folder)
            stats = agent_stats(played)
            print(stats_text(stats), flush=True)
            failed = sum(result.summary is None for result in played)
            outcomes = [result.summary.outcome for result in played if result.summary is not None]
            results.append(
                CheckpointResult(
                    str(checkpoint),
                    label,
                    step_of(checkpoint),
                    outcomes.count("win"),
                    outcomes.count("draw"),
                    outcomes.count("lose"),
                    failed,
                    str(folder),
                )
            )
        if args.check_frames > 0:
            results = _with_checks(config, results, args.check_dataset, args.check_frames)
    except KeyboardInterrupt:
        print("stopped: the checkpoints played so far are saved as oa eval runs", file=sys.stderr)
        return 130
    chosen = best(results)
    print(table(results, chosen))
    suite_info = {"name": suite.name, "fingerprint": suite.fingerprint, "repeats": args.repeats}
    print(f"chosen: {chosen.checkpoint}\nsaved: {save_choice(train_run, suite_info, results, chosen)}")
    return 0


def _with_checks(config: Config, results: list, dataset: str, frames: int) -> list:
    import dataclasses

    from openra_agent.policies.agent import vla_settings
    from openra_agent.policies.check import check

    root = dataset_root(config, dataset)
    if not (root / "export.json").is_file():
        print(f"note: no dataset {dataset}, so no held-out checks", file=sys.stderr)
        return results
    device, precision = vla_settings()
    checked = []
    for result in results:
        summary = check(Path(result.checkpoint), root, frames, device, precision).to_dict()
        print(
            f"{result.label}: verb {summary['verb_accuracy']}, target {summary['target_accuracy']}",
            flush=True,
        )
        checked.append(dataclasses.replace(result, check=summary))
    return checked


def _pool_urls(config: Config, name: str) -> tuple[list[str], dict] | str:
    """one url per session of a running pool, or why the pool can't be used"""
    from openra_agent.battle.oramap import write_oramap
    from openra_agent.server.pool import Pool, PoolError, PoolSpec, reset_probe

    try:
        spec = PoolSpec.from_config(config, name=name)
        pool = Pool(spec, reset_probe(write_oramap, spec.ticks_per_step))
        bad = [state for state in pool.check() if not state.ok]
        if bad:
            problems = "; ".join(f"{state.server.name}: {state.problem}" for state in bad)
            return f"pool {name} isn't ready ({problems}); start it with `uv run oa server up --name {name}`"
        workers = spec.containers * spec.sessions
        return [assignment.url for assignment in pool.assign(workers)], pool.describe()
    except PoolError as error:
        return str(error)


def _compare(baseline: str, candidate: str) -> int:
    from openra_agent.eval.compare import CompareError, compare
    from openra_agent.eval.run import read_results

    try:
        comparison = compare(read_results(Path(baseline)), read_results(Path(candidate)))
    except (CompareError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(comparison.text())
    return 0


def _server_build(config: Config, push: bool, platform: str) -> int:
    from openra_agent.server import build

    _setup_logging()
    try:
        tag = build.build(
            config.path("paths.data") / "server-build", config.get("server.repository"), platform
        )
        print(f"built {tag}")
        if push:
            print(f"pushed; pin it with server.image: {build.push(tag)}")
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _server_pool(config: Config, command: str, name: str) -> int:
    from openra_agent.battle.oramap import write_oramap
    from openra_agent.server.pool import POOL_LABEL, Pool, PoolError, PoolSpec, reset_probe

    _setup_logging()
    try:
        spec = PoolSpec.from_config(config, name=name)
        pool = Pool(spec, reset_probe(write_oramap, spec.ticks_per_step))
        if command == "down":
            removed = pool.stop()
            print(f"removed {', '.join(removed)}" if removed else f"pool {name} has no containers")
            return 0
        if command == "up":
            pool.start()
            for server in pool.servers:
                print(f"{server.name} {server.url}")
            return 0
        states = pool.check()
        for state in states:
            print(
                f"{state.server.name} {state.server.url} {state.container}: {state.problem or 'a reset succeeds'}"
            )
        expected = {server.name for server in pool.servers}
        for extra in sorted(set(pool.docker.names(POOL_LABEL, name)) - expected):
            print(f"{extra}: not part of a pool of this size; was it started with other settings?")
        return 0 if all(state.ok for state in states) else 1
    except PoolError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _smoke(config: Config, tier: str) -> int:
    from openra_agent.server.pool import PoolError
    from openra_agent.server.smoke import run_tier

    _setup_logging()
    try:
        return run_tier(tier, config)
    except PoolError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; the pool's containers are removed", file=sys.stderr)
        return 130
