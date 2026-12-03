"""Command line entry point: ``python -m isl <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import (
    CONFIG_FILE,
    DYNAMIC_MODEL,
    DYNAMIC_STORE,
    EXPORT_DIR,
    MODEL_META,
    RAW_DIR,
    STATIC_MODEL,
    STATIC_STORE,
    Settings,
    ensure_dirs,
)


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.load()
    for attr in ("camera_index", "sequence_keyframes"):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(settings, attr, value)
    if getattr(args, "no_mirror", False):
        settings.augment_mirror = False
    return settings


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import run

    return run(fetch_model=args.fetch_model)


def cmd_labels(args: argparse.Namespace) -> int:
    from .labels import ALL_LABELS, BY_NAME, expand, summary

    if args.expand:
        names = expand(args.expand)
        print("\n".join(names))
        print(f"\n{len(names)} label(s)")
        return 0

    print(summary())
    if args.verbose:
        print()
        for label in ALL_LABELS:
            print(f"  {label.name:<16}{label.group.value:<9}{label.kind.value:<9}{label.hint}")
    else:
        print("\nuse --verbose for hints, or --expand 'A-Z,digits' to list names")
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    from .enroll import EnrollmentSession
    from .labels import expand

    names = expand(args.labels)
    if not names:
        print(f"no labels matched '{args.labels}'", file=sys.stderr)
        return 2

    print(f"enrolling {len(names)} sign(s): {', '.join(names[:12])}"
          + (" ..." if len(names) > 12 else ""))
    print("controls:  SPACE skip   R redo   Q quit\n")

    session = EnrollmentSession(
        names,
        samples=args.samples,
        takes=args.takes,
        settings=_settings(args),
        replace=args.replace,
        countdown_s=args.countdown,
    )
    result = session.run()
    print("\n" + result.format())
    if result.recorded and not args.no_train:
        print("\ntraining...")
        return cmd_train(args)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest_path

    source = Path(args.path or RAW_DIR)
    only = set(args.only.split(",")) if args.only else None
    print(f"ingesting from {source} ...")

    reports = ingest_path(
        source,
        settings=_settings(args),
        only=only,
        replace=args.replace,
    )
    for kind, report in reports.items():
        print(f"\n[{kind}]")
        print(report.format())

    if any(r.total_samples for r in reports.values()) and not args.no_train:
        print("\ntraining...")
        return cmd_train(args)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import train_all

    results = train_all(_settings(args))
    print()
    for result in results:
        print(result.format())
        print()
    if not any(r.trained for r in results):
        print("nothing was trained - record or import some samples first")
        return 1
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .realtime import run

    run(_settings(args), camera=args.camera_index)
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from .web.server import run

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"warning: listening on {args.host} lets other computers on your network use "
            "this app and its data.\n"
            "         Browsers also only allow the camera on http://localhost or https.\n"
        )
    try:
        run(host=args.host, port=args.port, open_browser=not args.no_browser)
    except OSError as exc:
        print(
            f"could not start the web app on port {args.port}: {exc}\n"
            f"another program may be using it - try:  python -m isl web --port {args.port + 1}",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from .dataset import SampleStore
    from .features import FEATURE_DIM, sequence_dim
    from .train import load_metadata

    settings = _settings(args)
    for path, dim, kind in (
        (STATIC_STORE, FEATURE_DIM, "static"),
        (DYNAMIC_STORE, sequence_dim(settings.sequence_keyframes), "dynamic"),
    ):
        try:
            store = SampleStore.load(path, dim, kind)
        except ValueError as exc:
            print(f"[{kind}] {exc}\n")
            continue
        print(store.stats().format(f"[{kind}]  {path}"))
        print()

    meta = load_metadata()
    if meta:
        print("model metadata:")
        for head, info in (meta.get("heads") or {}).items():
            acc = info.get("holdout_accuracy")
            acc_s = "n/a" if acc is None else f"{acc:.1%}"
            print(f"  {head:<9}trained={info.get('trained')}  classes={info.get('classes')}  "
                  f"samples={info.get('samples')}  holdout={acc_s}")
        print(f"  updated: {meta.get('updated_at', 'unknown')}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .dataset import SampleStore
    from .features import FEATURE_DIM, sequence_dim

    settings = _settings(args)
    ensure_dirs()
    out = Path(args.out or EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    for path, dim, kind in (
        (STATIC_STORE, FEATURE_DIM, "static"),
        (DYNAMIC_STORE, sequence_dim(settings.sequence_keyframes), "dynamic"),
    ):
        if not Path(path).exists():
            continue
        store = SampleStore.load(path, dim, kind)
        if not len(store):
            continue
        target = store.export_csv(out / f"{kind}_samples.csv")
        print(f"wrote {target}  ({len(store)} rows)")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    targets: list[Path] = []
    if args.stores or args.all:
        targets += [STATIC_STORE, DYNAMIC_STORE]
    if args.models or args.all:
        targets += [STATIC_MODEL, DYNAMIC_MODEL, MODEL_META]
    if not targets:
        print("nothing selected - pass --stores, --models or --all")
        return 2

    existing = [p for p in targets if Path(p).exists()]
    if not existing:
        print("nothing to delete")
        return 0

    print("about to delete:")
    for path in existing:
        print(f"  {path}")
    if not args.yes:
        reply = input("type 'yes' to confirm: ").strip().lower()
        if reply != "yes":
            print("cancelled")
            return 1
    for path in existing:
        Path(path).unlink()
    print(f"deleted {len(existing)} file(s)")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if args.write_default:
        path = settings.save()
        print(f"wrote {path}")
        return 0
    from dataclasses import asdict

    for key, value in asdict(settings).items():
        print(f"  {key:<28}{value}")
    print(f"\nedit {CONFIG_FILE} to override (create it with --write-default)")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m isl",
        description="Real-time Indian Sign Language recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "typical first run:\n"
            "  python -m isl doctor\n"
            "  python -m isl enroll --labels '__NOTHING__,A-Z,digits' --samples 40\n"
            "  python -m isl run\n\n"
            "or do everything in the browser:\n"
            "  python -m isl web\n"
        ),
    )
    parser.add_argument("--camera", dest="camera_index", type=int, default=None,
                        help="camera index (default 0)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check the environment")
    p.add_argument("--fetch-model", action="store_true",
                   help="download the MediaPipe HandLandmarker bundle")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("labels", help="list the ISL label inventory")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--expand", help="expand a spec, e.g. 'A-Z,digits,words'")
    p.set_defaults(func=cmd_labels)

    p = sub.add_parser("enroll", help="record signs from the webcam")
    p.add_argument("--labels", default="__NOTHING__,A-Z,digits",
                   help="label spec: 'A-Z', 'digits', 'words', 'HELLO,THANK_YOU', 'all'")
    p.add_argument("--samples", type=int, default=40, help="frames per static sign")
    p.add_argument("--takes", type=int, default=8, help="repetitions per dynamic sign")
    p.add_argument("--countdown", type=float, default=3.0)
    p.add_argument("--replace", action="store_true", help="discard existing samples for these signs")
    p.add_argument("--no-train", action="store_true", help="do not train afterwards")
    p.add_argument("--no-mirror", action="store_true", help="skip left-handed mirror augmentation")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("ingest", help="train from uploaded images, videos or a zip")
    p.add_argument("path", nargs="?", help=f"folder or .zip (default {RAW_DIR})")
    p.add_argument("--only", help="comma separated labels to import")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--no-train", action="store_true")
    p.add_argument("--no-mirror", action="store_true")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("train", help="train both heads from the stores")
    p.add_argument("--no-mirror", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("run", help="start the live recogniser")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("web", help="start the browser app (live, enroll, upload, train)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab automatically")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("stats", help="show what has been recorded")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("export", help="dump the stores to CSV")
    p.add_argument("--out", help="output folder")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("reset", help="delete stores and/or models")
    p.add_argument("--stores", action="store_true")
    p.add_argument("--models", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--yes", "-y", action="store_true")
    p.set_defaults(func=cmd_reset)

    p = sub.add_parser("config", help="show or write the settings file")
    p.add_argument("--write-default", action="store_true")
    p.set_defaults(func=cmd_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_dirs()
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except FileNotFoundError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"\n{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
