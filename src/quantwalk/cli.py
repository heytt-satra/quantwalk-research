from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .data import atomic_csv, fetch_month, fixture, validate
from .evaluate import evaluate
from .models import forecast
from .research import design, folds


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def verify(folder, input_path):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "predictions.csv",
        "folds.json",
        "ledger.csv",
        "forecast_scores.csv",
        "portfolio_scores.csv",
    }
    if manifest.get("schema") != 1 or set(manifest.get("artifacts", {})) != expected:
        raise ValueError("invalid run manifest")
    for name in sorted(expected):
        if digest((folder / name).read_bytes()) != manifest["artifacts"][name]:
            raise ValueError(f"artifact checksum mismatch: {name}")
    if input_path and digest(input_path.read_bytes()) != manifest["input_sha256"]:
        raise ValueError("input checksum mismatch")
    print(f"Verified {len(expected)} run artifacts")


def fetch(args):
    months = pd.period_range(args.start, args.end, freq="M")
    if not len(months) or months[-1] >= pd.Timestamp.now("UTC").tz_localize(None).to_period("M"):
        raise ValueError("supply a nonempty interval of completed months")
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(fetch_month, months))
    sources = [source for _, source in parts]
    if args.lock and json.loads(args.lock.read_text(encoding="utf-8")) != sources:
        raise ValueError("vendor archives differ from the supplied source lock")
    bars = pd.concat([frame for frame, _ in parts], ignore_index=True)
    validate(bars)
    atomic_csv(bars, args.out)
    write_json(args.out.with_suffix(".sources.json"), sources)


def run(args):
    costs = list(dict.fromkeys(args.cost_bps))
    if not costs or any(not (0 <= c < 10000) for c in costs):
        raise ValueError("one-way cost must be finite and in [0, 10000) bps")
    if not (
        math.isfinite(args.annual_risk)
        and args.annual_risk > 0
        and math.isfinite(args.hurdle_bps)
        and args.hurdle_bps >= 0
    ):
        raise ValueError("invalid annual risk or signal hurdle")
    if args.out.exists():
        raise FileExistsError(f"choose an unused output directory: {args.out}")
    payload = args.input.read_bytes()
    bars = validate(pd.read_csv(io.BytesIO(payload)))
    frames, audits = [], []
    for fold in folds(design(bars), args.train, args.test):
        predictions, audit = forecast(fold, args.seed)
        frames.append(predictions)
        audits.append(audit)
    predictions = pd.concat(frames)
    scores, summary, ledger = evaluate(predictions, costs, args.annual_risk, args.hurdle_bps, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=args.out.parent, prefix=".quantwalk-"))
    try:
        for name, table in (
            ("predictions", predictions.reset_index()),
            ("forecast_scores", scores),
            ("portfolio_scores", summary),
            ("ledger", ledger),
        ):
            table.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
        write_json(stage / "folds.json", audits)
        code = {
            p.name: digest(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        write_json(
            stage / "manifest.json",
            dict(
                schema=1,
                source=args.source,
                instrument=args.instrument,
                input_sha256=digest(payload),
                bars=len(bars),
                first_bar=str(bars.index.min().date()),
                last_bar=str(bars.index.max().date()),
                decision_count=len(predictions),
                fold_count=len(audits),
                seed=args.seed,
                train=args.train,
                test=args.test,
                cost_bps=costs,
                annual_risk=args.annual_risk,
                hurdle_bps=args.hurdle_bps,
                python=platform.python_version(),
                platform=platform.platform(),
                package_code_sha256=code,
                versions={
                    pkg: version(pkg)
                    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch")
                },
                artifacts={p.name: digest(p.read_bytes()) for p in sorted(stage.iterdir())},
            ),
        )
        stage.rename(args.out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"{len(predictions)} OOS decisions across {len(audits)} folds -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Daily UTC spot-market research")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("fixture", help="generate synthetic daily OHLCV for testing")
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--days", type=int, default=900)
    demo.add_argument("--seed", type=int, default=17)
    market = sub.add_parser("fetch", help="verify and assemble monthly Binance BTCUSDT archives")
    market.add_argument("--start", required=True)
    market.add_argument("--end", required=True)
    market.add_argument("--lock", type=Path)
    market.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("verify", help="verify a completed run against its manifest")
    check.add_argument("--run", type=Path, required=True)
    check.add_argument("--input", type=Path)
    research = sub.add_parser("run", help="fit, predict, simulate and write an immutable run")
    research.add_argument("--input", type=Path, required=True)
    research.add_argument("--source", required=True, help="vendor or synthetic generator identifier")
    research.add_argument("--instrument", required=True)
    research.add_argument("--out", type=Path, required=True)
    research.add_argument("--train", type=int, default=365)
    research.add_argument("--test", type=int, default=90)
    research.add_argument("--cost-bps", type=float, nargs="+", default=[0, 5, 10, 25])
    research.add_argument("--annual-risk", type=float, default=0.20)
    research.add_argument("--hurdle-bps", type=float, default=10)
    research.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.command == "fixture":
        atomic_csv(fixture(args.days, args.seed), args.out)
    elif args.command == "fetch":
        fetch(args)
    elif args.command == "verify":
        verify(args.run, args.input)
    else:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        run(args)


if __name__ == "__main__":
    main()
