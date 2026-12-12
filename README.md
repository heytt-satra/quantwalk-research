# Quantwalk

Quantwalk is a daily, single-instrument research engine. It compares return forecasts under a shared, executable timing convention and writes an audit trail for every out-of-sample decision.

**Released and replayed on GitHub-hosted Linux.** The v1.0.1 release gate passed 15 tests and an offline CLI smoke run. The hosted historical batch completed all eight folds, verified its artifacts, and produced 16,896 reconciled model/scenario ledger rows. Download the complete batch from the release. [Release and results](https://github.com/heytt-satra/quantwalk-research/releases/tag/v1.0.1) · [Release build](https://github.com/heytt-satra/quantwalk-research/actions/runs/48967368151) · [Historical batch](https://github.com/heytt-satra/quantwalk-research/actions/runs/48967874611)

## Build journal

1. Define the research contract and initialize a private repository. A completed bar supplies the signal. One full session elapses before entry at the second subsequent open. Exit is the following open. This delay leaves time to process a completed bar on a continuous market. The training set can contain only labels settled before the first test decision date. Research runs use a fixed model roster and parameters.
2. Implement the UTC daily-bar contract, deterministic fixture, checksum-verified BTC/USDT archive reader, causal features, timestamped label intervals, and fixed-width purged folds.
3. Fit two statistical baselines, ridge, XGBoost, and a CPU PyTorch MLP from scratch in every fold. Compare forecasts using paired block intervals and carry each self-financing portfolio across refits through final liquidation.
4. Add a CLI, immutable run directories, input and output hashes, fold audits, pinned vendor archive checksums, and regression tests for future-data shocks, purge boundaries, ledger drift, fees, and drawdowns.
5. Lock the Linux CPU environment, build and test a non-root Docker image, gate tagged releases on CI, publish the wheel, GHCR image, SBOM, and image digest, and deploy an on-demand historical batch to GitHub-hosted Linux runners.
6. Reject an open UTC session and verify output and optional input hashes with the same integrity command on the workstation and the cloud runner.
7. Replay the 2021–2023 BTC/USDT experiment and publish the reference tables, assumptions, reproduction commands and operations guide.

8. The first hosted smoke test exposed a PyTorch dependency on a writable temporary directory. Give the read-only container a bounded temporary filesystem and cut the patched release as v1.0.1.
9. Pull the published image by digest, run the locked dataset on a fresh cloud runner, verify the downloaded ledger and source checksums, and attach the result ZIP to v1.0.1 for long-term retrieval. The hosted input hash matched the workstation replay. All six 10 bp portfolios matched the reference net returns and drawdowns.

## Reproduce the research

Use Python 3.11–3.13. The released image fixes the Linux/amd64 environment. For a local checkout, create a virtual environment and activate it with `source .venv/bin/activate` on Bash or `.venv\Scripts\Activate.ps1` on PowerShell.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
```

An offline fixture exercises the entire modeling and accounting path. Use a new output directory for each run.

```sh
quantwalk fixture --days 900 --out data/fixture.csv
quantwalk run --input data/fixture.csv --source synthetic-v1 --instrument SYNTH --out runs/demo
quantwalk verify --run runs/demo --input data/fixture.csv
```

Replay the historical experiment with its 36 pinned monthly archive hashes. Fetching requires network access. Fitting, simulation and verification work offline.

```sh
quantwalk fetch --start 2021-01 --end 2023-12 --lock examples/btcusdt-2021-2023.sources.json --out data/btc.csv
quantwalk run --input data/btc.csv --source Binance-spot-monthly --instrument BTCUSDT --train 365 --test 90 --annual-risk 0.20 --hurdle-bps 10 --cost-bps 0 5 10 25 --seed 17 --out runs/btc
quantwalk verify --run runs/btc --input data/btc.csv
```

The CSV contract is `date,open,high,low,close,volume` in that order. Each row represents a completed UTC calendar day for the same spot instrument. Prices are in quote currency and volume is in base units. Input must be chronological, gap-free, finite and positive, with consistent OHLC bounds. Exchange-session instruments require an exchange calendar and corporate-action handling before this engine can support them. The source lock identifies the archive vintage downloaded for this experiment. A vendor's later correction can alter what was historically knowable even when every feature is causal. [Vendor archive conventions](https://github.com/binance/binance-public-data)

## From a bar to a forecast

| Event | Available information or action |
| --- | --- |
| Close of UTC day *t* | Observe that day's final OHLCV. Compute recent log returns and their lags, 5/20-day momentum, 10/20-day realized volatility, log high/low range, intraday return and volume relative to the preceding 20 days. |
| Day *t+1* | Leave a full session for publication and execution preparation. |
| Open of *t+2* | Rebalance into the position decided at *t*. |
| Open of *t+3* | Mark the holding to market. The realized target is open(*t+3*) / open(*t+2*) − 1. The next daily decision takes over at this open. |

The first 20 rows warm up the features. The final three bars cannot supply a complete target. Each refit selects the latest 365 eligible decisions whose label exit date is strictly earlier than the first test decision date. It freezes parameters for up to 90 consecutive test decisions and retains the final short fold. Prior test rows can enter a later training window once their labels have matured. Tests perturb future bars, later test features and held-out labels. They also compare scaler moments with the actual training matrix.

The zero and training-mean forecasts set reference error levels. Ridge uses L2 regularization. XGBoost fits 60 depth-two trees. The PyTorch MLP uses one 16-unit hidden layer, a Huber loss and 30 full-batch AdamW updates. Feature scaling and target standardization use each fold's training rows. There is no parameter search on the reported folds. Fix architecture, signal rules and costs before starting a new evaluation. Repeatedly choosing models after inspecting these results consumes this holdout.

## Execution and measurement

A forecast above the fixed 10 bp hurdle takes a long position sized to 20% annualized trailing volatility, capped at 100% of equity. Other forecasts hold cash. Buy-and-hold enters fully at the first eligible open. Every strategy starts with one unit of quote currency. The ledger carries holdings and cash across fold boundaries, rebalances from drifted holdings, charges proportional one-way fees on traded notional and liquidates at the final open. Weights refer to post-fee equity. The 0/5/10/25 bp scenarios apply the same signals to different friction assumptions.

Forecast reports include MAE, RMSE, rank correlation and the paired reduction in squared error relative to zero. The 95% intervals use 500 circular moving-block bootstrap samples with ten-day blocks, shortened for smaller windows. The bootstrap resamples realized loss differences conditional on the fitted forecasts. Intervals exclude model-selection uncertainty and multiple-comparison adjustments. A blank rank correlation or Sharpe denotes an undefined statistic.

Portfolio reports include compounded net return, peak-to-trough drawdown including starting equity, annualized volatility, zero-cash-rate Sharpe, daily traded notional divided by opening equity, exposure and costs in initial NAV units. Annualization uses 365 days. Each fold's drawdown starts with its opening NAV. The full-sample drawdown spans fold boundaries. Open fills assume fractional positions and adequate liquidity. Spread and slippage enter only through the specified basis-point charge. Order-book depth, nonlinear impact, taxes and cash yield are outside the simulation.

## Historical benchmark

The locked BTC/USDT spot dataset contains 1,095 daily bars. Training and warm-up leave 704 unique test decisions in eight folds from January 24, 2022 through December 28, 2023. The first entry was January 26, 2022 and final liquidation was December 31, 2023. These are historical simulations from the reference Windows CPU run. Runtime/library and CPU differences can affect fitted numerical results.

| Model or allocation | Forecast RMSE | Net return at 10 bp | Max drawdown | Mean daily turnover |
| --- | ---: | ---: | ---: | ---: |
| Zero / cash | 2.872% | 0.00% | 0.00% | 0.00% |
| Training mean | 2.877% | 14.33% | −13.98% | 0.76% |
| Ridge | 2.922% | 7.34% | −19.96% | 11.06% |
| XGBoost | 2.941% | −13.49% | −27.77% | 11.95% |
| PyTorch MLP | 2.939% | 1.05% | −15.79% | 10.28% |
| Buy-and-hold | — | 13.79% | −66.73% | 0.28% |

Zero had the lowest forecast RMSE. The training-mean strategy averaged 13.83% exposure, which matters when comparing its drawdown with fully invested buy-and-hold. Ridge returned 16.03% at zero cost and −4.49% at 25 bp. The full tables include each fold and friction scenario. [Forecast results](examples/reference/forecast_scores.csv) · [Portfolio results](examples/reference/portfolio_scores.csv)

## Reading a run

| File | Use |
| --- | --- |
| `predictions.csv` | Join decision date, entry, exit, realized target, volatility, fold and all forecasts. |
| `folds.json` | Inspect training and test boundaries, last eligible label, training counts, feature order and fitted scaling statistics. |
| `ledger.csv` | Reconcile opening equity + gross P&L − cost = closing equity for every date, model and scenario. Costs and traded notional include the final sale. |
| `forecast_scores.csv`, `portfolio_scores.csv` | Compare full-period and per-fold results under identical decision dates. |
| `manifest.json` | Identify the input bytes, package source hashes, environment, seed, parameters and artifact hashes. Keep the manifest with the run. |
| `*.sources.json` | Trace the input CSV back to the downloaded archives. The fetch command places this receipt next to the CSV. |

## Cloud build, release and operations

GitHub Actions supplies ephemeral Linux/amd64 compute, GHCR stores the versioned container, GitHub Releases distributes the wheel and digest receipt, and Actions artifacts store job output. The batch is on demand. The platform needs Actions, package publishing permission on release jobs and network access to the vendor for historical fetches. Compute minutes and artifact/package storage follow the repository owner's GitHub plan.

1. Push a commit or open a pull request. The delivery workflow builds the non-root runtime, executes lint and unit tests in a derived stage and runs the installed CLI against a synthetic dataset in a network-isolated container. CI retains its artifact for 14 days.
2. Update the package version and tag the matching commit with `git tag -a vX.Y.Z -m "Release vX.Y.Z"` and `git push origin vX.Y.Z`. The tag workflow repeats the gate, publishes the image with provenance and an SBOM, pulls it by digest, extracts the wheel, and publishes release assets with checksums.
3. In **Actions → Historical research batch → Run workflow**, select the release tag. With GitHub CLI, run `gh workflow run research.yml -f release=v1.0.1`. The job reads the release's immutable image digest, checks the pinned source archives and runs the models offline. The run log and job conclusion expose failures. The versioned container can also be used with any Linux/amd64 Docker host.
4. Download the research artifact within 30 days. It contains the run directory, input source receipt and exact image reference. Preserve longer-lived evidence in your own artifact archive. To replay or roll back, dispatch the same workflow with a previously released tag. Each attempt gets a separate artifact.
5. If a check fails, inspect its first failed step. An archive mismatch requires investigating the vendor revision before issuing a new source lock. For transient network or runner failures, rerun the failed job. A fresh output path avoids mixing attempts. For container-level replay, sign in to GHCR with package read access and pull the reference in the release's `image.txt`.

## Technology inventory

| Layer | Technology and role |
| --- | --- |
| Data and statistics | Python, pandas, NumPy, SHA-256, CSV and JSON. Python's standard library handles HTTPS, ZIP extraction, concurrent I/O and the CLI. |
| Modeling | scikit-learn for scaling and ridge, XGBoost for gradient-boosted trees, PyTorch CPU for the neural network. |
| Quality and packaging | pytest, Ruff, setuptools, pip, Python wheels and uv for resolving the pinned Linux dependencies. |
| Delivery | Git, GitHub Actions, Docker Buildx/BuildKit, GitHub Container Registry, GitHub Releases, GitHub CLI, build provenance and software bill of materials. |

The implementation lives in [data.py](src/quantwalk/data.py), [research.py](src/quantwalk/research.py), [models.py](src/quantwalk/models.py), [evaluate.py](src/quantwalk/evaluate.py) and [cli.py](src/quantwalk/cli.py). The [release workflow](.github/workflows/delivery.yml) and [research workflow](.github/workflows/research.yml) define the deployed jobs.
