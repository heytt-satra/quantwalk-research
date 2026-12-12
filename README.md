# Quantwalk

Quantwalk is a daily, single-instrument research engine. It compares return forecasts under a shared, executable timing convention and writes an audit trail for every out-of-sample decision.

## Build journal

1. Define the research contract and initialize a private repository. A completed bar supplies the signal. One full session elapses before entry at the second subsequent open. Exit is the following open. This delay leaves time to process a completed bar on a continuous market. The training set can contain only labels settled before the first test decision date. Research runs use a fixed model roster and parameters.
2. Implement the UTC daily-bar contract, deterministic fixture, checksum-verified BTC/USDT archive reader, causal features, timestamped label intervals, and fixed-width purged folds.
3. Fit two statistical baselines, ridge, XGBoost, and a CPU PyTorch MLP from scratch in every fold. Compare forecasts using paired block intervals and carry each self-financing portfolio across refits through final liquidation.
4. Add a CLI, immutable run directories, input and output hashes, fold audits, pinned vendor archive checksums, and regression tests for future-data shocks, purge boundaries, ledger drift, fees, and drawdowns.
5. Lock the Linux CPU environment, build and test a non-root Docker image, gate tagged releases on CI, publish the wheel, GHCR image, SBOM, and image digest, and deploy an on-demand historical batch to GitHub-hosted Linux runners.
6. Reject an open UTC session and verify output and optional input hashes with the same integrity command on the workstation and the cloud runner.
