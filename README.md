# C-MAPSS Benchmark Resolution

Code for the paper *How Precisely Does the Standard C-MAPSS Test Convention Distinguish Competing Methods?* by Yihan Zhang and Peng Zhang.

The study trains six inexpensive probe models under the standard C-MAPSS test convention, stores every prediction as a per-engine record, and measures how often removing one test engine changes the ranking of the models. Post hoc scripts repeat the main statistics on three deep models and relate the RMSE gap of each model pair to its engine-bootstrap reversal probability.

## Layout

| Path | Contents |
|---|---|
| `src/audit/` | Probe training and per-engine records (`cmapss_audit.py`), derived statistics (`derive_records.py`, `ranking_stats.py`), primary outcome with engine cluster bootstrap (`primary_outcome.py`), tables (`make_tables.py`), container launcher (`run.sh`) |
| `src/supplementary/` | Deep models (`run_competitive.py`), gap against reversal and interval calibration (`supplementary_stats.py`), capped-label RMSE (`capped_label_rmse.py`) |
| `src/figures/` | Figures of the paper |
| `design/design.json` | Design file frozen before the formal run |
| `data/` | Download instructions and sha256 hashes for the NASA data |
| `tests/` | Regression test for the test-window construction |

The per-engine records and analysis outputs are attached to the [v1.0 release](https://github.com/peng1z/cmapss-benchmark-resolution/releases/tag/v1.0).

## Setup

    python -m pip install -r requirements.txt
    python -m pytest tests

Place the twelve C-MAPSS text files in `data/` as described in `data/README.md`.

## Run

    # Probe records and statistics (several hours on a CPU)
    python src/audit/cmapss_audit.py --mode full --data data --out out
    python src/audit/derive_records.py --records out/records.jsonl --out out
    python src/audit/ranking_stats.py --records out/records.jsonl --out out
    python src/audit/primary_outcome.py --records out/harness_records.jsonl

    # Deep models and post hoc statistics
    for s in FD001 FD002 FD003 FD004; do
      python src/supplementary/run_competitive.py --data data --out out/competitive_records.jsonl --subset $s
    done
    python src/supplementary/supplementary_stats.py --probes <official probe records> --competitive out/competitive_records.jsonl --out out/supplementary

The probe runs are seeded and deterministic on the CPU. The deep models were trained with PyTorch 2.8.0 on an Apple GPU (the LSTM on the CPU), so repeated runs agree to floating-point tolerance rather than bit for bit.

## Note

`last_window` in `src/audit/cmapss_audit.py` originally set the `padded` flag after front-padding, so the flag was always false. The fix changes only the flag, not any prediction, and is covered by `tests/test_last_window.py`.

## License

MIT. The C-MAPSS data are provided by NASA and are not redistributed here.
