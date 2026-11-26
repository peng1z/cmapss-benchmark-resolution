#!/usr/bin/env python3
"""RMSE of the competitive models against official test labels capped at the training cap (Section 4.5).

The reference convention scores predictions against the true RUL supplied by NASA. This script also
scores the same predictions against labels capped at 125 cycles and counts the test engines whose
true RUL exceeds the cap. Values are means over seeds.

Usage: python capped_label_rmse.py --records ../../records/competitive_records.jsonl.gz
"""
import argparse

import numpy as np
import pandas as pd

CAP = 125


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    df = pd.read_json(ap.parse_args().records, lines=True)
    df = df.assign(sq_capped=(df.y_pred - df.y_true.clip(upper=CAP)) ** 2)
    per_seed = df.groupby(["subset", "probe", "seed"]).agg(raw=("sq_err", "mean"), capped=("sq_capped", "mean")) ** 0.5
    print(per_seed.groupby(["subset", "probe"]).mean().round(2).unstack(0).to_string())
    one = df[df.seed == df.seed.min()].drop_duplicates(["subset", "engine"])
    print("\ntest engines with true RUL above the cap:", one.groupby("subset").y_true.apply(lambda y: int((y > CAP).sum())).to_dict())


if __name__ == "__main__":
    main()
