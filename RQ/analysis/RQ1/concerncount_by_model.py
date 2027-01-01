"""Hamming loss by concern count on each model's scored rows."""

import pandas as pd

from .. import output_options, read_models
from . import ANALYSIS_OUTPUT_DIR


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_concern_count").output_dir
    groups = {name: data.groupby("concern_count") for name, data in read_models().items()}
    rows = []
    for count in range(1, 6):
        row = {"Count": count}
        for name, group in groups.items():
            if count not in group.groups:
                raise ValueError(f"Missing concern_count={count} for model {name}")
            row[name] = round(float(group.get_group(count)["hamming_loss"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "performance_by_concern_count.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
