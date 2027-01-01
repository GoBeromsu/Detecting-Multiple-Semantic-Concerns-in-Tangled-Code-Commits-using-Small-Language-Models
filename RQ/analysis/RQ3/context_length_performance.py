"""Mean Hamming loss by token budget using all available predictions."""

import pandas as pd

from .. import CONTEXTS, output_options, read_models
from . import ANALYSIS_OUTPUT_DIR


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_context_length").output_dir
    rows = []
    for size in CONTEXTS:
        row = {"ContextLength": size}
        for model, frame in read_models(size).items():
            row[model] = round(float(frame["hamming_loss"].mean()), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "context_length_performance.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
