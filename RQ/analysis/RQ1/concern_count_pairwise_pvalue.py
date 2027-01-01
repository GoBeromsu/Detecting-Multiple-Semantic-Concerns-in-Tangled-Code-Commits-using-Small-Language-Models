"""Compare models within each concern count after matching all three arms."""

from .. import output_options, read_models
from ..pairwise import compare_models, model_rows, save_tables
from ..stats_utils import align_paired
from . import ANALYSIS_OUTPUT_DIR


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_concern_count_pairwise").output_dir
    data = align_paired(read_models(roles=True))
    counts = sorted(int(n) for n in next(iter(data.values()))["concern_count"].unique())
    groups = {}
    for count in counts:
        subset = {name: df[df["concern_count"] == count] for name, df in data.items()}
        groups[count] = compare_models(subset)
    save_tables(
        out, "concern_count", {"by_concern_count": groups}, model_rows(groups, "concerns"),
        models=list(data), concern_counts=counts,
    )


if __name__ == "__main__":
    main()
