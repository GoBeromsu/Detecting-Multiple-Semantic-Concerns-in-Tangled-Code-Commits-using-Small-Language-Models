"""Compare all three models separately at each token budget."""

from .. import CONFIG, CONTEXTS, output_options, read_models
from ..pairwise import compare_models, model_rows, save_tables
from ..stats_utils import align_paired
from . import ANALYSIS_OUTPUT_DIR


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_context_length_pairwise").output_dir
    groups = {}
    for size in CONTEXTS:
        data = align_paired(read_models(size, roles=True))
        groups[size] = compare_models(data)
    save_tables(
        out, "context_length", {"by_context_length": groups}, model_rows(groups, "context"),
        models=[spec["role"] for spec in CONFIG["models"].values()], context_lengths=CONTEXTS,
    )


if __name__ == "__main__":
    main()
