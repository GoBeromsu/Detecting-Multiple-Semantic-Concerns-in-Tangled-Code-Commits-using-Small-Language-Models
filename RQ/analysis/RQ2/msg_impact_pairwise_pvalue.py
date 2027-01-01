"""Compare the two message conditions within each model."""

import pandas as pd

from .. import CONFIG, PROJECT_ROOT, csv_path, output_options
from ..pairwise import save_tables
from ..stats_utils import align_paired, compute_pairwise_stats
from . import ANALYSIS_OUTPUT_DIR


def main():
    out = output_options(ANALYSIS_OUTPUT_DIR / "pf_msg_impact_pairwise").output_dir
    results, rows = {}, []
    for model in CONFIG["models"]:
        name = "Qwen (FT)" if model == "QwenFT" else model
        frames = {msg: pd.read_csv(PROJECT_ROOT / csv_path(model, msg)) for msg in (0, 1)}
        # Message presence is the treatment, so only the budget stays in the pairing key.
        matched = align_paired(frames, key=("context_len",))
        if matched[0].empty:
            continue
        stats = compute_pairwise_stats(matched[0]["hamming_loss"].values, matched[1]["hamming_loss"].values)
        results[name] = stats
        rows.append({"model": name, "A": stats["effect_size"], "p": stats["p_value"]})
    save_tables(
        out, "msg_impact", {"by_model": results}, rows,
        models=list(results), comparison="Without Message vs With Message",
    )


if __name__ == "__main__":
    main()
