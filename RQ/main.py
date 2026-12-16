import json

import pandas as pd
import tiktoken

ENCODING_NAME = "cl100k_base"


def _truncate_diffs_equally(
    diffs: list[str],
    available_tokens: int,
    encoding: tiktoken.Encoding,
    *,
    prefix: str = "",
) -> str:
    """Return the full diff if the rendered commit fits, else cap each segment equally.

    The budget covers the prefix (including the optional message) and joined
    diffs, not the system prompt or the model-specific chat template. On
    overflow, a short segment's unused share is deliberately not reassigned.
    """
    full = "\n".join(diffs)
    if len(encoding.encode(prefix + full)) <= available_tokens:
        return full

    fixed = prefix + "\n" * max(0, len(diffs) - 1)
    remaining = available_tokens - len(encoding.encode(fixed))
    if not diffs or remaining < 0:
        raise ValueError("commit message and separators exceed commit budget")

    segments = [encoding.encode(diff) for diff in diffs]
    cap = remaining // len(segments)
    while cap > 0:
        # A token boundary can split a UTF-8 character. Drop the incomplete tail.
        parts = [
            encoding.decode_bytes(ids[:cap]).decode("utf-8", errors="ignore")
            for ids in segments
        ]
        candidate = "\n".join(parts)
        # BPE merges at the boundaries can change after joining the segments.
        if len(encoding.encode(prefix + candidate)) <= available_tokens:
            return candidate
        cap -= 1
    return "\n" * (len(diffs) - 1)  # The fixed part alone was checked above.


def add_truncated_commits(
    tangled_df: pd.DataFrame,
    context_window: int,
    include_message: bool,
) -> pd.DataFrame:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    truncated_texts: list[str] = []
    token_lengths: list[int] = []

    for _, row in tangled_df.iterrows():
        message = str(row.get("commit_message", "")) if include_message else ""
        diffs: list[str] = json.loads(row.get("diff", "[]"))
        prefix = f"- The given commit message: {message}\n - The given commit diff: "
        text = prefix + _truncate_diffs_equally(
            diffs, context_window, encoding, prefix=prefix
        )
        truncated_texts.append(text)
        token_lengths.append(len(encoding.encode(text)))

    return tangled_df.assign(
        truncated_commit=truncated_texts, token_length=token_lengths
    )
