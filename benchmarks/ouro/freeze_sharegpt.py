"""Freeze the token IDs for the shared Ouro W6 and W7 prompts."""

import argparse
import json
import random
from heapq import nsmallest
from pathlib import Path

DATASET = "anon8231489123/ShareGPT_Vicuna_unfiltered"
REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SOURCE = "ShareGPT_V3_unfiltered_cleaned_split.json"
CHECKPOINTS = {
    "Ouro-1.4B": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "Ouro-1.4B-Thinking": "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d",
    "Ouro-2.6B": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
    "Ouro-2.6B-Thinking": "f1edd81e7ac41355db670500ceaf204e0f73af68",
}
SEED = 236
MIN_LENGTH, MAX_LENGTH = 16, 7680


def first_human_rows(stream):
    import ijson

    generator = random.Random(SEED)
    for index, row in enumerate(ijson.items(stream, "item")):
        for turn in row.get("conversations", []):
            if turn.get("from") == "human":
                value = turn.get("value")
                if isinstance(value, str) and value.strip():
                    yield generator.random(), index, row["id"], value
                break


def freeze(source, root):
    from transformers import AutoTokenizer

    tokenizers = {
        model: AutoTokenizer.from_pretrained(
            root / model, local_files_only=True, trust_remote_code=False
        )
        for model in CHECKPOINTS
    }
    with source.open("rb") as stream:
        population = nsmallest(2048, first_human_rows(stream))
    rows, seen = [], set()
    for _, index, source_id, text in population:
        if text in seen:
            continue
        seen.add(text)
        ids = {
            model: tokenizer.encode(text, add_special_tokens=False, verbose=False)
            for model, tokenizer in tokenizers.items()
        }
        if all(MIN_LENGTH <= len(sequence) <= MAX_LENGTH for sequence in ids.values()):
            rows.append({"row": index, "source_id": source_id, "token_ids": ids})
        if len(rows) == 256:
            break
    if len(rows) != 256:
        raise ValueError(f"Found only {len(rows)} eligible unique prompts")
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "file": SOURCE,
        "seed": SEED,
        "max_output": 512,
        "min_prompt": MIN_LENGTH,
        "max_prompt": MAX_LENGTH,
        "model_revisions": CHECKPOINTS,
        "requests": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=SOURCE)
    parser.add_argument("checkpoints", type=Path, help="Directory with the four named checkpoints")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = freeze(args.source, args.checkpoints)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
