from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split a TSV manifest into train/validation/test sets while keeping "
            "client_id unique across splits and approximately balancing metadata."
        )
    )
    parser.add_argument("--input", required=True, help="Input TSV manifest.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where train/dev/test TSV files and split summary will be written.",
    )
    parser.add_argument(
        "--client-column",
        default="client_id",
        help="Grouping column that must remain unique across splits.",
    )
    parser.add_argument(
        "--stratify-columns",
        nargs="+",
        default=["sentence_domain", "language", "code_switched", "source"],
        help="Columns used to balance the split distributions.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Target train ratio.",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.1,
        help="Target validation ratio.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Target test ratio.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic tie-breaking.",
    )
    parser.add_argument(
        "--train-name",
        default="train.tsv",
        help="Output filename for the training split.",
    )
    parser.add_argument(
        "--dev-name",
        default="dev.tsv",
        help="Output filename for the validation split.",
    )
    parser.add_argument(
        "--test-name",
        default="test.tsv",
        help="Output filename for the test split.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> list[tuple[str, float]]:
    split_specs = [
        ("train", args.train_ratio),
        ("dev", args.dev_ratio),
        ("test", args.test_ratio),
    ]
    total = sum(weight for _, weight in split_specs)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total:.6f}"
        )
    return split_specs


def normalize_value(value: Any) -> str:
    if pd.isna(value):
        return "__missing__"
    return str(value)


def build_stratum_key(row: pd.Series, columns: list[str]) -> str:
    return "||".join(f"{column}={normalize_value(row[column])}" for column in columns)


def build_client_records(
    dataframe: pd.DataFrame,
    *,
    client_column: str,
    stratify_columns: list[str],
) -> list[dict[str, Any]]:
    working_df = dataframe.copy()
    working_df["_stratum_key"] = working_df.apply(
        lambda row: build_stratum_key(row, stratify_columns),
        axis=1,
    )

    client_records: list[dict[str, Any]] = []
    for client_id, client_df in working_df.groupby(client_column, sort=False):
        stratum_counts = Counter(client_df["_stratum_key"])
        rarity_score = sum(1.0 / count for count in stratum_counts.values())
        client_records.append(
            {
                "client_id": client_id,
                "rows": int(len(client_df)),
                "stratum_counts": stratum_counts,
                "rarity_score": rarity_score,
            }
        )
    return client_records


def make_targets(
    dataframe: pd.DataFrame,
    *,
    split_specs: list[tuple[str, float]],
    stratify_columns: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    total_rows = float(len(dataframe))
    target_rows = {split_name: total_rows * weight for split_name, weight in split_specs}

    working_df = dataframe.copy()
    working_df["_stratum_key"] = working_df.apply(
        lambda row: build_stratum_key(row, stratify_columns),
        axis=1,
    )
    overall_strata = Counter(working_df["_stratum_key"])

    target_strata = {
        split_name: {
            stratum_key: count * weight
            for stratum_key, count in overall_strata.items()
        }
        for split_name, weight in split_specs
    }
    return target_rows, target_strata


def assign_clients(
    client_records: list[dict[str, Any]],
    *,
    split_specs: list[tuple[str, float]],
    target_rows: dict[str, float],
    target_strata: dict[str, dict[str, float]],
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    assignments: dict[str, str] = {}

    current_rows = {split_name: 0 for split_name, _ in split_specs}
    current_strata = {split_name: Counter() for split_name, _ in split_specs}

    # Assign rare and large speakers first; break ties deterministically with a seed.
    client_records = sorted(
        client_records,
        key=lambda item: (-item["rarity_score"], -item["rows"], str(item["client_id"])),
    )
    rng.shuffle(client_records)
    client_records = sorted(
        client_records,
        key=lambda item: (-item["rarity_score"], -item["rows"], str(item["client_id"])),
    )

    for client in client_records:
        best_split = None
        best_cost = None

        for split_name, _ in split_specs:
            row_cost_before = abs(current_rows[split_name] - target_rows[split_name])
            row_cost_after = abs(
                (current_rows[split_name] + client["rows"]) - target_rows[split_name]
            )
            row_delta = row_cost_after - row_cost_before

            stratum_delta = 0.0
            for stratum_key, count in client["stratum_counts"].items():
                before = abs(current_strata[split_name][stratum_key] - target_strata[split_name][stratum_key])
                after = abs(
                    (current_strata[split_name][stratum_key] + count)
                    - target_strata[split_name][stratum_key]
                )
                stratum_delta += after - before

            # Weight metadata balance more than raw row counts.
            cost = (3.0 * stratum_delta) + row_delta

            # Slight penalty once a split exceeds its target rows to avoid crowding one split.
            overflow = max(0, current_rows[split_name] + client["rows"] - target_rows[split_name])
            cost += 0.25 * overflow

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_split = split_name

        assert best_split is not None
        assignments[str(client["client_id"])] = best_split
        current_rows[best_split] += client["rows"]
        current_strata[best_split].update(client["stratum_counts"])

    return assignments


def verify_unique_clients(
    split_frames: dict[str, pd.DataFrame],
    *,
    client_column: str,
) -> None:
    seen: dict[str, str] = {}
    for split_name, frame in split_frames.items():
        for client_id in frame[client_column].astype(str).unique():
            if client_id in seen:
                raise ValueError(
                    f"client_id '{client_id}' appears in both {seen[client_id]} and {split_name}"
                )
            seen[client_id] = split_name


def summarize_splits(
    split_frames: dict[str, pd.DataFrame],
    *,
    client_column: str,
    stratify_columns: list[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split_name, frame in split_frames.items():
        split_summary: dict[str, Any] = {
            "rows": int(len(frame)),
            "unique_clients": int(frame[client_column].nunique()),
        }
        for column in stratify_columns:
            counts = frame[column].fillna("__missing__").astype(str).value_counts().to_dict()
            split_summary[f"{column}_counts"] = counts
        summary[split_name] = split_summary
    return summary


def main() -> None:
    args = parse_args()
    split_specs = validate_args(args)

    src = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(src, sep="\t")
    required_columns = [args.client_column, *args.stratify_columns]
    missing = [column for column in required_columns if column not in dataframe.columns]
    if missing:
        missing_columns = ", ".join(missing)
        raise ValueError(f"Missing required columns: {missing_columns}")

    dataframe = dataframe.copy()
    dataframe[args.client_column] = dataframe[args.client_column].astype(str)

    client_records = build_client_records(
        dataframe,
        client_column=args.client_column,
        stratify_columns=args.stratify_columns,
    )
    target_rows, target_strata = make_targets(
        dataframe,
        split_specs=split_specs,
        stratify_columns=args.stratify_columns,
    )
    assignments = assign_clients(
        client_records,
        split_specs=split_specs,
        target_rows=target_rows,
        target_strata=target_strata,
        seed=args.seed,
    )

    dataframe["_split"] = dataframe[args.client_column].map(assignments)
    split_frames = {
        split_name: dataframe[dataframe["_split"] == split_name].drop(columns=["_split"]).copy()
        for split_name, _ in split_specs
    }
    verify_unique_clients(split_frames, client_column=args.client_column)

    output_paths = {
        "train": output_dir / args.train_name,
        "dev": output_dir / args.dev_name,
        "test": output_dir / args.test_name,
    }
    for split_name, frame in split_frames.items():
        frame.to_csv(output_paths[split_name], sep="\t", index=False)

    summary = summarize_splits(
        split_frames,
        client_column=args.client_column,
        stratify_columns=args.stratify_columns,
    )
    summary["input_manifest"] = str(src)
    summary["seed"] = args.seed
    summary["ratios"] = {
        "train": args.train_ratio,
        "dev": args.dev_ratio,
        "test": args.test_ratio,
    }

    summary_path = output_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote train split to {output_paths['train']}")
    print(f"Wrote dev split to {output_paths['dev']}")
    print(f"Wrote test split to {output_paths['test']}")
    print(f"Wrote summary to {summary_path}")
    for split_name in ("train", "dev", "test"):
        split_info = summary[split_name]
        print(
            f"{split_name}: rows={split_info['rows']}, unique_clients={split_info['unique_clients']}"
        )


if __name__ == "__main__":
    main()
