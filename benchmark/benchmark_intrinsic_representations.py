from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from benchmark_asr import LOG_LEVELS, configure_logging, parse_model_specs
from benchmark_representations import (
    DEFAULT_LABEL_COLUMNS,
    FrozenEncoder,
    encode_dataset,
    load_manifest,
    prepare_probe_arrays,
)

LOGGER = logging.getLogger("benchmark_intrinsic_representations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark frozen speech encoder representations with intrinsic no-training metrics."
    )
    parser.add_argument("--manifest", required=True, help="TSV manifest used for embedding extraction and scoring.")
    parser.add_argument(
        "--audio-root",
        default=None,
        help="Optional base directory used to resolve relative audio paths.",
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec in the form label=hf_repo_id. Repeat for each model.",
    )
    parser.add_argument(
        "--label-column",
        action="append",
        default=None,
        help="Metadata label to score. Repeat to benchmark multiple columns. Defaults to language/source/sentence_domain.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where benchmark outputs will be written.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
    )
    parser.add_argument(
        "--knn-k",
        action="append",
        type=int,
        default=None,
        help="Nearest-neighbor purity k. Repeat for multiple values. Defaults to 1 and 5.",
    )
    parser.add_argument(
        "--pair-sample-size",
        type=int,
        default=20000,
        help="Maximum sampled same-label pairs and different-label pairs used for cosine gap estimates.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for pair sampling.",
    )
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default="info",
        help="Script log level.",
    )
    parser.add_argument(
        "--hf-log-level",
        choices=LOG_LEVELS,
        default="warning",
        help="Log level forwarded to Hugging Face libraries.",
    )
    parser.add_argument(
        "--debug-startup",
        action="store_true",
        help="Enable verbose startup tracing and Hugging Face debug logging.",
    )
    return parser.parse_args()


def discover_intrinsic_tasks(
    dataframe: Any,
    requested_columns: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    tasks: list[str] = []
    skipped: list[dict[str, Any]] = []

    for column in requested_columns:
        if column not in dataframe.columns:
            skipped.append({"label_column": column, "reason": "missing_from_manifest"})
            continue

        labels = [str(value).strip() for value in dataframe[column].dropna().tolist() if str(value).strip()]
        classes = sorted(set(labels))
        if len(classes) < 2:
            skipped.append({"label_column": column, "reason": "fewer_than_two_classes"})
            continue

        tasks.append(column)

    return tasks, skipped


def l2_normalize_rows(embeddings: Any) -> Any:
    import numpy as np

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return embeddings / norms


def sample_same_label_cosines(
    embeddings: Any,
    labels: Any,
    *,
    target_count: int,
    seed: int,
) -> Any:
    import numpy as np

    unique_labels = sorted(set(labels.tolist()))
    grouped_indices = [np.where(labels == label)[0] for label in unique_labels]
    eligible = [indices for indices in grouped_indices if len(indices) >= 2]
    if not eligible or target_count <= 0:
        return np.empty((0,), dtype=np.float32)

    weights = np.asarray([len(indices) * (len(indices) - 1) / 2 for indices in eligible], dtype=np.float64)
    probabilities = weights / weights.sum()
    rng = np.random.default_rng(seed)
    samples: list[float] = []

    for _ in range(target_count):
        chosen_group = eligible[int(rng.choice(len(eligible), p=probabilities))]
        pair = rng.choice(chosen_group, size=2, replace=False)
        samples.append(float(embeddings[pair[0]] @ embeddings[pair[1]]))

    return np.asarray(samples, dtype=np.float32)


def sample_different_label_cosines(
    embeddings: Any,
    labels: Any,
    *,
    target_count: int,
    seed: int,
) -> Any:
    import numpy as np

    if len(set(labels.tolist())) < 2 or target_count <= 0:
        return np.empty((0,), dtype=np.float32)

    rng = np.random.default_rng(seed)
    samples: list[float] = []
    attempts = 0
    max_attempts = max(1000, target_count * 20)

    while len(samples) < target_count and attempts < max_attempts:
        pair = rng.choice(len(labels), size=2, replace=False)
        attempts += 1
        if labels[pair[0]] == labels[pair[1]]:
            continue
        samples.append(float(embeddings[pair[0]] @ embeddings[pair[1]]))

    return np.asarray(samples, dtype=np.float32)


def compute_knn_purity(
    embeddings: Any,
    labels: Any,
    *,
    ks: list[int],
) -> dict[str, float]:
    import numpy as np
    from sklearn.neighbors import NearestNeighbors

    results: dict[str, float] = {}
    if len(labels) <= 1:
        for k in ks:
            results[f"nn_purity_at_{k}"] = float("nan")
        return results

    max_k = min(max(ks), len(labels) - 1)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=max_k + 1)
    neighbors.fit(embeddings)
    neighbor_indices = neighbors.kneighbors(return_distance=False)

    for requested_k in ks:
        effective_k = min(requested_k, len(labels) - 1)
        if effective_k < 1:
            results[f"nn_purity_at_{requested_k}"] = float("nan")
            continue

        purities: list[float] = []
        for row_index, indices in enumerate(neighbor_indices):
            filtered_indices = [index for index in indices.tolist() if index != row_index][:effective_k]
            if len(filtered_indices) < effective_k:
                continue
            purities.append(
                float(np.mean(labels[filtered_indices] == labels[row_index]))
            )

        results[f"nn_purity_at_{requested_k}"] = float(np.mean(purities)) if purities else float("nan")

    return results


def compute_intrinsic_metrics(
    encoded_rows: list[dict[str, Any]],
    *,
    label_column: str,
    ks: list[int],
    pair_sample_size: int,
    seed: int,
) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    embeddings, labels, _ = prepare_probe_arrays(encoded_rows, label_column=label_column)
    if embeddings.size == 0:
        return {
            "label_column": label_column,
            "success": False,
            "reason": "no_usable_embeddings_or_labels",
        }

    unique_labels = sorted(set(labels.tolist()))
    if len(unique_labels) < 2:
        return {
            "label_column": label_column,
            "success": False,
            "reason": "fewer_than_two_classes_after_filtering",
        }

    class_counts = {label: int((labels == label).sum()) for label in unique_labels}
    normalized_embeddings = l2_normalize_rows(embeddings.astype(np.float32))

    same_label_cosines = sample_same_label_cosines(
        normalized_embeddings,
        labels,
        target_count=pair_sample_size,
        seed=seed,
    )
    different_label_cosines = sample_different_label_cosines(
        normalized_embeddings,
        labels,
        target_count=pair_sample_size,
        seed=seed + 1,
    )

    metrics: dict[str, Any] = {
        "label_column": label_column,
        "success": True,
        "rows_used": int(normalized_embeddings.shape[0]),
        "class_count": int(len(unique_labels)),
        "min_class_count": int(min(class_counts.values())),
        "max_class_count": int(max(class_counts.values())),
        "same_pair_count": int(same_label_cosines.shape[0]),
        "different_pair_count": int(different_label_cosines.shape[0]),
        "cosine_same_mean": float(np.mean(same_label_cosines)) if same_label_cosines.size else float("nan"),
        "cosine_different_mean": float(np.mean(different_label_cosines)) if different_label_cosines.size else float("nan"),
    }
    same_mean = metrics["cosine_same_mean"]
    different_mean = metrics["cosine_different_mean"]
    metrics["cosine_gap"] = (
        float(same_mean - different_mean)
        if same_mean == same_mean and different_mean == different_mean
        else float("nan")
    )
    metrics.update(compute_knn_purity(normalized_embeddings, labels, ks=ks))

    try:
        metrics["silhouette_cosine"] = float(
            silhouette_score(normalized_embeddings, labels, metric="cosine")
        )
    except Exception:
        metrics["silhouette_cosine"] = float("nan")

    try:
        metrics["davies_bouldin"] = float(davies_bouldin_score(normalized_embeddings, labels))
    except Exception:
        metrics["davies_bouldin"] = float("nan")

    try:
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(normalized_embeddings, labels))
    except Exception:
        metrics["calinski_harabasz"] = float("nan")

    return metrics


def build_throughput_row(
    encoded_rows: list[dict[str, Any]],
    *,
    model_label: str,
    model_id: str,
    model_type: str,
    model_family: str,
    model_status: str,
) -> dict[str, Any]:
    import numpy as np

    successful_rows = [row for row in encoded_rows if row["error"] is None]
    total_audio_seconds = float(
        sum(row["audio_duration_seconds"] for row in successful_rows if row["audio_duration_seconds"] is not None)
    )
    total_latency_seconds = float(
        sum(row["latency_seconds"] for row in successful_rows if row["latency_seconds"] is not None)
    )

    return {
        "model_label": model_label,
        "model_id": model_id,
        "model_type": model_type,
        "model_family": model_family,
        "model_status": model_status,
        "label_column": "__embedding_throughput__",
        "success": True,
        "rows_used": int(len(successful_rows)),
        "class_count": 0,
        "min_class_count": 0,
        "max_class_count": 0,
        "same_pair_count": 0,
        "different_pair_count": 0,
        "cosine_same_mean": float("nan"),
        "cosine_different_mean": float("nan"),
        "cosine_gap": float("nan"),
        "silhouette_cosine": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
        "mean_latency_seconds": float(
            np.mean([row["latency_seconds"] for row in successful_rows if row["latency_seconds"] is not None])
        ) if successful_rows else float("nan"),
        "total_audio_seconds": total_audio_seconds,
        "total_latency_seconds": total_latency_seconds,
        "aggregate_realtime_factor": (
            total_latency_seconds / total_audio_seconds if total_audio_seconds else float("nan")
        ),
        "failure_count": int(sum(1 for row in encoded_rows if row["error"] is not None)),
    }


def main() -> None:
    args = parse_args()
    import json
    import pandas as pd

    from benchmark_utils import select_device

    configure_logging(args)

    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_columns = args.label_column or list(DEFAULT_LABEL_COLUMNS)
    knn_ks = sorted({k for k in (args.knn_k or [1, 5]) if k > 0})
    if not knn_ks:
        raise ValueError("At least one positive --knn-k value is required.")

    manifest_df = load_manifest(args.manifest, audio_root=args.audio_root, limit=args.limit)
    tasks, skipped_tasks = discover_intrinsic_tasks(manifest_df, requested_columns)
    LOGGER.info(
        "Loaded %d rows; eligible intrinsic tasks: %s",
        len(manifest_df),
        ", ".join(tasks) if tasks else "none",
    )

    summary_rows: list[dict[str, Any]] = []
    encoded_rows: list[dict[str, Any]] = []
    model_specs = parse_model_specs(args.model)

    for spec in model_specs:
        encoder = FrozenEncoder(spec, device, trust_remote_code=args.trust_remote_code)
        try:
            encoded_manifest_rows = encode_dataset(encoder, manifest_df, split_name="manifest")
        finally:
            encoder.unload()

        encoded_rows.extend(encoded_manifest_rows)
        throughput_row = build_throughput_row(
            encoded_manifest_rows,
            model_label=spec.label,
            model_id=spec.model_id,
            model_type=encoder.model_type,
            model_family=encoder.model_family,
            model_status=encoder.model_status,
        )
        summary_rows.append(throughput_row)

        for label_column in tasks:
            summary = compute_intrinsic_metrics(
                encoded_manifest_rows,
                label_column=label_column,
                ks=knn_ks,
                pair_sample_size=args.pair_sample_size,
                seed=args.seed,
            )
            summary_row = {
                "model_label": spec.label,
                "model_id": spec.model_id,
                "model_type": encoder.model_type,
                "model_family": encoder.model_family,
                "model_status": encoder.model_status,
                "mean_latency_seconds": throughput_row["mean_latency_seconds"],
                "total_audio_seconds": throughput_row["total_audio_seconds"],
                "total_latency_seconds": throughput_row["total_latency_seconds"],
                "aggregate_realtime_factor": throughput_row["aggregate_realtime_factor"],
                "failure_count": throughput_row["failure_count"],
            }
            summary_row.update(summary)
            summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    encoded_df = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "embedding"}
            for row in encoded_rows
        ]
    )

    summary_path = output_dir / "summary.tsv"
    encodings_path = output_dir / "encodings.tsv"
    tasks_path = output_dir / "intrinsic_tasks.json"

    summary_df.to_csv(summary_path, sep="\t", index=False)
    encoded_df.to_csv(encodings_path, sep="\t", index=False)
    tasks_path.write_text(
        json.dumps(
            {
                "requested_label_columns": requested_columns,
                "eligible_tasks": tasks,
                "skipped_tasks": skipped_tasks,
                "knn_k": knn_ks,
                "pair_sample_size": args.pair_sample_size,
                "seed": args.seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    LOGGER.info("Wrote summary to %s", summary_path)
    LOGGER.info("Wrote encoding log to %s", encodings_path)
    LOGGER.info("Wrote intrinsic task metadata to %s", tasks_path)

    if summary_df.empty:
        print("No intrinsic representation benchmark results were generated.")
    else:
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
