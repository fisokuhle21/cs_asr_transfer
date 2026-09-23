from __future__ import annotations

import argparse
import gc
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark_asr import LOG_LEVELS, ModelSpec, configure_logging, infer_model_family, parse_model_specs
from benchmark_utils import (
    MANIFEST_OPTIONAL_COLUMNS,
    compute_audio_duration_seconds,
    get_processor_sampling_rate,
    load_audio,
    move_batch_to_device,
    read_manifest,
    select_device,
)

LOGGER = logging.getLogger("benchmark_representations")
DEFAULT_LABEL_COLUMNS = ("language", "source", "code_switched", "sentence_domain")


@dataclass(frozen=True)
class ProbeTask:
    label_column: str
    class_labels: tuple[str, ...]


class FrozenEncoder:
    def __init__(self, spec: ModelSpec, device: Any, *, trust_remote_code: bool) -> None:
        import torch
        from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, AutoProcessor

        self.spec = spec
        self.device = device
        self.torch = torch
        self.model = None
        self.processor = None
        self.model_family = "unknown"
        self.model_status = "raw_frozen_encoder"
        self.model_type = "representation"

        config = AutoConfig.from_pretrained(spec.model_id, trust_remote_code=trust_remote_code)
        self.model_family = infer_model_family(config)
        architectures = tuple(getattr(config, "architectures", []) or ())
        is_whisper = getattr(config, "model_type", None) == "whisper" or any(
            "Whisper" in architecture for architecture in architectures
        )
        if is_whisper:
            raise ValueError(
                f"{spec.model_id} is a Whisper seq2seq checkpoint. Use benchmark_asr.py for ASR-ready models."
            )

        processor_start = time.perf_counter()
        LOGGER.info("[%s] Loading processor from %s", spec.label, spec.model_id)
        try:
            self.processor = AutoProcessor.from_pretrained(
                spec.model_id,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:
            LOGGER.info(
                "[%s] AutoProcessor load failed (%s). Falling back to AutoFeatureExtractor for a tokenizer-free raw encoder.",
                spec.label,
                exc,
            )
            self.processor = AutoFeatureExtractor.from_pretrained(
                spec.model_id,
                trust_remote_code=trust_remote_code,
            )
        LOGGER.info("[%s] Processor ready in %.2fs", spec.label, time.perf_counter() - processor_start)

        model_start = time.perf_counter()
        LOGGER.info("[%s] Loading frozen encoder weights from %s", spec.label, spec.model_id)
        self.model = AutoModel.from_pretrained(
            spec.model_id,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        self.model.to(device)
        self.model.eval()
        LOGGER.info("[%s] Model ready on %s in %.2fs", spec.label, device, time.perf_counter() - model_start)

    @property
    def sampling_rate(self) -> int:
        if self.processor is None:
            raise RuntimeError("Processor has not been initialized.")
        return get_processor_sampling_rate(self.processor)

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
        if self.device.type == "mps" and hasattr(self.torch.mps, "empty_cache"):
            self.torch.mps.empty_cache()

    def build_hidden_attention_mask(self, model_inputs: dict[str, Any], hidden_state: Any) -> Any:
        attention_mask = model_inputs.get("attention_mask")
        batch_size, hidden_length = hidden_state.shape[:2]
        if attention_mask is None:
            return self.torch.ones(
                (batch_size, hidden_length),
                dtype=hidden_state.dtype,
                device=hidden_state.device,
            )

        if attention_mask.shape[-1] == hidden_length:
            return attention_mask.to(device=hidden_state.device, dtype=hidden_state.dtype)

        mask_fn = getattr(self.model, "_get_feature_vector_attention_mask", None)
        if callable(mask_fn):
            hidden_mask = mask_fn(hidden_length, attention_mask)
            return hidden_mask.to(device=hidden_state.device, dtype=hidden_state.dtype)

        return self.torch.ones(
            (batch_size, hidden_length),
            dtype=hidden_state.dtype,
            device=hidden_state.device,
        )

    def extract_embeddings(self, audio_arrays: list[Any], sampling_rate: int) -> np.ndarray:
        import numpy as np

        if self.processor is None or self.model is None:
            raise RuntimeError("Encoder has not been initialized.")
        if not audio_arrays:
            return np.empty((0, 0), dtype=np.float32)

        inputs = self.processor(
            audio_arrays,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        model_inputs = move_batch_to_device(dict(inputs), self.device)
        with self.torch.inference_mode():
            outputs = self.model(**model_inputs)

        hidden_state = getattr(outputs, "last_hidden_state", None)
        if hidden_state is None and isinstance(outputs, tuple) and outputs:
            hidden_state = outputs[0]
        if hidden_state is None:
            raise ValueError(
                f"{self.spec.model_id} did not return a last hidden state. "
                "Use a raw encoder checkpoint that exposes frame embeddings."
            )

        hidden_mask = self.build_hidden_attention_mask(model_inputs, hidden_state)
        frame_counts = hidden_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        pooled = (hidden_state * hidden_mask.unsqueeze(-1)).sum(dim=1) / frame_counts
        pooled_array = pooled.detach().cpu().float().numpy()
        if pooled_array.ndim != 2 or pooled_array.shape[0] != len(audio_arrays):
            raise ValueError(f"Expected {len(audio_arrays)} pooled embeddings, got shape {pooled_array.shape}")
        return pooled_array

    def extract_embedding(self, audio_array: Any, sampling_rate: int) -> np.ndarray:
        pooled = self.extract_embeddings([audio_array], sampling_rate)
        if pooled.ndim != 2 or pooled.shape[0] != 1:
            raise ValueError(f"Expected a single pooled embedding, got shape {pooled.shape}")
        return pooled[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark frozen speech encoder representations with linear metadata probes."
    )
    parser.add_argument("--train-manifest", required=True, help="Training TSV manifest for fitting probes.")
    parser.add_argument("--test-manifest", required=True, help="Held-out TSV manifest for reporting probe metrics.")
    parser.add_argument(
        "--dev-manifest",
        default=None,
        help="Optional validation TSV manifest. Loaded for completeness but not used for final metrics.",
    )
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
        help="Metadata label to probe. Repeat to benchmark multiple columns. Defaults to language/source/sentence_domain.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit applied to each split.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of utterances to encode per model forward pass.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where representation benchmark outputs will be written.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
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


def load_manifest(
    manifest_path: str,
    *,
    audio_root: str | None,
    limit: int | None,
) -> Any:
    frame = read_manifest(manifest_path, audio_root=audio_root, text_column=None)
    if limit is not None:
        frame = frame.head(limit).copy()
    return frame


def normalize_label_value(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if value != value:
            return None
    except Exception:
        pass
    text = str(value).strip()
    return text or None


def discover_probe_tasks(
    train_df: Any,
    test_df: Any,
    requested_columns: list[str],
) -> tuple[list[ProbeTask], list[dict[str, Any]]]:
    tasks: list[ProbeTask] = []
    skipped: list[dict[str, Any]] = []

    for column in requested_columns:
        if column not in train_df.columns or column not in test_df.columns:
            skipped.append({"label_column": column, "reason": "missing_from_manifest"})
            continue

        train_labels = [normalize_label_value(value) for value in train_df[column].tolist()]
        test_labels = [normalize_label_value(value) for value in test_df[column].tolist()]
        train_classes = sorted({value for value in train_labels if value is not None})
        test_classes = {value for value in test_labels if value is not None}

        if len(train_classes) < 2:
            skipped.append({"label_column": column, "reason": "fewer_than_two_train_classes"})
            continue
        if not test_classes:
            skipped.append({"label_column": column, "reason": "no_test_labels"})
            continue
        if len(test_classes) < 2:
            skipped.append({"label_column": column, "reason": "fewer_than_two_test_classes"})
            continue

        tasks.append(ProbeTask(label_column=column, class_labels=tuple(train_classes)))

    return tasks, skipped


def encode_dataset(
    encoder: FrozenEncoder,
    dataframe: Any,
    *,
    split_name: str,
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    rows = dataframe.to_dict(orient="records")
    results: list[dict[str, Any]] = []
    LOGGER.info(
        "[%s] Encoding %d %s utterances with batch size %d",
        encoder.spec.label,
        len(rows),
        split_name,
        batch_size,
    )

    for batch_start in range(0, len(rows), batch_size):
        batch_rows = rows[batch_start:batch_start + batch_size]
        batch_result_rows: list[dict[str, Any]] = []
        loaded_items: list[dict[str, Any]] = []

        for offset, row in enumerate(batch_rows):
            row_index = batch_start + offset + 1
            audio_path = row["audio_path"]
            result_row = {
                "split": split_name,
                "model_label": encoder.spec.label,
                "model_id": encoder.spec.model_id,
                "model_type": encoder.model_type,
                "model_family": encoder.model_family,
                "model_status": encoder.model_status,
                "audio_duration_seconds": None,
                "latency_seconds": None,
                "realtime_factor": None,
                "embedding": None,
                "error": None,
            }
            for column_name in ("audio_path", "client_id", *MANIFEST_OPTIONAL_COLUMNS):
                if column_name in row:
                    result_row[column_name] = row[column_name]
            batch_result_rows.append(result_row)

            try:
                audio_array, sampling_rate = load_audio(
                    audio_path,
                    target_sampling_rate=encoder.sampling_rate,
                )
                audio_duration = compute_audio_duration_seconds(audio_array, sampling_rate)
                result_row["audio_duration_seconds"] = audio_duration
                loaded_items.append(
                    {
                        "row_index": row_index,
                        "result_row": result_row,
                        "audio_array": audio_array,
                        "sampling_rate": sampling_rate,
                        "audio_duration": audio_duration,
                    }
                )
            except Exception as exc:
                result_row["error"] = str(exc)
                LOGGER.error(
                    "[%s] [%d/%d] Failed loading %s: %s",
                    encoder.spec.label,
                    row_index,
                    len(rows),
                    audio_path,
                    exc,
                )
                LOGGER.debug("Audio loading failure", exc_info=True)

        if loaded_items:
            try:
                sampling_rates = {item["sampling_rate"] for item in loaded_items}
                if len(sampling_rates) != 1:
                    raise ValueError(f"Expected one sampling rate per batch, got {sorted(sampling_rates)}")

                start_time = time.perf_counter()
                embeddings = encoder.extract_embeddings(
                    [item["audio_array"] for item in loaded_items],
                    loaded_items[0]["sampling_rate"],
                )
                batch_latency_seconds = time.perf_counter() - start_time
                if embeddings.shape[0] != len(loaded_items):
                    raise ValueError(
                        f"Expected {len(loaded_items)} embeddings, got shape {embeddings.shape}"
                    )

                per_item_latency = batch_latency_seconds / len(loaded_items)
                for item, embedding in zip(loaded_items, embeddings):
                    audio_duration = item["audio_duration"]
                    item["result_row"].update(
                        {
                            "latency_seconds": per_item_latency,
                            "realtime_factor": (
                                per_item_latency / audio_duration
                                if audio_duration
                                else float("nan")
                            ),
                            "embedding": embedding,
                        }
                    )
            except Exception as exc:
                error_message = str(exc)
                LOGGER.error(
                    "[%s] [%d-%d/%d] Failed representation batch: %s",
                    encoder.spec.label,
                    loaded_items[0]["row_index"],
                    loaded_items[-1]["row_index"],
                    len(rows),
                    exc,
                )
                LOGGER.debug("Representation batch failure", exc_info=True)
                for item in loaded_items:
                    item["result_row"]["error"] = error_message

        results.extend(batch_result_rows)

    return results


def prepare_probe_arrays(
    encoded_rows: list[dict[str, Any]],
    *,
    label_column: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    import numpy as np

    embeddings: list[np.ndarray] = []
    labels: list[str] = []
    usable_rows: list[dict[str, Any]] = []
    for row in encoded_rows:
        if row["error"] is not None or row["embedding"] is None:
            continue
        label = normalize_label_value(row.get(label_column))
        if label is None:
            continue
        embeddings.append(np.asarray(row["embedding"], dtype=np.float32))
        labels.append(label)
        usable_rows.append(row)

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=object), usable_rows

    return np.stack(embeddings), np.asarray(labels, dtype=object), usable_rows


def run_probe(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    task: ProbeTask,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x_train, y_train, _ = prepare_probe_arrays(train_rows, label_column=task.label_column)
    x_test, y_test, usable_test_rows = prepare_probe_arrays(test_rows, label_column=task.label_column)

    if x_train.size == 0 or x_test.size == 0:
        return (
            {
                "label_column": task.label_column,
                "success": False,
                "reason": "no_usable_embeddings_or_labels",
            },
            [],
        )

    train_classes = sorted(set(y_train.tolist()))
    if len(train_classes) < 2:
        return (
            {
                "label_column": task.label_column,
                "success": False,
                "reason": "fewer_than_two_train_classes_after_filtering",
            },
            [],
        )
    test_classes = sorted(set(y_test.tolist()))
    if len(test_classes) < 2:
        return (
            {
                "label_column": task.label_column,
                "success": False,
                "reason": "fewer_than_two_test_classes_after_filtering",
            },
            [],
        )

    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    multi_class="auto",
                ),
            ),
        ]
    )
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)

    summary = {
        "label_column": task.label_column,
        "success": True,
        "train_rows_used": int(x_train.shape[0]),
        "test_rows_used": int(x_test.shape[0]),
        "class_count": int(len(train_classes)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
    }
    prediction_rows = []
    for row, gold_label, predicted_label in zip(usable_test_rows, y_test.tolist(), predictions.tolist()):
        prediction_rows.append(
            {
                "label_column": task.label_column,
                "audio_path": row.get("audio_path"),
                "client_id": row.get("client_id"),
                "true_label": gold_label,
                "predicted_label": predicted_label,
                "correct": gold_label == predicted_label,
            }
        )
    return summary, prediction_rows


def main() -> None:
    args = parse_args()
    import json
    import numpy as np
    import pandas as pd

    configure_logging(args)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    device = select_device(args.device)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_columns = args.label_column or list(DEFAULT_LABEL_COLUMNS)
    train_df = load_manifest(args.train_manifest, audio_root=args.audio_root, limit=args.limit)
    test_df = load_manifest(args.test_manifest, audio_root=args.audio_root, limit=args.limit)
    dev_df = None
    if args.dev_manifest:
        dev_df = load_manifest(args.dev_manifest, audio_root=args.audio_root, limit=args.limit)

    tasks, skipped_tasks = discover_probe_tasks(train_df, test_df, requested_columns)
    LOGGER.info(
        "Loaded train=%d test=%d dev=%d rows; eligible probe tasks: %s",
        len(train_df),
        len(test_df),
        len(dev_df) if dev_df is not None else 0,
        ", ".join(task.label_column for task in tasks) if tasks else "none",
    )

    model_specs = parse_model_specs(args.model)
    all_encoded_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []
    all_prediction_rows: list[dict[str, Any]] = []

    for spec in model_specs:
        encoder = FrozenEncoder(spec, device, trust_remote_code=args.trust_remote_code)
        try:
            encoded_train = encode_dataset(
                encoder,
                train_df,
                split_name="train",
                batch_size=args.batch_size,
            )
            encoded_test = encode_dataset(
                encoder,
                test_df,
                split_name="test",
                batch_size=args.batch_size,
            )
        finally:
            encoder.unload()

        all_encoded_rows.extend(encoded_train)
        all_encoded_rows.extend(encoded_test)

        successful_rows = [row for row in encoded_train + encoded_test if row["error"] is None]
        total_audio_seconds = float(
            sum(row["audio_duration_seconds"] for row in successful_rows if row["audio_duration_seconds"] is not None)
        )
        total_latency_seconds = float(
            sum(row["latency_seconds"] for row in successful_rows if row["latency_seconds"] is not None)
        )
        throughput_row = {
            "model_label": spec.label,
            "model_id": spec.model_id,
            "model_type": encoder.model_type,
            "model_family": encoder.model_family,
            "model_status": encoder.model_status,
            "label_column": "__embedding_throughput__",
            "success": True,
            "train_rows_used": int(sum(1 for row in encoded_train if row["error"] is None)),
            "test_rows_used": int(sum(1 for row in encoded_test if row["error"] is None)),
            "class_count": 0,
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "mean_latency_seconds": float(
                np.mean([row["latency_seconds"] for row in successful_rows if row["latency_seconds"] is not None])
            ) if successful_rows else float("nan"),
            "total_audio_seconds": total_audio_seconds,
            "total_latency_seconds": total_latency_seconds,
            "aggregate_realtime_factor": (
                total_latency_seconds / total_audio_seconds if total_audio_seconds else float("nan")
            ),
            "failure_count": int(sum(1 for row in encoded_train + encoded_test if row["error"] is not None)),
        }
        all_summary_rows.append(throughput_row)

        for task in tasks:
            summary, prediction_rows = run_probe(encoded_train, encoded_test, task=task)
            summary_row = {
                "model_label": spec.label,
                "model_id": spec.model_id,
                "model_type": encoder.model_type,
                "model_family": encoder.model_family,
                "model_status": encoder.model_status,
                "mean_latency_seconds": throughput_row["mean_latency_seconds"],
                "total_audio_seconds": total_audio_seconds,
                "total_latency_seconds": total_latency_seconds,
                "aggregate_realtime_factor": throughput_row["aggregate_realtime_factor"],
                "failure_count": throughput_row["failure_count"],
            }
            summary_row.update(summary)
            all_summary_rows.append(summary_row)
            for prediction_row in prediction_rows:
                prediction_row.update(
                    {
                        "model_label": spec.label,
                        "model_id": spec.model_id,
                        "model_family": encoder.model_family,
                        "model_status": encoder.model_status,
                    }
                )
                all_prediction_rows.append(prediction_row)

    summary_df = pd.DataFrame(all_summary_rows)
    predictions_df = pd.DataFrame(all_prediction_rows)
    encoded_df = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "embedding"}
            for row in all_encoded_rows
        ]
    )

    summary_path = output_dir / "summary.tsv"
    predictions_path = output_dir / "probe_predictions.tsv"
    encodings_path = output_dir / "encodings.tsv"
    tasks_path = output_dir / "probe_tasks.json"

    summary_df.to_csv(summary_path, sep="\t", index=False)
    predictions_df.to_csv(predictions_path, sep="\t", index=False)
    encoded_df.to_csv(encodings_path, sep="\t", index=False)
    tasks_path.write_text(
        json.dumps(
            {
                "requested_label_columns": requested_columns,
                "eligible_tasks": [task.label_column for task in tasks],
                "skipped_tasks": skipped_tasks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    LOGGER.info("Wrote summary to %s", summary_path)
    LOGGER.info("Wrote probe predictions to %s", predictions_path)
    LOGGER.info("Wrote encoding log to %s", encodings_path)
    LOGGER.info("Wrote probe task metadata to %s", tasks_path)

    if summary_df.empty:
        print("No representation benchmark results were generated.")
    else:
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
