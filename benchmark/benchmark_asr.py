from __future__ import annotations

import argparse
import gc
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark_utils import (
    MANIFEST_OPTIONAL_COLUMNS,
    coerce_text,
    compute_audio_duration_seconds,
    compute_cer,
    compute_wer,
    get_processor_sampling_rate,
    load_audio,
    move_batch_to_device,
    normalize_text,
    processor_has_tokenizer,
    read_manifest,
    select_device,
)

LOGGER = logging.getLogger("benchmark_asr")
LOG_LEVELS = ("debug", "info", "warning", "error")


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model_id: str


def infer_model_family(config: Any) -> str:
    model_type = str(getattr(config, "model_type", "") or "").lower()
    architectures = tuple(getattr(config, "architectures", []) or ())
    architecture_names = " ".join(architectures).lower()

    if "whisper" in model_type or "whisper" in architecture_names:
        return "whisper"
    if "hubert" in model_type or "hubert" in architecture_names:
        return "hubert"
    if "wav2vec2" in model_type or "wav2vec2" in architecture_names or "xls" in architecture_names:
        return "wav2vec2"
    if "mamba" in model_type or "mamba" in architecture_names:
        return "mamba"
    return model_type or "unknown"


def is_ctc_architecture(config: Any) -> bool:
    architectures = tuple(getattr(config, "architectures", []) or ())
    return any("CTC" in architecture for architecture in architectures)


class BaseTranscriber:
    def __init__(self, spec: ModelSpec, device: Any, *, torch_module: Any) -> None:
        self.spec = spec
        self.device = device
        self.torch = torch_module
        self.model: Any | None = None
        self.processor: Any | None = None
        self.model_type = "unknown"
        self.model_family = "unknown"
        self.model_status = "unknown"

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
        LOGGER.debug("[%s] Released model resources", self.spec.label)

    def transcribe(self, audio_array: Any, sampling_rate: int) -> str:
        return self.transcribe_batch([audio_array], sampling_rate)[0]

    def transcribe_batch(self, audio_arrays: list[Any], sampling_rate: int) -> list[str]:
        raise NotImplementedError

    def align_inputs_to_model_dtype(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.model is None:
            return batch

        try:
            model_dtype = next(self.model.parameters()).dtype
        except StopIteration:
            return batch

        aligned: dict[str, Any] = {}
        for key, value in batch.items():
            if hasattr(value, "dtype") and hasattr(value, "is_floating_point") and value.is_floating_point():
                aligned[key] = value.to(dtype=model_dtype)
            else:
                aligned[key] = value
        return aligned


class WhisperTranscriber(BaseTranscriber):
    def __init__(
        self,
        spec: ModelSpec,
        device: Any,
        *,
        whisper_language: str | None,
        whisper_task: str,
        max_new_tokens: int,
        trust_remote_code: bool,
        lora_adapter: str | None,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        super().__init__(spec, device, torch_module=torch)
        self.whisper_language = whisper_language
        self.whisper_task = whisper_task
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = trust_remote_code
        self.model_type = "whisper"
        self.model_family = "whisper"
        self.model_status = "lora_merged_whisper" if lora_adapter else "zero_shot_seq2seq"

        processor_start = time.perf_counter()
        LOGGER.info(
            "[%s] Loading Whisper processor from %s. Hugging Face downloads may happen here.",
            spec.label,
            spec.model_id,
        )
        self.processor = AutoProcessor.from_pretrained(
            spec.model_id,
            trust_remote_code=trust_remote_code,
        )
        LOGGER.info(
            "[%s] Processor ready in %.2fs",
            spec.label,
            time.perf_counter() - processor_start,
        )

        model_start = time.perf_counter()
        LOGGER.info(
            "[%s] Loading Whisper model weights from %s. This is usually the longest startup step.",
            spec.label,
            spec.model_id,
        )
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            spec.model_id,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        if lora_adapter:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ValueError(
                    "peft is required to load LoRA adapters. Install it with `pip install peft`."
                ) from exc
            LOGGER.info(
                "[%s] Loading Whisper LoRA adapter from %s",
                spec.label,
                lora_adapter,
            )
            model = PeftModel.from_pretrained(model, lora_adapter).merge_and_unload()

        self.model = model
        self.model.to(device)
        self.model.eval()
        LOGGER.info(
            "[%s] Model ready on %s in %.2fs",
            spec.label,
            device,
            time.perf_counter() - model_start,
        )

    def generation_kwargs(self) -> dict[str, Any]:
        generation_kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if self.whisper_language or self.whisper_task:
            prompt_fn = getattr(self.processor, "get_decoder_prompt_ids", None)
            if callable(prompt_fn):
                generation_kwargs["forced_decoder_ids"] = prompt_fn(
                    language=self.whisper_language,
                    task=self.whisper_task,
                )
            else:
                if self.whisper_language:
                    generation_kwargs["language"] = self.whisper_language
                if self.whisper_task:
                    generation_kwargs["task"] = self.whisper_task
        return generation_kwargs

    def transcribe_batch(self, audio_arrays: list[Any], sampling_rate: int) -> list[str]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Whisper model has not been initialized.")
        if not audio_arrays:
            return []

        inputs = self.processor(
            audio=audio_arrays,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        model_inputs = move_batch_to_device(dict(inputs), self.device)
        model_inputs = self.align_inputs_to_model_dtype(model_inputs)

        with self.torch.inference_mode():
            generated_ids = self.model.generate(**model_inputs, **self.generation_kwargs())

        transcriptions = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )
        return [transcription.strip() for transcription in transcriptions]


class CTCTranscriber(BaseTranscriber):
    def __init__(
        self,
        spec: ModelSpec,
        device: Any,
        *,
        trust_remote_code: bool,
        lora_adapter: str | None,
    ) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        super().__init__(spec, device, torch_module=torch)
        self.model_type = "ctc"
        self.model_status = "asr_ready_ctc"

        processor_start = time.perf_counter()
        LOGGER.info(
            "[%s] Loading CTC processor from %s. Hugging Face downloads may happen here.",
            spec.label,
            spec.model_id,
        )
        self.processor = AutoProcessor.from_pretrained(
            spec.model_id,
            trust_remote_code=trust_remote_code,
        )
        LOGGER.info(
            "[%s] Processor ready in %.2fs",
            spec.label,
            time.perf_counter() - processor_start,
        )
        if not processor_has_tokenizer(self.processor):
            raise ValueError(
                f"{spec.model_id} does not include a tokenizer/processor suitable for CTC ASR. "
                "Use a fine-tuned ASR checkpoint rather than a raw backbone."
            )

        model_start = time.perf_counter()
        LOGGER.info(
            "[%s] Loading CTC model weights from %s. Hugging Face downloads may happen here.",
            spec.label,
            spec.model_id,
        )
        model = AutoModelForCTC.from_pretrained(
            spec.model_id,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        if lora_adapter:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ValueError(
                    "peft is required to load LoRA adapters. Install it with `pip install peft`."
                ) from exc
            LOGGER.info(
                "[%s] Loading LoRA adapter from %s",
                spec.label,
                lora_adapter,
            )
            model = PeftModel.from_pretrained(model, lora_adapter).merge_and_unload()

        self.model = model
        self.model.to(device)
        self.model.eval()
        LOGGER.info(
            "[%s] Model ready on %s in %.2fs",
            spec.label,
            device,
            time.perf_counter() - model_start,
        )

    def transcribe_batch(self, audio_arrays: list[Any], sampling_rate: int) -> list[str]:
        if self.processor is None or self.model is None:
            raise RuntimeError("CTC model has not been initialized.")
        if not audio_arrays:
            return []

        inputs = self.processor(
            audio=audio_arrays,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        model_inputs = move_batch_to_device(dict(inputs), self.device)
        model_inputs = self.align_inputs_to_model_dtype(model_inputs)

        with self.torch.inference_mode():
            logits = self.model(**model_inputs).logits

        predicted_ids = self.torch.argmax(logits, dim=-1)
        transcriptions = self.processor.batch_decode(predicted_ids)
        return [transcription.strip() for transcription in transcriptions]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Hugging Face ASR checkpoints on a TSV manifest."
    )
    parser.add_argument("--manifest", required=True, help="Path to a TSV manifest.")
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
        "--lora-adapter",
        action="append",
        default=None,
        help=(
            "Optional LoRA adapter in the form model_label=adapter_path. "
            "Repeat for multiple models."
        ),
    )
    parser.add_argument(
        "--reference-column",
        default="sentence",
        help="Reference transcript column in the manifest.",
    )
    parser.add_argument(
        "--audio-column",
        default="audio_path",
        help="Audio path column in the manifest.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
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
        help="Number of utterances to run through the model per inference batch.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where benchmark outputs will be written.",
    )
    parser.add_argument(
        "--group-by",
        action="append",
        default=None,
        help=(
            "Manifest metadata column to split summary by. Repeat to benchmark multiple columns. "
            "Supports built-ins: language/source/code_switched/sentence_domain."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
    )
    parser.add_argument(
        "--whisper-language",
        default=None,
        help="Optional Whisper language hint, for example 'zu' or 'zulu'.",
    )
    parser.add_argument(
        "--whisper-task",
        default="transcribe",
        choices=("transcribe", "translate"),
        help="Whisper generation task.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate for Whisper models.",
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


def configure_logging(args: argparse.Namespace) -> None:
    script_log_level = "debug" if args.debug_startup else args.log_level
    logging.basicConfig(
        level=getattr(logging, script_log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    hf_log_level = "debug" if args.debug_startup else args.hf_log_level
    os.environ["HF_HUB_VERBOSITY"] = hf_log_level
    os.environ["TRANSFORMERS_VERBOSITY"] = hf_log_level
    if args.debug_startup:
        os.environ["HF_DEBUG"] = "1"

    hf_python_level = getattr(logging, hf_log_level.upper())
    logging.getLogger("huggingface_hub").setLevel(hf_python_level)
    logging.getLogger("transformers").setLevel(hf_python_level)

    LOGGER.debug(
        "Logging configured. script=%s hf=%s HF_DEBUG=%s HF_HOME=%s HF_HUB_CACHE=%s",
        script_log_level,
        hf_log_level,
        os.environ.get("HF_DEBUG", ""),
        os.environ.get("HF_HOME", ""),
        os.environ.get("HF_HUB_CACHE", ""),
    )


def parse_model_specs(raw_specs: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for raw_spec in raw_specs:
        if "=" not in raw_spec:
            raise ValueError(
                f"Invalid model spec '{raw_spec}'. Expected the form label=hf_repo_id."
            )
        label, model_id = raw_spec.split("=", 1)
        label = label.strip()
        model_id = model_id.strip()
        if not label or not model_id:
            raise ValueError(
                f"Invalid model spec '{raw_spec}'. Both label and model id are required."
            )
        specs.append(ModelSpec(label=label, model_id=model_id))
    return specs


def parse_lora_adapters(raw_specs: list[str] | None) -> dict[str, str]:
    adapters: dict[str, str] = {}
    for raw_spec in raw_specs or []:
        if "=" not in raw_spec:
            raise ValueError(
                f"Invalid LoRA adapter spec '{raw_spec}'. Expected the form model_label=adapter_path."
            )
        label, adapter_path = raw_spec.split("=", 1)
        label = label.strip()
        adapter_path = adapter_path.strip()
        if not label or not adapter_path:
            raise ValueError(
                f"Invalid LoRA adapter spec '{raw_spec}'. Both label and adapter path are required."
            )
        adapters[label] = adapter_path
    return adapters


def load_transcriber(
    spec: ModelSpec,
    *,
    device: Any,
    whisper_language: str | None,
    whisper_task: str,
    max_new_tokens: int,
    trust_remote_code: bool,
    lora_adapter: str | None,
) -> BaseTranscriber:
    from transformers import AutoConfig

    config_start = time.perf_counter()
    LOGGER.info(
        "[%s] Loading model config from %s. Hugging Face downloads may happen here.",
        spec.label,
        spec.model_id,
    )
    config = AutoConfig.from_pretrained(spec.model_id, trust_remote_code=trust_remote_code)
    model_family = infer_model_family(config)
    LOGGER.info(
        "[%s] Config ready in %.2fs",
        spec.label,
        time.perf_counter() - config_start,
    )

    architectures = tuple(getattr(config, "architectures", []) or ())
    is_whisper = getattr(config, "model_type", None) == "whisper" or any(
        "Whisper" in architecture for architecture in architectures
    )
    is_ctc = is_ctc_architecture(config)
    LOGGER.info(
        "[%s] Detected model type: %s",
        spec.label,
        "whisper" if is_whisper else "ctc" if is_ctc else "raw_or_unsupported",
    )

    if is_whisper:
        transcriber = WhisperTranscriber(
            spec,
            device,
            whisper_language=whisper_language,
            whisper_task=whisper_task,
            max_new_tokens=max_new_tokens,
            trust_remote_code=trust_remote_code,
            lora_adapter=lora_adapter,
        )
        transcriber.model_family = model_family
        return transcriber

    if not is_ctc:
        raise ValueError(
            f"{spec.model_id} is not an ASR-ready checkpoint. "
            "Use benchmark_asr.py only with Whisper or checkpoints whose architecture includes a CTC head. "
            "For raw backbones, use benchmark_representations.py."
        )

    transcriber = CTCTranscriber(
        spec,
        device,
        trust_remote_code=trust_remote_code,
        lora_adapter=lora_adapter,
    )
    transcriber.model_family = model_family
    return transcriber


def benchmark_model(
    transcriber: BaseTranscriber,
    manifest_df: Any,
    *,
    audio_column: str,
    reference_column: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    rows = manifest_df.to_dict(orient="records")
    LOGGER.info(
        "[%s] Starting inference on %d utterances with batch size %d",
        transcriber.spec.label,
        len(rows),
        batch_size,
    )

    for batch_start in range(0, len(rows), batch_size):
        batch_rows = rows[batch_start:batch_start + batch_size]
        loaded_items: list[dict[str, Any]] = []

        for offset, row in enumerate(batch_rows):
            row_index = batch_start + offset + 1
            reference_text = coerce_text(row[reference_column])
            audio_path = row[audio_column]
            normalized_reference = normalize_text(reference_text)
            result_row: dict[str, Any] = {
                "model_label": transcriber.spec.label,
                "model_id": transcriber.spec.model_id,
                "model_type": transcriber.model_type,
                "model_family": transcriber.model_family,
                "model_status": transcriber.model_status,
                "reference_text": reference_text,
                "normalized_reference_text": normalized_reference,
                "hypothesis_text": None,
                "normalized_hypothesis_text": None,
                "wer": None,
                "cer": None,
                "latency_seconds": None,
                "audio_duration_seconds": None,
                "realtime_factor": None,
                "error": None,
            }
            for column_name in (audio_column, reference_column, *MANIFEST_OPTIONAL_COLUMNS):
                if column_name in row:
                    result_row[column_name] = row[column_name]

            LOGGER.debug(
                "[%s] [%d/%d] Loading audio %s",
                transcriber.spec.label,
                row_index,
                len(rows),
                audio_path,
            )
            try:
                audio_array, sampling_rate = load_audio(
                    audio_path,
                    target_sampling_rate=transcriber.sampling_rate,
                )
                audio_duration = compute_audio_duration_seconds(audio_array, sampling_rate)
                result_row["audio_duration_seconds"] = audio_duration
                loaded_items.append(
                    {
                        "row_index": row_index,
                        "row": row,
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
                    transcriber.spec.label,
                    row_index,
                    len(rows),
                    audio_path,
                    exc,
                )
                LOGGER.debug("Audio loading failure for %s", audio_path, exc_info=True)
                results.append(result_row)

        if not loaded_items:
            continue

        LOGGER.debug(
            "[%s] [%d-%d/%d] Running inference batch of %d utterances",
            transcriber.spec.label,
            loaded_items[0]["row_index"],
            loaded_items[-1]["row_index"],
            len(rows),
            len(loaded_items),
        )
        try:
            sampling_rates = {item["sampling_rate"] for item in loaded_items}
            if len(sampling_rates) != 1:
                raise ValueError(f"Expected one sampling rate per batch, got {sorted(sampling_rates)}")

            start_time = time.perf_counter()
            hypotheses = transcriber.transcribe_batch(
                [item["audio_array"] for item in loaded_items],
                loaded_items[0]["sampling_rate"],
            )
            batch_latency_seconds = time.perf_counter() - start_time
            if len(hypotheses) != len(loaded_items):
                raise ValueError(
                    f"Expected {len(loaded_items)} transcriptions, got {len(hypotheses)}"
                )

            per_item_latency = batch_latency_seconds / len(loaded_items)
            for item, hypothesis_text in zip(loaded_items, hypotheses):
                result_row = item["result_row"]
                normalized_reference = result_row["normalized_reference_text"]
                normalized_hypothesis = normalize_text(hypothesis_text)
                row_wer, row_cer = compute_row_metrics(
                    normalized_reference,
                    normalized_hypothesis,
                )
                audio_duration = item["audio_duration"]
                result_row.update(
                    {
                        "hypothesis_text": hypothesis_text,
                        "normalized_hypothesis_text": normalized_hypothesis,
                        "wer": row_wer,
                        "cer": row_cer,
                        "latency_seconds": per_item_latency,
                        "realtime_factor": (
                            per_item_latency / audio_duration
                            if audio_duration
                            else float("nan")
                        ),
                    }
                )
                LOGGER.debug(
                    "[%s] [%d/%d] Finished in %.2fs batch share (audio %.2fs, rtf %.3f)",
                    transcriber.spec.label,
                    item["row_index"],
                    len(rows),
                    per_item_latency,
                    audio_duration,
                    result_row["realtime_factor"],
                )
                results.append(result_row)
        except Exception as exc:
            error_message = str(exc)
            LOGGER.error(
                "[%s] [%d-%d/%d] Failed inference batch: %s",
                transcriber.spec.label,
                loaded_items[0]["row_index"],
                loaded_items[-1]["row_index"],
                len(rows),
                exc,
            )
            LOGGER.debug("Batch inference failure", exc_info=True)
            for item in loaded_items:
                result_row = item["result_row"]
                result_row["error"] = error_message
                results.append(result_row)

    return results


def compute_row_metrics(
    normalized_reference: str | None,
    normalized_hypothesis: str | None,
) -> tuple[float | None, float | None]:
    if normalized_reference is None or normalized_hypothesis is None:
        return None, None
    return (
        compute_wer([normalized_reference], [normalized_hypothesis]),
        compute_cer([normalized_reference], [normalized_hypothesis]),
    )


def summarize_predictions(predictions_df: Any) -> Any:
    import pandas as pd

    summary_rows: list[dict[str, Any]] = []

    for (model_label, model_id), group in predictions_df.groupby(["model_label", "model_id"], sort=False):
        successful = group[group["error"].isna()].copy()
        references = successful["normalized_reference_text"].tolist()
        hypotheses = successful["normalized_hypothesis_text"].tolist()

        total_audio_seconds = float(successful["audio_duration_seconds"].sum()) if not successful.empty else float("nan")
        total_latency_seconds = float(successful["latency_seconds"].sum()) if not successful.empty else float("nan")
        aggregate_rtf = (
            total_latency_seconds / total_audio_seconds
            if successful.shape[0] and total_audio_seconds
            else float("nan")
        )

        summary_rows.append(
            {
                "model_label": model_label,
                "model_id": model_id,
                "model_type": group["model_type"].iloc[0],
                "model_family": group["model_family"].iloc[0],
                "model_status": group["model_status"].iloc[0],
                "utterance_count": int(len(group)),
                "success_count": int(successful.shape[0]),
                "failure_count": int(group["error"].notna().sum()),
                "wer": compute_wer(references, hypotheses),
                "cer": compute_cer(references, hypotheses),
                "mean_latency_seconds": float(successful["latency_seconds"].mean()) if not successful.empty else float("nan"),
                "total_audio_seconds": total_audio_seconds,
                "total_latency_seconds": total_latency_seconds,
                "aggregate_realtime_factor": aggregate_rtf,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    sort_wer = summary_df["wer"].fillna(float("inf"))
    sort_rtf = summary_df["aggregate_realtime_factor"].fillna(float("inf"))
    return summary_df.assign(_sort_wer=sort_wer, _sort_rtf=sort_rtf).sort_values(
        by=["_sort_wer", "_sort_rtf", "model_label"]
    ).drop(columns=["_sort_wer", "_sort_rtf"])


def normalize_group_value(value: Any) -> str:
    text = coerce_text(value).strip()
    return text if text else "unknown"


def summarize_predictions_by_group(
    predictions_df: Any,
    *,
    group_columns: tuple[str, ...],
) -> Any:
    import pandas as pd

    missing = [column for column in group_columns if column not in predictions_df.columns]
    if missing:
        LOGGER.warning(
            "Skipping grouped summary for %s because column(s) are missing from predictions: %s",
            "+".join(group_columns),
            ", ".join(missing),
        )
        return pd.DataFrame()

    working_df = predictions_df.copy()
    for column in group_columns:
        working_df[column] = working_df[column].map(normalize_group_value)

    summary_rows: list[dict[str, Any]] = []
    groupby_columns = ["model_label", "model_id", *group_columns]
    for group_key, group in working_df.groupby(groupby_columns, sort=False):
        model_label = group_key[0]
        model_id = group_key[1]
        group_values = group_key[2:]

        successful = group[group["error"].isna()].copy()
        references = successful["normalized_reference_text"].tolist()
        hypotheses = successful["normalized_hypothesis_text"].tolist()

        total_audio_seconds = float(successful["audio_duration_seconds"].sum()) if not successful.empty else float("nan")
        total_latency_seconds = float(successful["latency_seconds"].sum()) if not successful.empty else float("nan")
        aggregate_rtf = (
            total_latency_seconds / total_audio_seconds
            if successful.shape[0] and total_audio_seconds
            else float("nan")
        )

        summary_row: dict[str, Any] = {
            "model_label": model_label,
            "model_id": model_id,
            "model_type": group["model_type"].iloc[0],
            "model_family": group["model_family"].iloc[0],
            "model_status": group["model_status"].iloc[0],
            "utterance_count": int(len(group)),
            "success_count": int(successful.shape[0]),
            "failure_count": int(group["error"].notna().sum()),
            "wer": compute_wer(references, hypotheses),
            "cer": compute_cer(references, hypotheses),
            "mean_latency_seconds": float(successful["latency_seconds"].mean()) if not successful.empty else float("nan"),
            "total_audio_seconds": total_audio_seconds,
            "total_latency_seconds": total_latency_seconds,
            "aggregate_realtime_factor": aggregate_rtf,
        }
        summary_row.update({
            column: value for column, value in zip(group_columns, group_values)
        })
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    sort_wer = summary_df["wer"].fillna(float("inf"))
    sort_rtf = summary_df["aggregate_realtime_factor"].fillna(float("inf"))
    sort_columns = ["_sort_wer", "_sort_rtf", "model_label", *group_columns]
    return summary_df.assign(_sort_wer=sort_wer, _sort_rtf=sort_rtf).sort_values(
        by=sort_columns
    ).drop(columns=["_sort_wer", "_sort_rtf"])


def main() -> None:
    args = parse_args()
    import pandas as pd

    configure_logging(args)
    LOGGER.info("Starting ASR benchmark")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    device = select_device(args.device)
    LOGGER.info("Using device: %s", device)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Reading manifest from %s", args.manifest)
    manifest_df = read_manifest(
        args.manifest,
        audio_column=args.audio_column,
        text_column=args.reference_column,
        audio_root=args.audio_root,
    )
    if args.limit is not None:
        manifest_df = manifest_df.head(args.limit).copy()
        LOGGER.info("Applied row limit: %d", args.limit)
    LOGGER.info("Loaded %d manifest rows", len(manifest_df))

    model_specs = parse_model_specs(args.model)
    lora_adapters = parse_lora_adapters(args.lora_adapter)
    LOGGER.info(
        "Configured %d model(s): %s",
        len(model_specs),
        ", ".join(f"{spec.label}={spec.model_id}" for spec in model_specs),
    )

    all_results: list[dict[str, Any]] = []
    for model_index, spec in enumerate(model_specs, start=1):
        LOGGER.info("[%d/%d] Preparing model %s", model_index, len(model_specs), spec.label)
        transcriber = load_transcriber(
            spec,
            device=device,
            whisper_language=args.whisper_language,
            whisper_task=args.whisper_task,
            max_new_tokens=args.max_new_tokens,
            trust_remote_code=args.trust_remote_code,
            lora_adapter=lora_adapters.get(spec.label),
        )
        try:
            all_results.extend(
                benchmark_model(
                    transcriber,
                    manifest_df,
                    audio_column=args.audio_column,
                    reference_column=args.reference_column,
                    batch_size=args.batch_size,
                )
            )
        finally:
            transcriber.unload()

    predictions_df = pd.DataFrame(all_results)
    summary_df = summarize_predictions(predictions_df)

    group_columns = tuple(args.group_by or ())
    grouped_summary_dfs = [
        summarize_predictions_by_group(predictions_df, group_columns=(column,))
        for column in group_columns
    ]
    if group_columns:
        grouped_summary_dfs.append(
            summarize_predictions_by_group(predictions_df, group_columns=group_columns)
        )

    predictions_path = output_dir / "predictions.tsv"
    summary_path = output_dir / "summary.tsv"
    predictions_df.to_csv(predictions_path, sep="\t", index=False)
    summary_df.to_csv(summary_path, sep="\t", index=False)
    LOGGER.info("Wrote predictions to %s", predictions_path)
    LOGGER.info("Wrote summary to %s", summary_path)

    if group_columns:
        for summary_df, group_spec in zip(
            grouped_summary_dfs,
            list(group_columns) + ["+".join(group_columns)],
        ):
            if summary_df.empty:
                continue
            safe_spec = group_spec.replace("/", "_").replace(" ", "_")
            grouped_path = output_dir / f"summary_by_{safe_spec}.tsv"
            summary_df.to_csv(grouped_path, sep="\t", index=False)
            LOGGER.info("Wrote grouped summary to %s", grouped_path)

    if summary_df.empty:
        print("No predictions were generated.")
    else:
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
