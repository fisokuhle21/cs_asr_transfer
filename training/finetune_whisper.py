from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import benchmark_utils
from benchmark_utils import (
    coerce_text,
    compute_cer,
    compute_wer,
    get_processor_sampling_rate,
    load_audio,
    normalize_text,
)
from training_utils import (
    DatasetSource,
    load_split_datasets,
    subset_dataset,
    validate_training_data_args,
)

DEFAULT_CHARS_TO_REMOVE_REGEX = getattr(
    benchmark_utils,
    "DEFAULT_CHARS_TO_REMOVE_REGEX",
    r"[\,\?\.\!\-\;\:\"\%']",
)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int
    model_dtype: torch.dtype = torch.float32

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        batch["input_features"] = batch["input_features"].to(self.model_dtype)

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Hugging Face Whisper ASR checkpoint on local manifests or datasets."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Initialized ASR-ready checkpoint path or Hugging Face model id.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where training outputs will be written.",
    )
    parser.add_argument(
        "--train-manifest",
        default=None,
        help="Local TSV manifest for the training split.",
    )
    parser.add_argument(
        "--eval-manifest",
        default=None,
        help="Optional local TSV manifest for the evaluation split.",
    )
    parser.add_argument(
        "--audio-root",
        default=None,
        help="Optional base directory used to resolve relative manifest audio paths.",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional Hugging Face dataset name to use instead of local manifests.",
    )
    parser.add_argument(
        "--dataset-config",
        default=None,
        help="Optional Hugging Face dataset config.",
    )
    parser.add_argument(
        "--train-split",
        default="train",
        help="Training split when using --dataset-name.",
    )
    parser.add_argument(
        "--eval-split",
        default=None,
        help="Evaluation split when using --dataset-name.",
    )
    parser.add_argument(
        "--text-column",
        default="sentence",
        help="Transcript column name.",
    )
    parser.add_argument(
        "--audio-column",
        default="audio_path",
        help="Audio column name.",
    )
    parser.add_argument(
        "--skip-normalization",
        action="store_true",
        help="Use raw transcripts rather than normalized text.",
    )
    parser.add_argument(
        "--chars-to-remove-regex",
        default=DEFAULT_CHARS_TO_REMOVE_REGEX,
        help="Regex pattern of characters to strip during normalization.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional row limit for training.",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional row limit for evaluation.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=2,
        help="Training batch size per device.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=2,
        help="Evaluation batch size per device.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Weight decay.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=3.0,
        help="Training epochs.",
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=None,
        help="Optional max training steps; overrides epochs when set.",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help=(
            "Enable a quick warmup run by setting default max steps and sample caps "
            "when they are not provided."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="Warmup steps.",
    )
    parser.add_argument(
        "--eval-strategy",
        choices=("no", "steps", "epoch"),
        default="epoch",
        help="Evaluation strategy.",
    )
    parser.add_argument(
        "--save-strategy",
        choices=("no", "steps", "epoch"),
        default="epoch",
        help="Checkpoint save strategy.",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=25,
        help="Logging interval for step-based logging.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Evaluation interval when --eval-strategy=steps.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=None,
        help="Save interval when --save-strategy=steps.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum checkpoints to keep.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes.",
    )
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument(
        "--freeze-feature-encoder",
        action="store_true",
        help="Freeze the pretrained feature encoder during fine-tuning.",
    )
    freeze_group.add_argument(
        "--no-freeze-feature-encoder",
        action="store_true",
        help="Disable feature encoder freezing.",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Freeze the full encoder and train only the decoder.",
    )
    grad_group = parser.add_mutually_exclusive_group()
    grad_group.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing.",
    )
    grad_group.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing.",
    )
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 training when supported.",
    )
    precision_group.add_argument(
        "--bf16",
        action="store_true",
        help="Use BF16 training when supported.",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="Enable TF32 math on supported CUDA devices.",
    )
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Enable torch.compile for faster training when supported.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional checkpoint directory to resume from.",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        choices=("none", "tensorboard"),
        help="Experiment tracking integration.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
    )
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Enable LoRA fine-tuning via PEFT.",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=8,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA scaling alpha.",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.1,
        help="LoRA dropout.",
    )
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,v_proj",
        help="Comma-separated module names for LoRA injection.",
    )
    parser.add_argument(
        "--lora-modules-to-save",
        default="none",
        help=(
            "Comma-separated module names to keep trainable and save with the adapter. "
            "Use 'none' to disable."
        ),
    )
    parser.add_argument(
        "--lora-bias",
        choices=("none", "all", "lora_only"),
        default="none",
        help="LoRA bias handling.",
    )
    parser.add_argument(
        "--generation-max-length",
        type=int,
        default=225,
        help="Maximum length for evaluation generation.",
    )
    return parser.parse_args()


def prepare_text(
    raw_text: Any,
    *,
    skip_normalization: bool,
    chars_to_remove_regex: str,
) -> str:
    if skip_normalization:
        return coerce_text(raw_text)
    cleaned = coerce_text(raw_text)
    if chars_to_remove_regex:
        cleaned = re.sub(chars_to_remove_regex, "", cleaned)
    try:
        return normalize_text(cleaned, chars_to_remove_regex=chars_to_remove_regex)
    except TypeError:
        return normalize_text(cleaned)


def filter_empty_text(
    example: dict[str, Any],
    *,
    text_column: str,
    skip_normalization: bool,
    chars_to_remove_regex: str,
) -> bool:
    return bool(
        prepare_text(
            example[text_column],
            skip_normalization=skip_normalization,
            chars_to_remove_regex=chars_to_remove_regex,
        )
    )


def build_preprocess_fn(
    *,
    processor: Any,
    audio_column: str,
    text_column: str,
    skip_normalization: bool,
    chars_to_remove_regex: str,
    target_sampling_rate: int,
):
    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        audio_array, _ = load_audio(
            example[audio_column],
            target_sampling_rate=target_sampling_rate,
        )
        prepared_text = prepare_text(
            example[text_column],
            skip_normalization=skip_normalization,
            chars_to_remove_regex=chars_to_remove_regex,
        )
        
        # Whisper feature extractor
        features = processor.feature_extractor(
            audio_array, sampling_rate=target_sampling_rate
        )
        input_features = features.input_features[0]

        # Whisper tokenizer
        label_ids = processor.tokenizer(prepared_text).input_ids

        return {
            "input_features": input_features,
            "labels": label_ids,
        }

    return preprocess


def build_metrics_fn(*, processor: Any):
    def compute_metrics(eval_pred) -> dict[str, float]:
        predictions = eval_pred.predictions
        # Seq2SeqTrainer returns tuple if it also returns past_key_values or similar
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        label_ids = np.array(eval_pred.label_ids)
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        # Whisper prediction texts
        prediction_texts = processor.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        reference_texts = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        return {
            "wer": compute_wer(reference_texts, prediction_texts),
            "cer": compute_cer(reference_texts, prediction_texts),
        }

    return compute_metrics


def validate_runtime_args(args: argparse.Namespace, eval_dataset_present: bool) -> None:
    if args.eval_strategy != "no" and not eval_dataset_present:
        raise ValueError(
            "An evaluation dataset is required when --eval-strategy is not 'no'."
        )
    if args.eval_strategy == "steps" and args.eval_steps is None:
        raise ValueError("--eval-steps is required when --eval-strategy=steps.")
    if args.save_strategy == "steps" and args.save_steps is None:
        raise ValueError("--save-steps is required when --save-strategy=steps.")


def parse_lora_target_modules(value: str | None) -> list[str] | None:
    if not value:
        return None
    normalized = value.strip()
    if not normalized or normalized.lower() in {"none", "null"}:
        return None
    modules = [item.strip() for item in normalized.split(",") if item.strip()]
    return modules or None


def parse_lora_modules_to_save(value: str | None) -> list[str] | None:
    if not value:
        return None
    normalized = value.strip()
    if not normalized or normalized.lower() in {"none", "null"}:
        return None
    modules = [item.strip() for item in normalized.split(",") if item.strip()]
    return modules or None


def torch_version_lt(major: int, minor: int) -> bool:
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if not match:
        return False
    return (int(match.group(1)), int(match.group(2))) < (major, minor)


def cast_model_to_dtype(model: Any, dtype: "torch.dtype" | None) -> Any:
    if dtype is None:
        return model
    model = model.to(dtype=dtype)
    for param in model.parameters():
        if param is not None and param.data is not None and param.data.dtype != dtype:
            param.data = param.data.to(dtype=dtype)
    for name, buffer in model.named_buffers():
        if torch.is_floating_point(buffer) and buffer.dtype != dtype:
            model._buffers[name] = buffer.to(dtype=dtype)
    return model


def main() -> None:
    args = parse_args()
    from inspect import signature

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments
    import torch

    if args.warmup:
        if args.max_train_steps is None:
            args.max_train_steps = 200
        if args.max_train_samples is None:
            args.max_train_samples = 2000
        if args.max_eval_samples is None:
            args.max_eval_samples = 500
        if args.eval_strategy == "steps" and args.eval_steps is None:
            args.eval_steps = 100
        if args.save_strategy == "steps" and args.save_steps is None:
            args.save_steps = args.eval_steps or 100

    dataset_source = DatasetSource(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        train_split=args.train_split,
        eval_split=args.eval_split,
        train_manifest=args.train_manifest,
        eval_manifest=args.eval_manifest,
        audio_root=args.audio_root,
        audio_column=args.audio_column,
        text_column=args.text_column,
    )
    validate_training_data_args(dataset_source)

    train_dataset, eval_dataset = load_split_datasets(dataset_source)
    train_dataset = subset_dataset(train_dataset, args.max_train_samples)
    eval_dataset = subset_dataset(eval_dataset, args.max_eval_samples)
    validate_runtime_args(args, eval_dataset is not None)

    cuda_available = torch.cuda.is_available()
    bf16_supported = False
    if cuda_available:
        major, _minor = torch.cuda.get_device_capability()
        bf16_supported = major >= 8
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16_supported):
            bf16_supported = bf16_supported and bool(is_bf16_supported())

    use_amp_fp16 = bool(args.fp16 and cuda_available)
    use_amp_bf16 = bool(args.bf16 and cuda_available)

    if use_amp_bf16 and not bf16_supported:
        fallback_label = "FP16" if cuda_available else "FP32"
        print(
            "Warning: BF16 requested but BF16 is not supported on this device. "
            f"Falling back to {fallback_label}."
        )
        use_amp_bf16 = False
        use_amp_fp16 = False

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if torch_version_lt(2, 6):
        raise ValueError(
            "torch>=2.6 is required for loading PyTorch checkpoints due to CVE-2025-32434. "
            "Upgrade torch or use a safetensors checkpoint."
        )

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    
    # Whisper specific configuration overrides for fine-tuning
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    # If the model has use_cache, disable it for training (gradient checkpointing compatibility)
    model.config.use_cache = False
    
    desired_model_dtype = torch.bfloat16 if use_amp_bf16 else torch.float32
    model = cast_model_to_dtype(model, desired_model_dtype)
    if hasattr(model, "config") and hasattr(model.config, "torch_dtype"):
        model.config.torch_dtype = desired_model_dtype
    base_model_dtype = desired_model_dtype

    freeze_feature_encoder_default = not args.no_freeze_feature_encoder and not args.freeze_encoder
    if not args.freeze_encoder and (args.freeze_feature_encoder or freeze_feature_encoder_default):
        if hasattr(model.model.encoder, "conv1") and hasattr(model.model.encoder, "conv2"):
            model.model.encoder.conv1.requires_grad_(False)
            model.model.encoder.conv2.requires_grad_(False)
        else:
            print("Warning: Could not find conv1 and conv2 in encoder to freeze feature extractor.")
            
    if args.freeze_encoder:
        if hasattr(model, "freeze_encoder"):
            model.freeze_encoder()
        elif hasattr(model.model, "encoder"):
            for param in model.model.encoder.parameters():
                param.requires_grad = False
        else:
            print("Warning: Could not find encoder to freeze.")

    gradient_checkpointing_default = not args.no_gradient_checkpointing
    if args.gradient_checkpointing or gradient_checkpointing_default:
        model.gradient_checkpointing_enable()

    if args.use_lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "LoRA support requires the 'peft' package. Install it with `pip install peft`."
            ) from exc

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=parse_lora_target_modules(args.lora_target_modules),
            modules_to_save=parse_lora_modules_to_save(args.lora_modules_to_save),
            bias=args.lora_bias,
        )
        model = get_peft_model(model, lora_config)
        if base_model_dtype is not None:
            model = cast_model_to_dtype(model, base_model_dtype)
        if (args.gradient_checkpointing or gradient_checkpointing_default) and hasattr(
            model, "enable_input_require_grads"
        ):
            model.enable_input_require_grads()

    target_sampling_rate = get_processor_sampling_rate(processor)

    train_dataset = train_dataset.filter(
        lambda example: filter_empty_text(
            example,
            text_column=args.text_column,
            skip_normalization=args.skip_normalization,
            chars_to_remove_regex=args.chars_to_remove_regex,
        ),
        desc="Filter empty training transcripts",
    )
    if eval_dataset is not None:
        eval_dataset = eval_dataset.filter(
            lambda example: filter_empty_text(
                example,
                text_column=args.text_column,
                skip_normalization=args.skip_normalization,
                chars_to_remove_regex=args.chars_to_remove_regex,
            ),
            desc="Filter empty eval transcripts",
        )

    preprocess_fn = build_preprocess_fn(
        processor=processor,
        audio_column=args.audio_column,
        text_column=args.text_column,
        skip_normalization=args.skip_normalization,
        chars_to_remove_regex=args.chars_to_remove_regex,
        target_sampling_rate=target_sampling_rate,
    )

    train_dataset = train_dataset.map(
        preprocess_fn,
        remove_columns=train_dataset.column_names,
        desc="Preprocess training data",
    )
    if eval_dataset is not None:
        eval_dataset = eval_dataset.map(
            preprocess_fn,
            remove_columns=eval_dataset.column_names,
            desc="Preprocess eval data",
        )

    load_best_model_at_end = bool(
        eval_dataset is not None
        and args.eval_strategy != "no"
        and args.save_strategy == args.eval_strategy
        and (
            args.eval_strategy != "steps"
            or args.eval_steps == args.save_steps
        )
    )

    report_to = [] if args.report_to == "none" else [args.report_to]
    auto_fp16 = False
    auto_bf16 = False
    if not args.fp16 and not args.bf16:
        auto_fp16 = False
        auto_bf16 = False

    max_steps = args.max_train_steps if args.max_train_steps is not None else -1
    training_kwargs = {
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": max_steps,
        "warmup_steps": args.warmup_steps,
        "eval_strategy": args.eval_strategy,
        "save_strategy": args.save_strategy,
        "logging_strategy": "steps",
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "seed": args.seed,
        "dataloader_num_workers": args.dataloader_num_workers,
        "fp16": args.fp16 or auto_fp16,
        "bf16": args.bf16 or auto_bf16,
        "tf32": args.tf32,
        "torch_compile": args.torch_compile,
        "gradient_checkpointing": args.gradient_checkpointing or gradient_checkpointing_default,
        "report_to": report_to,
        "load_best_model_at_end": load_best_model_at_end,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "remove_unused_columns": False,
        "predict_with_generate": True, # Crucial for Whisper evaluation
        "generation_max_length": args.generation_max_length,
    }
    training_arg_names = set(signature(Seq2SeqTrainingArguments.__init__).parameters)
    for key in list(training_kwargs.keys()):
        if key not in training_arg_names:
            training_kwargs.pop(key)

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
        model_dtype=desired_model_dtype,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=build_metrics_fn(processor=processor) if eval_dataset is not None else None,
    )

    if args.fp16 and not cuda_available:
        print("Warning: --fp16 was set but CUDA is unavailable; using FP32.")
    if args.bf16 and not cuda_available:
        print("Warning: --bf16 was set but CUDA is unavailable; using FP32.")

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(Path(args.output_dir).expanduser().resolve())
    trainer.save_state()
    trainer.save_metrics("train", train_result.metrics)

    if eval_dataset is not None:
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
        trainer.save_metrics("eval", eval_metrics)

    output_dir = Path(args.output_dir).expanduser().resolve()
    print(f"Training complete. Outputs written to {output_dir}")
    if load_best_model_at_end:
        print("The best checkpoint by WER was reloaded at the end of training.")
    elif eval_dataset is not None and args.eval_strategy != "no":
        print(
            "Best-model reloading was skipped because the save/eval strategies were not aligned."
        )


if __name__ == "__main__":
    main()
