from __future__ import annotations

import argparse
import re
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
    DataCollatorCTCWithPadding,
    DatasetSource,
    freeze_feature_encoder,
    load_split_datasets,
    subset_dataset,
    validate_training_data_args,
)

DEFAULT_CHARS_TO_REMOVE_REGEX = getattr(
    benchmark_utils,
    "DEFAULT_CHARS_TO_REMOVE_REGEX",
    r"[\,\?\.\!\-\;\:\"\%']",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Hugging Face CTC ASR checkpoint on local manifests or datasets."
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
        default=3e-4,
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
        default=0,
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
        help="Freeze the full encoder and train only the CTC head.",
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
        default="lm_head",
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
    detected_input_key: str | None = None
    logged_input_key = False

    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        nonlocal detected_input_key, logged_input_key

        audio_array, _ = load_audio(
            example[audio_column],
            target_sampling_rate=target_sampling_rate,
        )
        prepared_text = prepare_text(
            example[text_column],
            skip_normalization=skip_normalization,
            chars_to_remove_regex=chars_to_remove_regex,
        )
        model_inputs = processor(
            audio_array,
            sampling_rate=target_sampling_rate,
        )
        input_key = detected_input_key
        if input_key is None or (
            not hasattr(model_inputs, input_key) and input_key not in model_inputs
        ):
            input_key = None
            for candidate in ("input_values", "input_features"):
                if hasattr(model_inputs, candidate) or candidate in model_inputs:
                    input_key = candidate
                    break
            if input_key is not None:
                detected_input_key = input_key
                if not logged_input_key:
                    print(f"Using processor output key '{input_key}' for model inputs.")
                    logged_input_key = True
        if input_key is None:
            raise ValueError(
                "Processor did not return input_values or input_features; cannot build inputs."
            )
        input_batch = (
            getattr(model_inputs, input_key)
            if hasattr(model_inputs, input_key)
            else model_inputs[input_key]
        )
        try:
            input_batch_length = len(input_batch)
        except TypeError:
            input_batch_length = 0 if input_batch is None else 1
        if input_batch_length == 0:
            raise ValueError("Processor returned empty inputs; cannot build inputs.")
        label_ids = processor.tokenizer(prepared_text, add_special_tokens=False).input_ids

        return {
            input_key: input_batch[0],
            "input_length": len(input_batch[0]),
            "labels": label_ids,
        }

    return preprocess


def build_metrics_fn(*, processor: Any):
    def compute_metrics(eval_pred) -> dict[str, float]:
        predictions = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        predicted_ids = np.argmax(predictions, axis=-1)

        label_ids = np.array(eval_pred.label_ids)
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        prediction_texts = [text.strip() for text in processor.batch_decode(predicted_ids)]
        reference_texts = [
            text.strip()
            for text in processor.batch_decode(label_ids, group_tokens=False)
        ]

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


def freeze_encoder_except_head(model: Any) -> None:
    for param in model.parameters():
        param.requires_grad = False

    head = None
    if hasattr(model, "get_output_embeddings"):
        try:
            head = model.get_output_embeddings()
        except Exception:
            head = None
    if head is None:
        if hasattr(model, "lm_head"):
            head = model.lm_head
        elif hasattr(model, "classifier"):
            head = model.classifier

    if head is None:
        raise ValueError("No CTC head found to unfreeze (lm_head/classifier).")

    for param in head.parameters():
        param.requires_grad = True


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


def enforce_no_bf16(model: Any, fallback_dtype: "torch.dtype") -> Any:
    for param in model.parameters():
        if param is not None and param.data is not None and param.data.dtype == torch.bfloat16:
            return cast_model_to_dtype(model, fallback_dtype)
    for _name, buffer in model.named_buffers():
        if torch.is_floating_point(buffer) and buffer.dtype == torch.bfloat16:
            return cast_model_to_dtype(model, fallback_dtype)
    return model


def main() -> None:
    args = parse_args()
    from inspect import signature

    from transformers import AutoModelForCTC, AutoProcessor, Trainer, TrainingArguments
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

    model = AutoModelForCTC.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    desired_model_dtype = torch.bfloat16 if use_amp_bf16 else torch.float32
    model = cast_model_to_dtype(model, desired_model_dtype)
    if hasattr(model, "config") and hasattr(model.config, "torch_dtype"):
        model.config.torch_dtype = desired_model_dtype
    base_model_dtype = desired_model_dtype

    freeze_feature_encoder_default = not args.no_freeze_feature_encoder and not args.freeze_encoder
    if not args.freeze_encoder and (args.freeze_feature_encoder or freeze_feature_encoder_default):
        try:
            freeze_feature_encoder(model)
        except AttributeError as exc:
            print(
                "Warning: feature encoder freeze requested but not supported by this model; "
                "continuing without freezing."
            )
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

    if args.freeze_encoder:
        if args.use_lora:
            print("Warning: --freeze-encoder is set; LoRA adapters will be frozen.")
        freeze_encoder_except_head(model)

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
        "group_by_length": True,
        "length_column_name": "input_length",
        "report_to": report_to,
        "load_best_model_at_end": load_best_model_at_end,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "remove_unused_columns": False,
    }
    training_arg_names = set(signature(TrainingArguments.__init__).parameters)
    for key in list(training_kwargs.keys()):
        if key not in training_arg_names:
            training_kwargs.pop(key)

    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorCTCWithPadding(
            processor=processor,
            padding=True,
            model=model,
        ),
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
DEFAULT_CHARS_TO_REMOVE_REGEX = getattr(
    benchmark_utils,
    "DEFAULT_CHARS_TO_REMOVE_REGEX",
    r"[\,\?\.\!\-\;\:\"\%']",
)
