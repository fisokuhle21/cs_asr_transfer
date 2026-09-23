from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import benchmark_utils
from benchmark.benchmark_utils import coerce_text, normalize_text
from training.training_utils import (
    DatasetSource,
    build_ctc_vocab,
    create_ctc_processor,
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
        description="Create an ASR-ready CTC checkpoint from a pretrained speech encoder."
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="Backbone checkpoint id or local path, for example facebook/wav2vec2-xls-r-300m.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the initialized checkpoint will be written.",
    )
    parser.add_argument(
        "--train-manifest",
        default=None,
        help="Local TSV manifest for training text/audio.",
    )
    parser.add_argument(
        "--dev-manifest",
        default=None,
        help="Optional local TSV manifest for validation metadata.",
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
        help="Optional evaluation split when using --dataset-name.",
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
        help="Use raw transcripts when building the vocabulary.",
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
        help="Optional training row limit for quick experiments.",
    )
    parser.add_argument(
        "--vocab-train-only",
        action="store_true",
        help="Only use training data for vocabulary creation even when sampling.",
    )
    parser.add_argument(
        "--feature-extractor-sampling-rate",
        type=int,
        default=16000,
        help="Default sampling rate for initialized feature extractors.",
    )
    normalize_group = parser.add_mutually_exclusive_group()
    normalize_group.add_argument(
        "--feature-extractor-do-normalize",
        action="store_true",
        help="Enable zero-mean unit-variance normalization in the feature extractor.",
    )
    normalize_group.add_argument(
        "--no-feature-extractor-do-normalize",
        action="store_true",
        help="Disable zero-mean unit-variance normalization in the feature extractor.",
    )
    attention_mask_group = parser.add_mutually_exclusive_group()
    attention_mask_group.add_argument(
        "--feature-extractor-return-attention-mask",
        action="store_true",
        help="Return attention masks from the feature extractor.",
    )
    attention_mask_group.add_argument(
        "--no-feature-extractor-return-attention-mask",
        action="store_true",
        help="Disable attention masks in the feature extractor.",
    )
    parser.add_argument(
        "--attention-dropout",
        type=float,
        default=0.0,
        help="Attention dropout for CTC fine-tuning config.",
    )
    parser.add_argument(
        "--hidden-dropout",
        type=float,
        default=0.0,
        help="Hidden dropout for CTC fine-tuning config.",
    )
    parser.add_argument(
        "--feat-proj-dropout",
        type=float,
        default=0.0,
        help="Feature projection dropout for CTC fine-tuning config.",
    )
    parser.add_argument(
        "--mask-time-prob",
        type=float,
        default=0.05,
        help="SpecAugment time masking probability.",
    )
    parser.add_argument(
        "--layerdrop",
        type=float,
        default=0.0,
        help="LayerDrop probability for Transformer encoder.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from Hugging Face repositories.",
    )
    return parser.parse_args()


def collect_training_texts(
    train_dataset,
    *,
    text_column: str,
    skip_normalization: bool,
    chars_to_remove_regex: str,
) -> list[str]:
    training_texts: list[str] = []
    for example in train_dataset:
        raw_text = example[text_column]
        prepared_text = (
            coerce_text(raw_text)
            if skip_normalization
            else normalize_text(raw_text, chars_to_remove_regex=chars_to_remove_regex)
        )
        if prepared_text:
            training_texts.append(prepared_text)

    if not training_texts:
        raise ValueError("No non-empty transcripts were found in the training source.")
    return training_texts


def main() -> None:
    args = parse_args()
    import warnings

    from transformers import AutoConfig, AutoModelForCTC

    dataset_source = DatasetSource(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        train_split=args.train_split,
        eval_split=args.eval_split,
        train_manifest=args.train_manifest,
        eval_manifest=args.dev_manifest,
        audio_root=args.audio_root,
        audio_column=args.audio_column,
        text_column=args.text_column,
    )
    validate_training_data_args(dataset_source)

    train_dataset, eval_dataset = load_split_datasets(dataset_source)
    train_dataset = subset_dataset(train_dataset, args.max_train_samples)
    include_eval_in_vocab = bool(
        args.max_train_samples is not None
        and eval_dataset is not None
        and not args.vocab_train_only
    )
    if include_eval_in_vocab:
        eval_dataset = subset_dataset(eval_dataset, args.max_train_samples)

    training_texts = collect_training_texts(
        train_dataset,
        text_column=args.text_column,
        skip_normalization=args.skip_normalization,
        chars_to_remove_regex=args.chars_to_remove_regex,
    )
    if include_eval_in_vocab:
        training_texts.extend(
            collect_training_texts(
                eval_dataset,
                text_column=args.text_column,
                skip_normalization=args.skip_normalization,
                chars_to_remove_regex=args.chars_to_remove_regex,
            )
        )
    vocab = build_ctc_vocab(training_texts)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    do_normalize = True
    if args.no_feature_extractor_do_normalize:
        do_normalize = False

    return_attention_mask = True
    if args.no_feature_extractor_return_attention_mask:
        return_attention_mask = False

    processor = create_ctc_processor(
        base_model=args.base_model,
        output_dir=output_dir,
        vocab=vocab,
        trust_remote_code=args.trust_remote_code,
        sampling_rate=args.feature_extractor_sampling_rate,
        do_normalize=do_normalize,
        return_attention_mask=return_attention_mask,
    )

    config = AutoConfig.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
    )
    config_updates = {
        "vocab_size": len(processor.tokenizer),
        "pad_token_id": processor.tokenizer.pad_token_id,
        "unk_token_id": processor.tokenizer.unk_token_id,
        "ctc_loss_reduction": "mean",
        "ctc_zero_infinity": True,
        "attention_dropout": args.attention_dropout,
        "hidden_dropout": args.hidden_dropout,
        "feat_proj_dropout": args.feat_proj_dropout,
        "mask_time_prob": args.mask_time_prob,
        "layerdrop": args.layerdrop,
    }
    missing_attrs = [key for key in config_updates if not hasattr(config, key)]
    if missing_attrs:
        warnings.warn(
            "Base model config is missing CTC attributes; applying updates anyway. "
            f"Missing: {', '.join(missing_attrs)}",
            stacklevel=2,
        )
    config.update(config_updates)

    model = AutoModelForCTC.from_pretrained(
        args.base_model,
        config=config,
        ignore_mismatched_sizes=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.save_pretrained(output_dir)

    metadata = {
        "base_model": args.base_model,
        "train_source": args.train_manifest or args.dataset_name,
        "eval_source": args.dev_manifest or args.eval_split,
        "audio_column": args.audio_column,
        "text_column": args.text_column,
        "skip_normalization": args.skip_normalization,
        "chars_to_remove_regex": None if args.skip_normalization else args.chars_to_remove_regex,
        "vocab_includes_eval": include_eval_in_vocab,
        "train_examples_used": len(train_dataset),
        "eval_examples_available": len(eval_dataset) if eval_dataset is not None else 0,
        "vocab_size": len(vocab),
    }
    metadata_path = output_dir / "ctc_init_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Created processor and initialized CTC model in {output_dir}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":
    main()
