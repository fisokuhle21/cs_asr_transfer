from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from datasets import Dataset, load_dataset

from benchmark.benchmark_utils import read_manifest

UNK_TOKEN = "[UNK]"
PAD_TOKEN = "[PAD]"
WORD_DELIMITER_TOKEN = "|"


@dataclass(frozen=True)
class DatasetSource:
    dataset_name: str | None
    dataset_config: str | None
    train_split: str | None
    eval_split: str | None
    train_manifest: str | None
    eval_manifest: str | None
    audio_root: str | None
    audio_column: str
    text_column: str

    @property
    def uses_hf_dataset(self) -> bool:
        return bool(self.dataset_name)


def _resolve_model_dtype(model: Any | None) -> torch.dtype | None:
    if model is None:
        return None
    candidate = model
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        try:
            candidate = get_base_model()
        except Exception:
            candidate = model
    elif hasattr(model, "base_model"):
        candidate = model.base_model
    try:
        return next(candidate.parameters()).dtype
    except Exception:
        try:
            return next(model.parameters()).dtype
        except Exception:
            return None


@dataclass
class DataCollatorCTCWithPadding:
    processor: Any
    padding: bool | str = True
    model: Any | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_key = None
        for candidate in ("input_values", "input_features"):
            if candidate in features[0]:
                input_key = candidate
                break
        if input_key is None:
            raise KeyError(
                "Expected 'input_values' or 'input_features' in features but found neither."
            )

        input_features = [{input_key: feature[input_key]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch: dict[str, torch.Tensor]
        if hasattr(self.processor, "pad") and callable(getattr(self.processor, "pad")):
            batch = self.processor.pad(
                input_features,
                padding=self.padding,
                return_tensors="pt",
            )
        else:
            feature_extractor = getattr(self.processor, "feature_extractor", None)
            if feature_extractor is not None and hasattr(feature_extractor, "pad"):
                batch = feature_extractor.pad(
                    input_features,
                    padding=self.padding,
                    return_tensors="pt",
                )
            else:
                padding_value = 0.0
                if feature_extractor is not None:
                    padding_value = getattr(feature_extractor, "padding_value", padding_value)

                input_tensors = [torch.tensor(item[input_key]) for item in input_features]
                lengths = torch.tensor([tensor.shape[0] for tensor in input_tensors], dtype=torch.long)
                padded_inputs = torch.nn.utils.rnn.pad_sequence(
                    input_tensors,
                    batch_first=True,
                    padding_value=padding_value,
                )
                max_len = padded_inputs.shape[1]
                attention_mask = (
                    torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]
                )
                batch = {input_key: padded_inputs, "attention_mask": attention_mask}

        labels_batch: dict[str, torch.Tensor]
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "pad"):
            labels_batch = tokenizer.pad(
                label_features,
                padding=self.padding,
                return_tensors="pt",
            )
        else:
            pad_token_id = 0
            if tokenizer is not None:
                pad_token_id = getattr(tokenizer, "pad_token_id", pad_token_id)
            label_tensors = [torch.tensor(item["input_ids"], dtype=torch.long) for item in label_features]
            label_lengths = torch.tensor(
                [tensor.shape[0] for tensor in label_tensors],
                dtype=torch.long,
            )
            padded_labels = torch.nn.utils.rnn.pad_sequence(
                label_tensors,
                batch_first=True,
                padding_value=pad_token_id,
            )
            max_len = padded_labels.shape[1]
            attention_mask = (
                torch.arange(max_len, device=label_lengths.device)[None, :] < label_lengths[:, None]
            )
            labels_batch = {"input_ids": padded_labels, "attention_mask": attention_mask}

        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)
        batch["labels"] = labels

        if self.model is not None:
            model_dtype = _resolve_model_dtype(self.model)
            if model_dtype is not None and input_key in batch:
                input_tensor = batch[input_key]
                if torch.is_floating_point(input_tensor) and input_tensor.dtype != model_dtype:
                    batch[input_key] = input_tensor.to(dtype=model_dtype)
        return batch


def load_local_dataset(
    manifest_path: str | Path,
    *,
    audio_root: str | Path | None,
    audio_column: str,
    text_column: str,
) -> Dataset:
    dataframe = read_manifest(
        manifest_path,
        audio_column=audio_column,
        text_column=text_column,
        audio_root=audio_root,
    )
    records = dataframe.to_dict(orient="records")
    return Dataset.from_list(records)


def load_split_datasets(dataset_source: DatasetSource) -> tuple[Dataset, Dataset | None]:
    if dataset_source.uses_hf_dataset:
        if not dataset_source.train_split:
            raise ValueError("--train-split is required when using --dataset-name.")

        train_dataset = load_dataset(
            dataset_source.dataset_name,
            dataset_source.dataset_config,
            split=dataset_source.train_split,
        )
        eval_dataset = None
        if dataset_source.eval_split:
            eval_dataset = load_dataset(
                dataset_source.dataset_name,
                dataset_source.dataset_config,
                split=dataset_source.eval_split,
            )
        _validate_dataset_columns(
            train_dataset,
            audio_column=dataset_source.audio_column,
            text_column=dataset_source.text_column,
            dataset_label="train dataset",
        )
        if eval_dataset is not None:
            _validate_dataset_columns(
                eval_dataset,
                audio_column=dataset_source.audio_column,
                text_column=dataset_source.text_column,
                dataset_label="eval dataset",
            )
        return train_dataset, eval_dataset

    if not dataset_source.train_manifest:
        raise ValueError(
            "Either --dataset-name or --train-manifest must be supplied for training."
        )

    train_dataset = load_local_dataset(
        dataset_source.train_manifest,
        audio_root=dataset_source.audio_root,
        audio_column=dataset_source.audio_column,
        text_column=dataset_source.text_column,
    )
    eval_dataset = None
    if dataset_source.eval_manifest:
        eval_dataset = load_local_dataset(
            dataset_source.eval_manifest,
            audio_root=dataset_source.audio_root,
            audio_column=dataset_source.audio_column,
            text_column=dataset_source.text_column,
        )
    return train_dataset, eval_dataset


def build_ctc_vocab(
    texts: Iterable[str],
    *,
    word_delimiter_token: str = WORD_DELIMITER_TOKEN,
    unk_token: str = UNK_TOKEN,
    pad_token: str = PAD_TOKEN,
) -> dict[str, int]:
    characters: set[str] = set()
    for text in texts:
        characters.update(text.replace(" ", word_delimiter_token))

    ordered_characters: list[str] = [word_delimiter_token]
    ordered_characters.extend(
        sorted(character for character in characters if character != word_delimiter_token)
    )

    vocab = {character: index for index, character in enumerate(ordered_characters)}
    vocab[unk_token] = len(vocab)
    vocab[pad_token] = len(vocab)
    return vocab


def create_ctc_processor(
    *,
    base_model: str,
    output_dir: str | Path,
    vocab: dict[str, int],
    trust_remote_code: bool = False,
    sampling_rate: int | None = None,
    do_normalize: bool | None = None,
    return_attention_mask: bool | None = None,
) -> Any:
    from transformers import AutoFeatureExtractor, AutoProcessor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = output_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            base_model,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        try:
            processor = AutoProcessor.from_pretrained(
                base_model,
                trust_remote_code=trust_remote_code,
            )
        except Exception as processor_exc:
            raise ValueError(
                "Could not load a feature extractor. If this is a custom model, "
                "try passing --trust-remote-code."
            ) from processor_exc

        feature_extractor = getattr(processor, "feature_extractor", None)
        if feature_extractor is None:
            raise ValueError(
                "Loaded processor does not expose a feature_extractor; cannot build a CTC processor."
            ) from exc
    if sampling_rate is not None and hasattr(feature_extractor, "sampling_rate"):
        feature_extractor.sampling_rate = sampling_rate
    if do_normalize is not None and hasattr(feature_extractor, "do_normalize"):
        feature_extractor.do_normalize = do_normalize
    if return_attention_mask is not None and hasattr(feature_extractor, "return_attention_mask"):
        feature_extractor.return_attention_mask = return_attention_mask
    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token=UNK_TOKEN,
        pad_token=PAD_TOKEN,
        word_delimiter_token=WORD_DELIMITER_TOKEN,
    )
    try:
        processor = Wav2Vec2Processor(
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
        )
    except TypeError:
        processor = Wav2Vec2Processor(feature_extractor, tokenizer)
    processor.save_pretrained(output_dir)

    preprocessor_path = output_dir / "preprocessor_config.json"
    if not preprocessor_path.exists() and hasattr(feature_extractor, "save_pretrained"):
        feature_extractor.save_pretrained(output_dir)
    return processor


def freeze_feature_encoder(model: Any) -> None:
    for method_name in ("freeze_feature_encoder", "freeze_feature_extractor"):
        method = getattr(model, method_name, None)
        if callable(method):
            method()
            return
    raise AttributeError("Model does not expose a feature encoder freezing method.")


def subset_dataset(dataset: Dataset | None, max_samples: int | None) -> Dataset | None:
    if dataset is None or max_samples is None:
        return dataset
    max_samples = min(max_samples, len(dataset))
    return dataset.select(range(max_samples))


def validate_training_data_args(dataset_source: DatasetSource) -> None:
    if dataset_source.uses_hf_dataset and (
        dataset_source.train_manifest or dataset_source.eval_manifest
    ):
        raise ValueError("Choose either Hugging Face datasets or local manifests, not both.")
    if not dataset_source.uses_hf_dataset and not dataset_source.train_manifest:
        raise ValueError("A train manifest or a dataset name is required.")


def _validate_dataset_columns(
    dataset: Dataset,
    *,
    audio_column: str,
    text_column: str,
    dataset_label: str,
) -> None:
    missing = [
        column
        for column in (audio_column, text_column)
        if column not in dataset.column_names
    ]
    if missing:
        missing_string = ", ".join(missing)
        raise ValueError(f"{dataset_label} is missing required columns: {missing_string}")