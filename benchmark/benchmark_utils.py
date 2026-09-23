from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Any

MANIFEST_REQUIRED_COLUMNS = ("audio_path", "sentence")
MANIFEST_OPTIONAL_COLUMNS = (
    "client_id",
    "duration",
    "sentence_domain",
    "language",
    "code_switched",
    "source",
)


def normalize_text(
    text: Any,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        normalized = ""
    else:
        normalized = str(text)

    normalized = unicodedata.normalize("NFKC", normalized)
    if lowercase:
        normalized = normalized.lower()

    if strip_punctuation:
        pieces: list[str] = []
        for char in normalized:
            category = unicodedata.category(char)
            if char.isspace():
                pieces.append(" ")
            elif category[0] in {"L", "M", "N"}:
                pieces.append(char)
            else:
                pieces.append(" ")
        normalized = "".join(pieces)

    return " ".join(normalized.split())


def coerce_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if value != value:
            return ""
    except Exception:
        pass
    return str(value)


def is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        if value != value:
            return True
    except Exception:
        pass
    return isinstance(value, str) and not value.strip()


def compute_wer(reference_texts: list[str], hypothesis_texts: list[str]) -> float:
    if not reference_texts:
        return float("nan")

    from jiwer import wer as jiwer_wer

    return float(jiwer_wer(reference_texts, hypothesis_texts))


def compute_cer(reference_texts: list[str], hypothesis_texts: list[str]) -> float:
    if not reference_texts:
        return float("nan")

    from jiwer import cer as jiwer_cer

    return float(jiwer_cer(reference_texts, hypothesis_texts))


def select_device(requested_device: str) -> Any:
    import torch

    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if requested_device == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if not mps_backend or not mps_backend.is_available():
            raise ValueError("MPS was requested but is not available.")
    return torch.device(requested_device)


def move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def resolve_audio_path(
    raw_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    audio_root: str | Path | None = None,
) -> Path:
    if is_missing_value(raw_path):
        raise ValueError("Encountered a missing audio path while resolving manifest entries.")

    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    candidate_parts = candidate.parts

    search_roots: list[Path] = []
    if audio_root:
        primary_root = Path(audio_root).expanduser()
        search_roots.append(primary_root)

        root_text = str(primary_root)
        alternates: list[str] = []
        if "data/audio" in root_text:
            alternates.append(root_text.replace("data/audio", "the_data/data/audio"))
        if "the_data/data/audio" in root_text:
            alternates.append(root_text.replace("the_data/data/audio", "data/audio"))
        for alternate in alternates:
            alternate_root = Path(alternate).expanduser()
            if alternate_root != primary_root:
                search_roots.append(alternate_root)

        if candidate_parts and candidate_parts[0] == "audio":
            for root in list(search_roots):
                if root.name == "audio":
                    parent_root = root.parent
                    if parent_root not in search_roots:
                        search_roots.append(parent_root)
    if manifest_path:
        search_roots.append(Path(manifest_path).expanduser().resolve().parent)
    search_roots.append(Path.cwd())

    for root in search_roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved

    preferred_root = search_roots[0]
    return (preferred_root / candidate).resolve()


def split_audio_path_spec(raw_value: Any) -> list[str]:
    if is_missing_value(raw_value):
        raise ValueError("Encountered a missing audio path while resolving manifest entries.")

    if isinstance(raw_value, Path):
        return [str(raw_value)]

    if isinstance(raw_value, str):
        parts = [part.strip() for part in raw_value.split(",")]
        cleaned_parts = [part for part in parts if part]
        if not cleaned_parts:
            raise ValueError("Encountered an empty audio path specification.")
        return cleaned_parts

    return [str(raw_value)]


def normalize_audio_path_part(raw_part: str | Path) -> str:
    candidate = Path(str(raw_part).strip()).expanduser()
    if candidate.suffix:
        return str(candidate)
    return f"{candidate}.wav"


def resolve_audio_paths(
    raw_value: Any,
    *,
    manifest_path: str | Path | None = None,
    audio_root: str | Path | None = None,
) -> list[Path]:
    return [
        resolve_audio_path(
            normalize_audio_path_part(raw_part),
            manifest_path=manifest_path,
            audio_root=audio_root,
        )
        for raw_part in split_audio_path_spec(raw_value)
    ]


def read_manifest(
    manifest_path: str | Path,
    *,
    audio_column: str = "audio_path",
    text_column: str | None = "sentence",
    audio_root: str | Path | None = None,
) -> Any:
    import pandas as pd

    manifest_path = Path(manifest_path).expanduser().resolve()
    dataframe = pd.read_csv(manifest_path, sep="\t")
    required_columns = {audio_column}
    if text_column is not None:
        required_columns.add(text_column)
    missing = sorted(required_columns.difference(dataframe.columns))
    if missing:
        missing_string = ", ".join(missing)
        raise ValueError(f"Manifest is missing required columns: {missing_string}")

    dataframe = dataframe.copy()
    invalid_audio_rows = dataframe.index[dataframe[audio_column].map(is_missing_value)].tolist()
    if invalid_audio_rows:
        preview = ", ".join(str(row + 2) for row in invalid_audio_rows[:5])
        suffix = " ..." if len(invalid_audio_rows) > 5 else ""
        raise ValueError(
            f"Manifest column '{audio_column}' contains missing or empty audio paths at TSV line(s): "
            f"{preview}{suffix}"
        )
    dataframe[audio_column] = dataframe[audio_column].map(
        lambda value: ",".join(
            str(path)
            for path in resolve_audio_paths(
                value,
                manifest_path=manifest_path,
                audio_root=audio_root,
            )
        )
    )
    return dataframe


def load_audio(
    audio_value: Any,
    *,
    target_sampling_rate: int,
    manifest_path: str | Path | None = None,
    audio_root: str | Path | None = None,
) -> tuple[Any, int]:
    import librosa
    import numpy as np
    import soundfile as sf

    if isinstance(audio_value, dict) and "array" in audio_value:
        audio = np.asarray(audio_value["array"], dtype=np.float32)
        sampling_rate = int(audio_value["sampling_rate"])
    else:
        resolved_paths = resolve_audio_paths(
            audio_value,
            manifest_path=manifest_path,
            audio_root=audio_root,
        )
        audio_segments: list[np.ndarray] = []
        sampling_rate = None

        for resolved_path in resolved_paths:
            segment_audio, segment_sampling_rate = sf.read(resolved_path)
            segment_audio = np.asarray(segment_audio, dtype=np.float32)

            if segment_audio.ndim == 2:
                segment_audio = segment_audio.mean(axis=1)

            if segment_sampling_rate != target_sampling_rate:
                segment_audio = librosa.resample(
                    segment_audio,
                    orig_sr=segment_sampling_rate,
                    target_sr=target_sampling_rate,
                )
                segment_sampling_rate = target_sampling_rate

            if sampling_rate is None:
                sampling_rate = segment_sampling_rate
            elif sampling_rate != segment_sampling_rate:
                raise ValueError(
                    "Audio segments could not be aligned to a common sampling rate."
                )

            audio_segments.append(segment_audio.astype(np.float32))

        if sampling_rate is None or not audio_segments:
            raise ValueError("No audio segments were loaded from the audio path specification.")

        audio = np.concatenate(audio_segments, axis=0)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sampling_rate != target_sampling_rate:
        audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sampling_rate)
        sampling_rate = target_sampling_rate

    return audio.astype(np.float32), sampling_rate


def compute_audio_duration_seconds(audio_array: Any, sampling_rate: int) -> float:
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")
    return float(len(audio_array) / sampling_rate)


def get_processor_sampling_rate(processor: Any, default: int = 16_000) -> int:
    sampling_rate = getattr(processor, "sampling_rate", None)
    if sampling_rate is not None:
        return int(sampling_rate)

    feature_extractor = getattr(processor, "feature_extractor", None)
    sampling_rate = getattr(feature_extractor, "sampling_rate", None)
    if sampling_rate is None:
        return default
    return int(sampling_rate)


def processor_has_tokenizer(processor: Any) -> bool:
    tokenizer = getattr(processor, "tokenizer", None)
    return tokenizer is not None and hasattr(tokenizer, "get_vocab")
