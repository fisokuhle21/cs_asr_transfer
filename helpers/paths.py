from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rewrite the audio_path column in a TSV manifest."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input TSV manifest path.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output TSV manifest path.",
    )
    parser.add_argument(
        "--column",
        default="audio_path",
        help="Column to rewrite. Defaults to audio_path.",
    )
    parser.add_argument(
        "--find",
        default="../corpus/",
        help="Prefix or substring to replace.",
    )
    parser.add_argument(
        "--replace",
        default="audio/",
        help="Replacement string.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    src = Path(args.input).expanduser().resolve()
    dst = Path(args.output).expanduser().resolve()

    df = pd.read_csv(src, sep="\t")
    if args.column not in df.columns:
        raise ValueError(f"Column '{args.column}' was not found in {src}")

    df[args.column] = df[args.column].astype(str).str.replace(
        args.find,
        args.replace,
        regex=False,
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, sep="\t", index=False)

    print(f"Wrote {dst}")
    print(df[[args.column]].head())


if __name__ == "__main__":
    main()
