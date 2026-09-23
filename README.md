# South African Code-Switched ASR Transfer

This repository provides the data manifests and experiment pipeline used to study transfer learning for multilingual and code-switched automatic speech recognition (ASR) in isiZulu, Sesotho, isiXhosa, and English.

The pipeline:

1. Combines speech from NCHLT, SABC/CSIR, and balanced code-switching corpora into a common manifest.
2. Produces client-ID-disjoint train, development, and test splits while approximately balancing language, source, code-switching status, and sentence domain.
3. Initializes CTC models from pretrained speech encoders.
4. Fine-tunes XLS-R, mHuBERT, and Whisper with LoRA, encoder freezing, or standard fine-tuning.
5. Evaluates transcription accuracy, inference speed, and the information retained in frozen speech representations.

The corpus audio and trained checkpoints are not distributed in this repository. Users must obtain the source corpora separately and arrange them so that the paths in the supplied manifests resolve correctly.

## Repository status

This repository contains the experiment code, compiled TSV manifests, and split metadata. It does not currently include trained checkpoints or published benchmark results; generated artifacts are written beneath `runs/`, which is ignored by Git.

The notebooks document the original data exploration and compilation process, but contain machine-specific paths and are not yet a portable, fully automated dataset builder.

## Dataset

### Corpus sources

The compiled dataset is assembled from the following corpora. The names in parentheses are the values used in the manifests' `source` column.

- [NCHLT isiZulu Speech Corpus](https://hdl.handle.net/20.500.12185/275) (`nchlt_zul`)
- [NCHLT Sesotho Speech Corpus](https://hdl.handle.net/20.500.12185/278) (`nchlt_sot`)
- [NCHLT isiXhosa Speech Corpus](https://hdl.handle.net/20.500.12185/279) (`nchlt_xho`)
- [SABC/CSIR combined corpus](https://hdl.handle.net/20.500.12185/689) (`sot_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023`, `zul_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023`, and `xho_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023`)
- [Balanced combined corpus](https://hdl.handle.net/20.500.12185/545) (`balanced_engzul`, `balanced_engsot`, and `balanced_engxho`)

Follow the linked repository records for access conditions, licenses, documentation, and the preferred citation for each corpus.

### Compiled splits

The supplied manifests use an 80/10/10 split generated with seed 42.

| Split | Utterances | Duration | Code-switched utterances | Code-switched duration |
| --- | ---: | ---: | ---: | ---: |
| Train | 154,187 | 202.13 h | 10,914 | 22.63 h |
| Development | 19,275 | 25.04 h | 1,365 | 2.71 h |
| Test | 19,263 | 24.99 h | 1,356 | 2.52 h |
| **Total** | **192,725** | **252.16 h** | **13,635** | **27.86 h** |

The data includes:

- IsiZulu (`zu`), Sesotho (`st`), isiXhosa (`xh`), English (`en`), and multilingual language labels.
- Monolingual and code-switched utterances.
- `broadband`, `news`, `sopies`, and `drama` sentence domains.
- Nine source labels corresponding to the five downloadable corpus records above.

Detailed distributions are stored in `manifests/splits/split_summary.json`. The exploratory `manifests/splits.ipynb` notebook also reports duration distributions.

### Manifest schema

All manifests are tab-separated files.

| Column | Meaning |
| --- | --- |
| `client_id` | Identifier used to keep related records in only one split. |
| `audio_path` | Audio path relative to `--audio-root`, or an absolute path. |
| `duration` | Audio duration in seconds. |
| `sentence` | Reference transcription. |
| `sentence_domain` | Content domain such as broadband, news, sopies, or drama. |
| `language` | Language label or language combination for the utterance. |
| `code_switched` | Boolean indicating whether the utterance is code-switched. |
| `source` | Source corpus label. |

The splitting utility guarantees that the same `client_id` does not occur across splits. This is speaker-disjoint only if the source data uses `client_id` consistently as a speaker identifier.

### Audio layout

The included `audio_path` values begin with `corpus/`. Set `--audio-root` to the directory containing that folder. For example:

```text
/path/to/dataset-root/
└── corpus/
    ├── balanced_engsot/
    ├── balanced_engxho/
    ├── balanced_engzul/
    ├── nchlt_sot/
    ├── nchlt_xho/
    ├── nchlt_zul/
    ├── sot_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023/
    ├── xho_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023/
    └── zul_SABC_CSIR_speech_corpus_SAMA_manual_data_sets_Dec_2023/
```

The examples below use an environment variable for this directory:

```bash
export ASR_DATA_ROOT=/absolute/path/to/dataset-root
```

If your extracted corpora use different paths, either rearrange the files or rewrite the manifest paths:

```bash
python helpers/paths.py \
  --input manifests/zu_st_xh_compiled_dataset.tsv \
  --output manifests/zu_st_xh_compiled_dataset_local.tsv \
  --find 'corpus/' \
  --replace 'your/corpus/prefix/'
```

Some source audio may require conversion from A-law audio. `helpers/convert_audio.py` uses `ffmpeg`, but currently contains source-specific hard-coded paths that must be changed before use.

## Repository layout

```text
cs_asr_transfer/
├── init_ctc_asr.py                     # Build a tokenizer and CTC checkpoint
├── training/
│   ├── finetune_ctc_asr.py             # Fine-tune CTC models
│   ├── finetune_whisper.py             # Fine-tune Whisper models
│   └── training_utils.py
├── benchmark/
│   ├── benchmark_asr.py                # WER/CER and throughput evaluation
│   ├── benchmark_representations.py    # Frozen linear-probe evaluation
│   ├── benchmark_intrinsic_representations.py
│   └── benchmark_utils.py
├── helpers/
│   ├── split_manifest.py               # Client-disjoint stratified splitting
│   ├── paths.py                        # Rewrite manifest audio paths
│   └── convert_audio.py                # Source-specific A-law conversion
├── manifests/
│   ├── zu_st_xh_compiled_dataset.tsv
│   └── splits/
│       ├── train.tsv
│       ├── dev.tsv
│       ├── test.tsv
│       └── split_summary.json
└── notebooks/
    └── clean_data.ipynb                # Original exploratory compilation work
```

## Setup

Python 3.10 is recommended. Model downloads require network access to Hugging Face. A CUDA GPU is strongly recommended for training; CPU, CUDA, and MPS are supported for benchmarks where the underlying models support them.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install `ffmpeg` separately if A-law conversion is required. The dependency versions in `requirements.txt` are currently unpinned, so record or freeze the environment used for a reproducible experiment.

The training examples use BF16. Replace `--bf16` with `--fp16`, or omit mixed precision, if the selected hardware does not support BF16.

## Reproduce the data splits

The supplied splits can be regenerated from the compiled manifest:

```bash
python helpers/split_manifest.py \
  --input manifests/zu_st_xh_compiled_dataset.tsv \
  --output-dir manifests/splits \
  --train-ratio 0.8 \
  --dev-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42
```

The utility assigns complete `client_id` groups to a single split and approximately balances `sentence_domain`, `language`, `code_switched`, and `source`. It writes `train.tsv`, `dev.tsv`, `test.tsv`, and `split_summary.json`.

## Initialize CTC checkpoints

Pretrained speech encoders such as XLS-R and mHuBERT do not necessarily include a tokenizer and CTC output head for this dataset. `init_ctc_asr.py`:

- Normalizes the training transcripts.
- Builds a character vocabulary.
- Creates a CTC tokenizer and processor.
- Initializes a CTC model while retaining the pretrained encoder weights.
- Writes `vocab.json`, the Hugging Face model/processor files, and `ctc_init_metadata.json`.

Initialize XLS-R:

```bash
python init_ctc_asr.py \
  --base-model facebook/wav2vec2-xls-r-300m \
  --output-dir runs/ctc_init_xlsr \
  --train-manifest manifests/splits/train.tsv \
  --dev-manifest manifests/splits/dev.tsv \
  --audio-root "$ASR_DATA_ROOT"
```

Initialize mHuBERT:

```bash
python init_ctc_asr.py \
  --base-model utter-project/mHuBERT-147 \
  --output-dir runs/ctc_init_mhubert_147 \
  --train-manifest manifests/splits/train.tsv \
  --dev-manifest manifests/splits/dev.tsv \
  --audio-root "$ASR_DATA_ROOT"
```

Use `--max-train-samples` for a small smoke test. When this option is set, development text is included in the vocabulary unless `--vocab-train-only` is also supplied.

Whisper already has a tokenizer and sequence-to-sequence ASR head, so it does not use this initialization step.

## Fine-tune ASR models

The training scripts accept either local manifests or a Hugging Face dataset. With local manifests, `sentence` and `audio_path` are the default text and audio columns.

The supported experiment regimes are:

- **LoRA:** pass `--use-lora` for parameter-efficient adapter training.
- **CTC head only:** pass `--freeze-encoder` to freeze the complete encoder and train the CTC head.
- **Standard fine-tuning:** omit both options. By default, the feature extractor is frozen while the remaining model is trainable.

Training normalizes transcripts, enables gradient checkpointing by default, and reports WER and CER when a development manifest is supplied.

### CTC LoRA example

```bash
python training/finetune_ctc_asr.py \
  --model runs/ctc_init_xlsr \
  --output-dir runs/ctc_finetune_xlsr_300_lora \
  --train-manifest manifests/splits/train.tsv \
  --eval-manifest manifests/splits/dev.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --per-device-train-batch-size 12 \
  --per-device-eval-batch-size 12 \
  --gradient-accumulation-steps 3 \
  --num-train-epochs 3 \
  --eval-strategy steps \
  --save-strategy steps \
  --eval-steps 5000 \
  --save-steps 5000 \
  --logging-steps 1000 \
  --use-lora \
  --bf16 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0 \
  --lora-target-modules q_proj,k_proj,v_proj,out_proj \
  --dataloader-num-workers 8
```

Use `runs/ctc_init_mhubert_147` as `--model` to run the corresponding mHuBERT experiment.

### CTC-head-only example

```bash
python training/finetune_ctc_asr.py \
  --model runs/ctc_init_xlsr \
  --output-dir runs/ctc_finetune_xlsr_300_head \
  --train-manifest manifests/splits/train.tsv \
  --eval-manifest manifests/splits/dev.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --per-device-train-batch-size 12 \
  --per-device-eval-batch-size 12 \
  --gradient-accumulation-steps 3 \
  --num-train-epochs 3 \
  --eval-strategy steps \
  --save-strategy steps \
  --eval-steps 5000 \
  --save-steps 5000 \
  --logging-steps 1000 \
  --freeze-encoder \
  --bf16 \
  --dataloader-num-workers 8
```

### Whisper LoRA example

```bash
python training/finetune_whisper.py \
  --model openai/whisper-small \
  --output-dir runs/whisper_small_lora \
  --train-manifest manifests/splits/train.tsv \
  --eval-manifest manifests/splits/dev.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --per-device-train-batch-size 12 \
  --per-device-eval-batch-size 12 \
  --gradient-accumulation-steps 3 \
  --num-train-epochs 3 \
  --eval-strategy steps \
  --save-strategy steps \
  --eval-steps 5000 \
  --save-steps 5000 \
  --logging-steps 1000 \
  --use-lora \
  --bf16 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0 \
  --lora-target-modules q_proj,k_proj,v_proj,out_proj \
  --dataloader-num-workers 8
```

Each training output directory contains the saved model or LoRA adapter, processor files, trainer state, checkpoints, and train/evaluation metric JSON files.

## Benchmark ASR checkpoints

`benchmark/benchmark_asr.py` supports CTC and Whisper checkpoints, including PEFT/LoRA adapters. It reports:

- Word error rate (WER) and character error rate (CER).
- Per-utterance latency and aggregate real-time factor (RTF).
- Failure counts.
- Optional breakdowns by language, source, code-switching status, sentence domain, or combinations of these fields.

Lower WER, CER, latency, and RTF are better. An RTF below 1 means inference was faster than the audio duration on the tested hardware.

### Checkpoint example

```bash
python benchmark/benchmark_asr.py \
  --manifest manifests/splits/test.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --model xlsr_head=runs/ctc_finetune_xlsr_300_head \
  --model whisper_pretrained=openai/whisper-small \
  --output-dir runs/bench_asr_baselines \
  --batch-size 8 \
  --whisper-task transcribe \
  --group-by language \
  --group-by source \
  --group-by code_switched \
  --group-by sentence_domain
```

### LoRA example

For a LoRA model, point `--model` to the base checkpoint and associate its label with the adapter:

```bash
python benchmark/benchmark_asr.py \
  --manifest manifests/splits/test.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --model xlsr_lora=runs/ctc_init_xlsr \
  --lora-adapter xlsr_lora=runs/ctc_finetune_xlsr_300_lora \
  --output-dir runs/bench_asr_xlsr_lora \
  --group-by language \
  --group-by source \
  --group-by code_switched \
  --group-by sentence_domain
```

The benchmark writes:

- `predictions.tsv`: references, hypotheses, row-level WER/CER, timing, metadata, and errors.
- `summary.tsv`: aggregate metrics for each model.
- `summary_by_<field>.tsv`: requested grouped summaries.
- `summary_by_<field1>+<field2>....tsv`: the joint grouped summary when multiple `--group-by` arguments are supplied.

## Benchmark frozen representations

These benchmarks ask whether frozen encoder embeddings retain information about language, corpus source, code-switching status, and sentence domain. They measure representation content, not transcription quality.

Whisper sequence-to-sequence checkpoints are not supported by the frozen-encoder benchmark; use compatible speech encoder checkpoints such as XLS-R or mHuBERT.

### Linear probes

`benchmark/benchmark_representations.py` extracts frozen embeddings, fits balanced logistic-regression probes on the training split, and evaluates them on the test split. It reports accuracy, macro-F1, extraction latency, RTF, and failures.

```bash
python benchmark/benchmark_representations.py \
  --train-manifest manifests/splits/train.tsv \
  --test-manifest manifests/splits/test.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --model xlsr_300=facebook/wav2vec2-xls-r-300m \
  --model mhubert_147=utter-project/mHuBERT-147 \
  --output-dir runs/bench_representations \
  --device cuda \
  --batch-size 16
```

By default, probes are created for `language`, `source`, `code_switched`, and `sentence_domain` when each label is available with at least two classes. Higher accuracy and macro-F1 indicate that the metadata label is more linearly recoverable from the representation.

Outputs are `summary.tsv`, `probe_predictions.tsv`, `encodings.tsv`, and `probe_tasks.json`.

### Intrinsic metrics

`benchmark/benchmark_intrinsic_representations.py` measures embedding structure without training a classifier. It reports same-label and different-label cosine similarity, cosine gap, k-nearest-neighbor purity, cosine silhouette score, Davies–Bouldin score, Calinski–Harabasz score, extraction latency, and RTF.

```bash
python benchmark/benchmark_intrinsic_representations.py \
  --manifest manifests/splits/test.tsv \
  --audio-root "$ASR_DATA_ROOT" \
  --model xlsr_300=facebook/wav2vec2-xls-r-300m \
  --model mhubert_147=utter-project/mHuBERT-147 \
  --output-dir runs/bench_intrinsic \
  --device cuda
```

Larger cosine gaps, k-NN purity, silhouette scores, and Calinski–Harabasz scores generally indicate stronger label separation; lower Davies–Bouldin scores are better. These quantities depend on label balance and sample size and should be interpreted alongside the task metadata.

Outputs are `summary.tsv`, `encodings.tsv`, and `intrinsic_tasks.json`.

## Reproducibility notes and limitations

- Text is normalized by lowercasing, Unicode normalization, removing punctuation, and collapsing whitespace unless normalization is explicitly disabled.
- The default split seed is 42. Training scripts also default to seed 42.
- Runtime and RTF comparisons are hardware and batch size dependent.
- The compilation notebook and convert_audio helper contain local paths and require adaptation for another machine.
- The dependency versions are not pinned.
- There is currently no automated test suite.
- No `CITATION.cff` is included yet.
- Corpus and pretrained model licenses may differ; verify each source before redistribution or commercial use.

For all command-line options, run the relevant script with `--help`, for example:

```bash
python training/finetune_ctc_asr.py --help
python benchmark/benchmark_asr.py --help
```

## License

The code and documentation in this repository are licensed under the [Apache License 2.0](LICENSE).

This license does not cover the externally sourced speech corpora, pretrained model weights, or other third-party materials. Those remain subject to their respective licenses and terms of use. The repository does not redistribute source audio.

## Citation

Cite the original NCHLT, SABC/CSIR, and balanced corpora using the instructions on their repository pages, and cite the pretrained XLS-R, mHuBERT, or Whisper models used in an experiment.
