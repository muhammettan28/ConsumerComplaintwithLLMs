# Consumer Complaint Classification with Local LLMs

Code, dataset splits and experimental results for five-category consumer
financial complaint classification. Experiments cover local zero-shot
inference, QLoRA adaptation, supervised classifiers and thinking-on/off controls.

## Repository contents

| Directory | Contents |
| --- | --- |
| `utils/` | Data preparation, training, inference, audits and figure generation |
| `dataset/` | Source CSV, fixed test subsets and training/validation splits |
| `preds/` | Predictions from the eleven-model zero-shot benchmark |
| `results/experiments/` | Metrics, configurations, comparisons and run metadata |
| `results/experiments/validation/` | Data integrity, overlap and split verification |
| `figures/` | The twelve scientific figures used in the main paper and supplement |
| `checkpoints/` | Local selected model weights and compact training records |

The local `SAUCIS/` directory contains the current submission sources, PDFs,
copyright form and figure assets. Manuscript files and model binaries are
excluded from Git. Results use the journal-neutral `results/experiments/` root.
Individual run identifiers are preserved, and code and metadata use the current
paths. Raw execution logs retain the paths recorded when the experiments ran.

## Environment

The recorded environment is provided in `environment-consumercomplaint.yml`;
Python package versions are recorded in `requirements-lock.txt`.

```bash
conda env create -f environment-consumercomplaint.yml
conda activate ConsumerComplaint
python -m pip check
```

GPU training requires a compatible CUDA/PyTorch installation. Zero-shot GGUF
inference and the thinking control require a local Ollama server and the
corresponding models. Commands below run from the repository root.

## Data and evaluation protocol

The source file is `dataset/complaints.csv`, obtained from the
[Consumer Complaints Dataset for NLP](https://www.kaggle.com/datasets/shashwatwork/consume-complaints-dataset-fo-nlp).
The five categories are `credit_reporting`, `debt_collection`, `credit_card`,
`mortgages_and_loans` and `retail_banking`.

The benchmark samples complaints whose processed CSV narratives contain at
most 500 characters. The supplied texts are already normalised; the study's
normalisation routine changes none of the 162,411 non-missing texts.
Paired 250-character views use the same records and labels.
Balanced and reduced-imbalance conditions partly overlap and are not
independent replications.

`dataset/finetuning/` contains nested balanced training sets of 500, 2,000,
10,000 and 20,000 records, a separate fixed 2,000-record validation set and a
SHA-256 manifest. These training files being available does not mean every
model was trained at every budget. Completed LLM adaptation uses 500 training
records and three training seeds; SVM covers all four training budgets.

Split preparation excludes normalized exact matches, matching 250-character
prefixes and detected near duplicates across training, validation and test
data. Near-duplicate retrieval uses MinHash LSH followed by word-3-shingle
Jaccard checks and is approximate; it cannot rule out all paraphrases.

Verify the saved splits without changing data or running a model:

```bash
python utils/audit_split_integrity.py --output results/experiments/validation/split_integrity.json
```

Audit source texts with multiple labels and the sensitivity of saved
500-character scores to excluding them:

```bash
python utils/audit_source_label_ambiguity.py --output-dir results/experiments/validation
```

This leaves all primary splits and predictions unchanged. HF sensitivity
rows require the locally retained per-example outputs; missing prediction
sets are listed in the audit report.

Keep the supplied test CSVs unchanged when analysing the saved predictions.
`utils/build_experiment_subsets.py` constructs test sets and can overwrite them.
`utils/prepare_finetuning_data.py` constructs training splits and refuses to
overwrite an existing split directory.

## Training and inference

Examples for one training seed:

```bash
python utils/run_classical_baseline.py
python utils/train_encoder_baseline.py --train-size 20000 --seed 1
python utils/train_qlora.py --model gemma4 --train-size 500 --seed 1
python utils/train_qlora.py --model qwen3 --train-size 500 --seed 1
python utils/train_qlora.py --model phi4 --train-size 500 --seed 1
```

The QLoRA model identifiers are `google/gemma-4-12B-it`, `Qwen/Qwen3-14B` and
`microsoft/phi-4`. The protocol uses NF4 double quantization, BF16 computation,
LoRA rank 8, batch size 1, gradient accumulation 16, a 512-token sequence
limit and three epochs. Loss is computed on the assistant completion;
checkpoint selection uses validation loss. Model revisions, settings, resource
measurements and adapter hashes are recorded with each run. Use `--revision`
with the recorded HF commit when reproducing a run and `--resume` for an
interrupted compatible training run.

Evaluate a matched frozen-base/adapter pair:

```bash
python utils/evaluate_qlora_pair.py --help
```

This evaluator uses the same HF model revision, inputs and settings in both
modes. Serial latency is measured separately from batched test inference.
The Ollama thinking control is available through
`python utils/run_thinking_control.py --help`. It uses fixed paired inputs,
model artifacts and output-token budgets.

## Analysis and saved results

```bash
python utils/audit_experiments.py --bootstrap 5000
python utils/summarize_supervised_baselines.py
python utils/summarize_qlora_comparison.py --help
python utils/verify_qlora_evaluation.py --help
python utils/summarize_replications.py --help
python utils/finetuning_status.py
```

Multi-seed summaries are in `results/experiments/replication_20261008/`, including
`qlora_seed_summary.csv`, `encoder_summary.csv` and
`label_matched_comparisons.csv`. Thinking-control results are in
`results/experiments/thinking_control_20261009/`. Invalid outputs count as errors.
Between-fit variation and paired test-set uncertainty are reported separately.

The three-epoch 500-record DistilBERT control remains in
`results/experiments/distilbert/n500/`, because it is reported in the supplement.
Training and evaluation logs remain alongside the completed runs. Pilot
records that selected the thinking-control token budget remain with that
experiment's protocol and amendment.

| Reported evidence | Saved records |
| --- | --- |
| Eleven-model GGUF benchmark | `results/experiments/per_run_metrics.csv`, `pooled_bootstrap_ci.csv`, `parser_audit.csv` and `preds/` |
| Label-budget classifiers | `results/experiments/supervised_baseline_summary.csv`, `classical/` and `distilbert/` |
| Three-seed adaptation and resources | `results/experiments/replication_20261008/`: `qlora_per_fit.csv`, `qlora_seed_summary.csv`, `training_resources.csv` and `label_matched_comparisons.csv` |
| Thinking-policy control | `results/experiments/thinking_control_20261009/`: fixed inputs, study plan, protocol, amendment, predictions and paired results |
| Split integrity and source-label ambiguity | `results/experiments/validation/`: integrity reports, affected input hashes and sensitivity results |
| Fit configuration and validation histories | Compact JSON records under `checkpoints/`, plus experiment training/evaluation logs |

## Figures

The flat `figures/` directory contains the publication's scientific images.
The matching assets in local `SAUCIS/figure/` are used by LaTeX, alongside
the journal's three logo/licence images. Regenerate figures from saved data:

```bash
python utils/analyze_seeds.py
python utils/generate_narrative_length_figure.py
python utils/generate_comparison_figures.py
```

The comparison generator also saves plotted values and source hashes under
`results/experiments/figure_data/`. Figure generation does not run a model or
update manuscript files.

Source data, fixed splits, zero-shot predictions, compact metrics, method
records, experiment logs and compact checkpoint training records are
versioned. Large model binaries, generated HF per-example prediction files
and raw JSONL responses remain local. Full HF recomputation and verification
require those outputs to be regenerated or supplied separately; tracked
metric summaries do not replace per-example predictions.
