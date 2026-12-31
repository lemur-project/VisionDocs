# Reproducibility and repository preparation

This file records the cleanup and the remaining checks for the WACVW 2027 code release. The original uploaded archive was not modified.

## Kept

- TriScore and MTD loaders and original data preparation utility.
- All six target-specific audio/symbolic encoder configurations and PaliGemma reference configurations from the supplied source.
- MuSViT preprocessing, frozen/full adaptation and checkpoint extraction.
- Normalization, padding, projection, class-balanced loss and modality-balanced sampler.
- Evaluation and t-SNE building blocks used in the workshop study.

## Removed

- `.git/` (old remote, commits, branches, hooks, reflogs and objects).
- All `__pycache__/`, `.pyc`, empty cache-only directories, old experiment logs and scratch text files.
- PriMus dataset and its DataModule branch, unrelated ViT/DiT experiments, old tri-amese/main pipelines, experiment sweeps, old results parser, manual label/debug scripts, and modules used only by the removed pipelines.
- Old README and unused t-SNE entry point; the shared t-SNE helpers are retained.
- Embedded Hugging Face and W&B authentication calls containing literal credentials. Revoke and replace both original credentials; removal here does not invalidate them or remove them from previous Git history.

## Changes requiring author review

1. Frozen checkpoint filenames are now `-lp-best.ckpt`, fixing the inherited code's use of the `full` tag for a linear-probe run. The frozen launcher uses a maximum of 50 epochs instead of the original 15, matching the paper. Review historical checkpoints to distinguish frozen from full runs.
2. The default evaluation uses train-only gallery, validation queries for k selection, test queries for reporting, and validation accuracy for projection early stopping (as described in the paper). The original ZIP used a same-split gallery and macro F1 for projection stopping. The inherited implementation is preserved behind `--legacy_protocol`, with distinct result filenames. The paper does not spell out the exact validation k-selection aggregation, so this release uses mean macro F1 on the full gallery. Review which protocol actually produced the published tables before release. No published numbers were regenerated or altered.
3. Cache files now include class-name mappings. The default pipeline rejects incompatible mappings, duplicated or overlapping excerpt IDs, empty splits and malformed embeddings. Regenerate older caches without mappings. The supervised DataModule also checks class mappings before evaluation rather than silently mixing labels.
4. W&B logging is opt-in and model authentication is external. Dependencies are listed explicitly but not locked to historical versions. The initial Dockerfile's CUDA choice is preserved. Dataset roots are configurable through environment variables. The dataset preparation script refuses to overwrite existing partitions.
5. The reference checkpoint helper prints or runs training commands derived from `selected_configs.py`; it does not download the missing adapted weights. Exact historical quantization/training settings and checkpoint provenance should be confirmed by the authors. The original implementation for model adaptation and preprocessing was otherwise retained.
6. The actual projector test embeddings are saved for t-SNE, avoiding a separate retraining when generating the figure. The original t-SNE sampling configuration is retained.

## Before publishing

- Supply or link the exact original partition lists and instructions for obtaining the datasets, subject to their licensing and access terms.
- Supply or link the exact adapted checkpoints (audio, symbolic and PaliGemma reference), or document the complete historical training configurations. Verify MuSViT checkpoint identity as well.
- Record the versions of Python, CUDA, PyTorch, Transformers, PEFT, bitsandbytes and other packages from the original experimental environment.
- Run all six dataset-target combinations with the paper-protocol and/or verified historical protocol and compare against Tables 3–6. Confirm the figure selection and projection against Figure 2.
- Choose an appropriate source-code license, verify permission to redistribute inherited code, and update the paper's repository link if the new remote differs from the one printed in the PDF.
- Revoke the exposed credentials and check earlier Git history and remote repositories for them. Do not publish the original ZIP.

## Validation performed during cleanup

- Python syntax compilation and Bash syntax checks.
- Static check of local imports and of the retained reference encoder selections.
- Synthetic tests of classification, cross-modal exclusion, retrieval, and split validation.

Full model training, downloading pretrained models, dependency installation and exact experimental reproduction were not performed. The source archive did not include data, original split lists or checkpoints.
