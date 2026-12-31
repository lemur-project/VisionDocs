# Does a foundation visual model improve multimodal music score representation?

**WACV Workshops 2027 (WACVW 2027)**

Eliseo Fuentes-Martinez · Antonio Rios-Vila · Jorge Calvo-Zaragoza · Antonio Javier Gallego

University of Alicante, LEMUR project

This repository contains the implementation of a controlled visual-encoder replacement study for audio–image–symbolic music representation learning. We replace the visual branch of an existing multimodal pipeline with [MuSViT](https://huggingface.co/PRAIG/musvit), keeping the target-specific audio and symbolic encoders and shared projection architecture fixed. The visual backbone is evaluated both frozen and fully fine-tuned on TriScore and the Musical Theme Dataset (MTD).

The repository is a standalone source-code snapshot. No clone or import from the earlier paper's repository is needed. It still requires external datasets, pretrained model downloads and adapted encoder checkpoints (or training them locally).

## Experimental settings

| Dataset | CLI name | Targets |
| --- | --- | --- |
| TriScore | `muscuts` | `composer`, `instruments`, `title` |
| MTD | `mtd` | `composer`, `instruments`, `ensemble` |

- **Frozen:** MuSViT backbone fixed; train the two-layer classification head (dropout 0.3).
- **Fine-tuned:** adapt the full MuSViT backbone and the same classification head.
- Visual adaptation: batch size 4, up to 50 epochs, AdamW (weight decay 0.01), learning rate 3e-4 (frozen) or 1e-5 (full fine-tuning), early stopping on validation macro F1 (patience 25).
- Discard the classification head, extract L2-normalized embeddings and zero-pad to a common input dimension. Retrain a shared 512-D projection for each dataset–target–variant combination: Adam (1e-3), class-balanced cross-entropy (beta 0.9), balanced batches of 96, up to 50 epochs, early stopping after 10 epochs.
- Category classification: kNN and macro F1 with full and cross-modal-exclusion galleries. Title retrieval on TriScore: Top-5 and Top-10 accuracy. A separate PaliGemma reference is retained for comparison with the previous study.

## Installation

Use Python 3.11 and a CUDA-capable GPU for the full experiments. QLoRA-based reference encoders require a compatible CUDA / bitsandbytes setup. The original environment lockfile was not available; the dependency list is not a verified exact software-version snapshot.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install matching torch/torchvision/torchaudio builds for your CUDA version first.
pip install -r requirements.txt
```

On Debian/Ubuntu, install FFmpeg and Poppler (needed to read the audio and PDF score images):

```bash
sudo apt-get install ffmpeg poppler-utils
```

Alternatively, the supplied Dockerfile installs a CUDA 12.8 PyTorch build (the host must support that version):

```bash
docker build -t visiondocs-wacvw2027 .
```

For gated model access (notably PaliGemma), accept the model terms on Hugging Face and authenticate locally with `hf auth login` or the `HF_TOKEN` environment variable. Do not put credentials in the repository. Weights & Biases is disabled by default; pass `--wandb` to `finetune.py` if you want to enable it after authenticating separately.

## 1. Prepare datasets and original partitions

Place the datasets under the following paths, or set `TRISCORE_ROOT` and `MTD_ROOT` to absolute paths before running the scripts.

```text
data/
├── MUSCUTS/                         # TriScore
│   ├── partitions/
│   │   ├── composer/{train,val,test}.lst
│   │   ├── instruments/{train,val,test}.lst
│   │   └── title/{train,val,test}.lst
│   └── aligned excerpt files (.mp3, .png, .krn) and work metadata (.json)
└── MTD_KERN/                        # MTD with notation in Humdrum **kern
    ├── data_META/                   # metadata JSON files
    ├── data_AUDIO/                  # WAV files
    ├── data_SCORE_IMG/              # PDF score images
    ├── data_SCORE_KERN/             # .krn score files
    └── partitions/
        ├── ComposerID/{train,val,test}.lst
        ├── ThemeInstruments/{train,val,test}.lst
        └── Ensemble/{train,val,test}.lst
```

```bash
export TRISCORE_ROOT=/path/to/MUSCUTS
export MTD_ROOT=/path/to/MTD_KERN
```

The paper uses the official TriScore partitions and the MTD partitions from the earlier multimodal study (approximately 80/10/10). **The original split lists and data are not included in the supplied archive.** For exact reproduction, obtain and reuse those files, not a random replacement split. `prepare_datasets.py` is retained only for generating new experimental partitions; it refuses to overwrite an existing `partitions/` directory. New splits are not equivalent to the paper's splits.

## Encoders retained for this release

Only the eight encoder implementations used by the selected workshop and reference configurations are included. Standalone ViT and DiT implementations are removed. `ViTModel` remains an internal dependency of MuSViT.

| Dataset | Target | Audio | Symbolic |
|---|---|---|---|
| TriScore | Composer | MERT (full) | RoBERTa (full) |
| TriScore | Instrument | Wav2Vec2 (LoRA) | GraphCodeBERT (LoRA) |
| TriScore | Title | Wav2Vec2 (full) | GraphCodeBERT (LoRA) |
| MTD | Composer | Whisper (QLoRA) | GraphCodeBERT (QLoRA) |
| MTD | Instrument | Wav2Vec2 (QLoRA) | GraphCodeBERT (LoRA) |
| MTD | Ensemble | MERT (full) | SentenceTransformer (QLoRA) |

These selections come from the supplied source configuration, not an explicit encoder table in the workshop paper. Verify against original checkpoints. The image branch is MuSViT (frozen/full), or PaliGemma for the reference system.

## 2. Prepare reference audio and symbolic encoders

The exact encoder/method selection carried forward from the original source is stored in `selected_configs.py`. It includes full fine-tuning, LoRA and QLoRA where appropriate. The PaliGemma reference uses the same audio and symbolic branches as the corresponding MuSViT runs.

If you have the original adapted checkpoints, copy them into `weights/<encoder>/` (`weights_balanced/` for balanced runs). The standard names are:

```text
weights/<encoder>/<encoder>-<target>-<dataset>-<full|lora|qlora>-r<R>-a<ALPHA>-d<DROPOUT>-best.ckpt
weights/MusViT/MusViT-<target>-<dataset>-lp-best.ckpt
```

To inspect missing audio/symbolic checkpoints and print the local training commands:

```bash
python prepare_reference_checkpoints.py --dataset muscuts --label_type composer
```

To train missing checkpoints locally, including PaliGemma for the reference system:

```bash
python prepare_reference_checkpoints.py --include_visual_reference --train
```

Omit `--include_visual_reference` if you only need the MuSViT experiments. This helper uses the encoder configurations and current training defaults in the supplied code. Original checkpoint hashes, exact dependency versions and all historical training options were not supplied; retraining is possible but identical weights or published numerical results are not guaranteed. Verify original checkpoint filenames and adaptation settings. If a checkpoint has a nonstandard name, configure its explicit `ckpt_path` in `selected_configs.py`; for frozen MuSViT, use the `-lp-best.ckpt` naming convention. Do not reuse a checkpoint mistakenly tagged `full` from a frozen run.

## 3. Run MuSViT experiments

From the repository root:

```bash
# Frozen backbone + trained classification head, followed by multimodal projection
bash musvit_frozen.sh muscuts composer

# Full MuSViT fine-tuning, followed by multimodal projection
bash musvit_ft.sh muscuts composer

# Optional: train only the frozen-backbone classification head (Table 4)
bash musvit_lp.sh muscuts composer
```

The frozen and full wrappers automatically train the corresponding MuSViT checkpoint if it is missing. The two conditions use distinct checkpoint names and cache directories. The frozen head uses 50 maximum epochs as specified in the paper. Audio and symbolic reference checkpoints must exist before running the multimodal pipeline.

Run all six dataset–target pairs for both adaptation conditions:

```bash
bash run_all.sh
```

To run the PaliGemma reference system (Tables 5–6), after preparing its checkpoint:

```bash
bash run_reference.sh muscuts composer
```

Each reference or MuSViT run writes `results.json`, extracted triplet caches and `projection.pt` under a separate `cache/<dataset>_<target>_<variant>/` directory. MuSViT runs also save the projected test space for t-SNE. To force a fresh extraction, remove or move only the relevant cache directory. Legacy caches without class-name mappings must be regenerated.

## 4. Evaluation and paper tables

**Protocol note:** the inherited ZIP's implementation evaluated nearest neighbors within each validation/test split (with leave-one-out for same-modality queries) and stopped projector training on validation macro F1. The WACVW paper instead specifies a training gallery and validation accuracy for projector stopping. The default pipeline in this release implements the written paper protocol in `paper_evaluation.py`: training gallery only, validation k selection from 1, 3, 5, 7, 9, 11, 13, 15, and disjoint test queries. It selects k by average validation macro F1 on the full gallery, then fixes it for full and cross-modal test evaluation. The original within-split code remains available explicitly via `--legacy_protocol` (writes `legacy_results.json`) for auditing; its results must not be mixed with the paper-protocol results.

| Paper output | How to obtain it |
| --- | --- |
| Table 3 | Run frozen and fine-tuned MuSViT for the category targets; read `raw` and `projected` in each `results.json` |
| Table 4 | Read the `test_f1_macro` reported by `finetune.py` for the frozen and full classifiers |
| Table 5 | Compare `projected.full_gallery_macro_f1` and `projected.cross_modal_macro_f1` for the reference, frozen and fine-tuned runs |
| Table 6 | Run `title` on TriScore; compare `piece_retrieval` for the three systems |
| Figure 2 | Generate t-SNE from the fine-tuned TriScore composer projected test space |

All JSON metrics are fractions in [0, 1]; multiply by 100 for the paper's percentage tables. The `avg` field is the arithmetic mean across audio, image and score query modalities. Raw embeddings are controls, not aligned spaces.

The source ZIP did not contain the original checkpoints, partitions, environment lockfile or complete workshop result outputs. Numerical agreement with the published tables has therefore not been verified. See `REPRODUCIBILITY.md` for the changes and remaining checks.

## 5. Generate Figure 2 (t-SNE)

After running `bash musvit_ft.sh muscuts composer`:

```bash
bash run_tsne_musvit.sh
```

The script uses the cached projected test space where available, selecting six classes and eight excerpts per class with a fixed seed; it saves the PDF, PNG and selection metadata under `tsne_figures/`. To compare additional conditions, use `tsne_analysis_musvit.py --help`.

## Source layout

| File | Purpose |
| --- | --- |
| `finetune.py`, `utils/models_finetuning.py` | Supervised visual/audio/symbolic encoder adaptation |
| `utils/models.py`, `utils/encoders_registry.py` | Model and processor definitions |
| `selected_configs.py`, `checkpoint_utils.py` | Reference configurations and checkpoint loading |
| `data_utils/` | TriScore/MTD data loaders and preprocessing |
| `embeddings_extractor.py` | Extract, normalize, pad and align the three modalities by excerpt ID |
| `projection_model.py`, `sampling.py`, `train_projection.py` | Shared projection and modality/class balancing |
| `run_pipeline.py`, `paper_evaluation.py` | End-to-end evaluation under the written paper protocol |
| `evaluation.py` | Inherited evaluation functions and explicit legacy protocol |
| `tsne_analysis_musvit.py`, `tsne_analysis.py` | MuSViT visualization and shared t-SNE helpers |

## Tests

```bash
python -m unittest discover -s tests -v
```

The included synthetic tests exercise the train-gallery evaluation and split validation without requiring pretrained model downloads or datasets. They are not end-to-end reproduction tests.

## Citation and acknowledgements

```bibtex
@inproceedings{fuentesmartinez2027musvitmultimodal,
  title     = {Does a foundation visual model improve multimodal music score representation?},
  author    = {Fuentes-Martinez, Eliseo and Rios-Vila, Antonio and Calvo-Zaragoza, Jorge and Gallego, Antonio Javier},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision Workshops (WACVW)},
  year      = {2027}
}
```

The multimodal framework and adaptation configurations build on the authors' earlier work, *Parameter-efficient fine-tuning of transformer encoders for audio-image-symbolic music retrieval* (2026), and *TriScore: Aligning audio, symbolic scores, and sheet music images in a shared embedding space* (Pattern Recognition, 2026). MuSViT is introduced in *MuSViT: A foundation vision model for sheet music representation* (ECCV 2026). MTD is described in *MTD: A multimodal dataset of musical themes for MIR research* (TISMIR 2020).

This work is part of the LEMUR project (PID2023-148259NB-I00), funded by MICIU/AEI/10.13039/501100011033 and ERDF/EU. Eliseo Fuentes-Martinez was supported by a predoctoral contract associated with the LEMUR project and ESF+.

Dataset and model licenses apply independently. A source-code license was not included in the input archive; the authors should choose one before public release.
