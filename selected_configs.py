"""Encoder configurations inherited from the reference study and MuSViT replacements.

The SELECTED mapping is the PaliGemma reference; CUSTOM changes only the
image branch. Check the original checkpoints and adaptation settings before
claiming exact reproduction. These values are retained from the source ZIP.
"""
from checkpoint_utils import SelectedEncoderConfig

# dataset key must match finetune.py's --dataset value ("triscore")
# label_type key must match finetune.py's --label_type value

SELECTED = {
    "triscore": {
        "instruments": {
            "audio": SelectedEncoderConfig("triscore", "instruments", "Wav2Vec2", "lora",
                                            lora_r=2, lora_alpha=4, lora_dropout=0.1),
            "image": SelectedEncoderConfig("triscore", "instruments", "PaliGemma", "lora",
                                            lora_r=8, lora_alpha=32, lora_dropout=0.1),
            "score": SelectedEncoderConfig("triscore", "instruments", "GraphCodeBERT", "lora",
                                            lora_r=4, lora_alpha=16, lora_dropout=0.1),
        },
        "composer": {
            "audio": SelectedEncoderConfig("triscore", "composer", "MERT", "full"),
            "image": SelectedEncoderConfig("triscore", "composer", "PaliGemma", "lora",
                                            lora_r=8, lora_alpha=32, lora_dropout=0.1),
            "score": SelectedEncoderConfig("triscore", "composer", "RoBERTa", "full"),
        },
        "title": {
            "audio": SelectedEncoderConfig("triscore", "title", "Wav2Vec2", "full"),
            "image": SelectedEncoderConfig("triscore", "title", "PaliGemma", "lora",
                                            lora_r=8, lora_alpha=32, lora_dropout=0.1),
            "score": SelectedEncoderConfig("triscore", "title", "GraphCodeBERT", "lora",
                                            lora_r=4, lora_alpha=16, lora_dropout=0.1),
        },
    },
    "mtd": {
        "instruments": {
            "audio": SelectedEncoderConfig("mtd", "instruments", "Wav2Vec2", "qlora",
                                            lora_r=2, lora_alpha=4, lora_dropout=0.1),
            "image": SelectedEncoderConfig("mtd", "instruments", "PaliGemma", "lora",
                                            lora_r=2, lora_alpha=4, lora_dropout=0.1),
            "score": SelectedEncoderConfig("mtd", "instruments", "GraphCodeBERT", "lora",
                                            lora_r=8, lora_alpha=16, lora_dropout=0.1),
        },
        "composer": {
            "audio": SelectedEncoderConfig("mtd", "composer", "Whisper", "qlora",
                                            lora_r=2, lora_alpha=4, lora_dropout=0.1),
            "image": SelectedEncoderConfig("mtd", "composer", "PaliGemma", "qlora",
                                            lora_r=8, lora_alpha=32, lora_dropout=0.1),
            "score": SelectedEncoderConfig("mtd", "composer", "GraphCodeBERT", "qlora",
                                            lora_r=4, lora_alpha=16, lora_dropout=0.1),
        },
        "ensemble": {
            "audio": SelectedEncoderConfig("mtd", "ensemble", "MERT", "full"),
            "image": SelectedEncoderConfig("mtd", "ensemble", "PaliGemma", "qlora",
                                            lora_r=4, lora_alpha=16, lora_dropout=0.1),
            "score": SelectedEncoderConfig("mtd", "ensemble", "SentenceTransformer", "qlora",
                                            lora_r=4, lora_alpha=8, lora_dropout=0.1),
        },
    },
}

CUSTOM = {
    "triscore": {
        "composer": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("triscore", "composer", "MERT", "full"), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "composer", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("triscore", "composer", "RoBERTa", "full"), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("triscore", "composer", "MERT", "full"), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "composer", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("triscore", "composer", "RoBERTa", "full"), "adapted"),
            },
        },
        "instruments": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("triscore", "instruments", "Wav2Vec2", "lora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "instruments", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("triscore", "instruments", "GraphCodeBERT", "lora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("triscore", "instruments", "Wav2Vec2", "lora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "instruments", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("triscore", "instruments", "GraphCodeBERT", "lora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
        },
        "title": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("triscore", "title", "Wav2Vec2", "full"), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "title", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("triscore", "title", "GraphCodeBERT", "lora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("triscore", "title", "Wav2Vec2", "full"), "adapted"),
                "image": (SelectedEncoderConfig("triscore", "title", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("triscore", "title", "GraphCodeBERT", "lora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
        },
    },
    "mtd": {
        "composer": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("mtd", "composer", "Whisper", "qlora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "composer", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("mtd", "composer", "GraphCodeBERT", "qlora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("mtd", "composer", "Whisper", "qlora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "composer", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("mtd", "composer", "GraphCodeBERT", "qlora",
                                                 lora_r=4, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
        },
        "instruments": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("mtd", "instruments", "Wav2Vec2", "qlora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "instruments", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("mtd", "instruments", "GraphCodeBERT", "lora",
                                                 lora_r=8, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("mtd", "instruments", "Wav2Vec2", "qlora",
                                                 lora_r=2, lora_alpha=4, lora_dropout=0.1), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "instruments", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("mtd", "instruments", "GraphCodeBERT", "lora",
                                                 lora_r=8, lora_alpha=16, lora_dropout=0.1), "adapted"),
            },
        },
        "ensemble": {
            "musvit_frozen": {
                "audio": (SelectedEncoderConfig("mtd", "ensemble", "MERT", "full"), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "ensemble", "MusViT", "full"), "frozen"),
                "score": (SelectedEncoderConfig("mtd", "ensemble", "SentenceTransformer", "qlora",
                                                 lora_r=4, lora_alpha=8, lora_dropout=0.1), "adapted"),
            },
            "musvit_finetuned": {
                "audio": (SelectedEncoderConfig("mtd", "ensemble", "MERT", "full"), "adapted"),
                "image": (SelectedEncoderConfig("mtd", "ensemble", "MusViT", "full"), "adapted"),
                "score": (SelectedEncoderConfig("mtd", "ensemble", "SentenceTransformer", "qlora",
                                                 lora_r=4, lora_alpha=8, lora_dropout=0.1), "adapted"),
            },
        },
    },
}

def get_selected_configs(dataset: str, label_type: str):
    try:
        return SELECTED[dataset][label_type]
    except KeyError as e:
        raise KeyError(
            f"No selected-encoder config for dataset={dataset!r}, "
            f"label_type={label_type!r}. Add it to SELECTED in "
            f"selected_configs.py (see the reference study)."
        ) from e

def get_custom_configs(dataset: str, label_type: str, variant: str):
    """Returns {modality: (SelectedEncoderConfig, encoder_mode)} for a
    CUSTOM variant."""
    try:
        return CUSTOM[dataset][label_type][variant]
    except KeyError as e:
        raise KeyError(
            f"No custom config for dataset={dataset!r}, label_type={label_type!r}, "
            f"variant={variant!r}. Add it to CUSTOM in selected_configs.py."
        ) from e