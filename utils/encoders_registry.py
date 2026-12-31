"""
encoders_registry.py
--------------------
Single source of truth for all encoder metadata.
"""

from utils.models import (
    PaliGemma, MusViT,
    MERT, Whisper, Wav2Vec2,
    RoBERTa, GraphCodeBERT, SentenceTransformer,
)

ENCODERS = {
    # IMAGE
    "PaliGemma": {
        "cls":         PaliGemma,
        "hidden_size": 4096,
        "model_id":    "google/paligemma2-3b-pt-896",
        "modality":    "image",
    },
    "MusViT": {
        "cls":         MusViT,
        "hidden_size": 768,
        "model_id":    "PRAIG/musvit",
        "modality":    "image",
    },
    # AUDIO
    "MERT": {
        "cls":         MERT,
        "hidden_size": 1024,
        "model_id":    "m-a-p/MERT-v1-330M",
        "modality":    "audio",
        "sample_rate": 24_000,
    },
    "Whisper": {
        "cls":         Whisper,
        "hidden_size": 1024,
        "model_id":    "openai/whisper-medium",
        "modality":    "audio",
        "sample_rate": 16_000,
    },
    "Wav2Vec2": {
        "cls":         Wav2Vec2,
        "hidden_size": 1024,
        "model_id":    "ALM/wav2vec2-large-audioset",
        "modality":    "audio",
        "sample_rate": 16_000,
    },
    # SYMBOLIC
    "RoBERTa": {
        "cls":         RoBERTa,
        "hidden_size": 768,
        "model_id":    "roberta-base",
        "modality":    "score",
    },
    "GraphCodeBERT": {
        "cls":         GraphCodeBERT,
        "hidden_size": 768,
        "model_id":    "microsoft/graphcodebert-base",
        "modality":    "score",
    },
    "SentenceTransformer": {
        "cls":         SentenceTransformer,
        "hidden_size": 768,
        "model_id":    "sentence-transformers/all-mpnet-base-v2",
        "modality":    "score",
    },
}