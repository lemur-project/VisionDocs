import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
import os
import time

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from sklearn.metrics import f1_score, accuracy_score
from torchinfo import summary
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision import transforms


from data_utils.datamodule import DataModule
from data_utils.data_preprocessing import resample_audio
from data_utils.augmentations import image_transforms
from utils.encoders_registry import ENCODERS


# ---------------------------------------------------------------------------
# Environment & global settings
# ---------------------------------------------------------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

pl.seed_everything(42, workers=True)

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ---------------------------------------------------------------------------
# QLoRA helpers
# ---------------------------------------------------------------------------

def _make_bnb_config(double_quant=True, compute_dtype="auto"):
    if compute_dtype == "auto":
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif compute_dtype == "bf16":
        compute = torch.bfloat16
    else:
        compute = torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=bool(double_quant),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute,
    )


def _resolve_single_device_map():
    if torch.cuda.is_available():
        idx = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
        return {"": idx}
    return {"": "cpu"}

def _prepare_qlora(backbone_model, double_quant=True, compute_dtype="auto", model_id=None):
    bnb_cfg      = _make_bnb_config(double_quant=double_quant, compute_dtype=compute_dtype)
    name_or_path = model_id or getattr(backbone_model, "name_or_path", None)
    cls          = type(backbone_model)
    q_model      = cls.from_pretrained(
        name_or_path,
        device_map=_resolve_single_device_map(),
        quantization_config=bnb_cfg,
        trust_remote_code=True,
    )
    
    q_model = _make_peft_compatible(q_model)
    
    supports_grad_checkpointing = getattr(q_model, "supports_gradient_checkpointing", False)
    q_model = prepare_model_for_kbit_training(
        q_model,
        use_gradient_checkpointing=supports_grad_checkpointing
    )
    return q_model

def _make_peft_compatible(model):
    # Parchear get_input_embeddings si no existe
    if not hasattr(model, "get_input_embeddings") or \
       callable(getattr(model, "get_input_embeddings", None)) is False:
        model.get_input_embeddings = lambda: nn.Linear(1, 1)
    if not hasattr(model, "set_input_embeddings"):
        model.set_input_embeddings = lambda v: None
    
    # El fix real: deshabilitar enable_input_require_grads
    # para modelos que no tienen input embeddings (audio, vision)
    model.enable_input_require_grads = lambda: None
    
    return model


def _detect_attention_modules(model):
    """
    Heuristic: collect unique substrings that name attention projection layers
    so LoraConfig can target them automatically across architectures.
    """
    qkv_map = {
        # Standard transformer proj names
        "q_proj": False, "k_proj": False, "v_proj": False,
        # Generic names (BERT, RoBERTa, etc.)
        "query":  False, "key":   False,  "value":  False,
        # Fused projection
        "qkv":    False,
        # MPNet / some BERT variants use single-letter names
        # but we must match them as exact module names, not substrings
    }
    # Also track single-letter attention modules (MPNet: "q", "k", "v")
    mpnet_hits = {"q": False, "k": False, "v": False}

    for name, mod in model.named_modules():
        last = name.split(".")[-1]          # leaf name only
        low  = name.lower()
        for k in qkv_map:
            if k in low:
                qkv_map[k] = True
        # Exact match for single-letter projections (avoid false positives)
        if last in mpnet_hits:
            mpnet_hits[last] = True

    # Priority 1: explicit proj names
    if qkv_map["q_proj"] or qkv_map["k_proj"] or qkv_map["v_proj"]:
        return [k for k in ("q_proj", "k_proj", "v_proj") if qkv_map[k]]
    # Priority 2: generic query/key/value
    if qkv_map["query"] or qkv_map["key"] or qkv_map["value"]:
        return [k for k in ("query", "key", "value") if qkv_map[k]]
    # Priority 3: fused qkv
    if qkv_map["qkv"]:
        return ["qkv"]
    # Priority 4: MPNet-style single-letter (q, k, v)
    if mpnet_hits["q"] or mpnet_hits["k"] or mpnet_hits["v"]:
        return [k for k, found in mpnet_hits.items() if found]

    return []


def _apply_lora(backbone_model, lora_r, lora_alpha, lora_dropout,
                freeze_encoder, use_quantization):
    target_modules = _detect_attention_modules(backbone_model)
    
    if not target_modules:
        raise ValueError(
            f"Could not auto-detect attention modules for LoRA in "
            f"{type(backbone_model).__name__}. "
            f"Pass target_modules explicitly or extend _detect_attention_modules()."
        )
    print(f"✅ LoRA target modules: {target_modules}")

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    if not use_quantization:
        backbone_model = _make_peft_compatible(backbone_model)
    backbone_model = get_peft_model(backbone_model, lora_config)
    backbone_model.print_trainable_parameters()
    
    # Preserve compatibility with PEFT input-gradient hooks.
    for module in backbone_model.modules():
        if hasattr(module, "_forward_hooks"):
            hooks_to_remove = [
                k for k, v in module._forward_hooks.items()
                if getattr(v, "__name__", "") == "make_inputs_require_grads"
            ]
            for k in hooks_to_remove:
                del module._forward_hooks[k]

    if freeze_encoder:
        for name, param in backbone_model.named_parameters():
            if not any(s in name.lower() for s in ("lora", "bias")):
                param.requires_grad = False

    return backbone_model


# ---------------------------------------------------------------------------
# Base Lightning module
# ---------------------------------------------------------------------------

class BaseFinetuneClassifier(pl.LightningModule):

    def __init__(self):
        super().__init__()
        self._epoch_buf = {
            "val":  {"preds": [], "labels": []},
            "test": {"preds": [], "labels": []},
        }

    def configure_optimizers(self):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()), lr=self.lr, weight_decay=0.01
        )

    def _reset_epoch_buffers(self, stage):
        if stage in self._epoch_buf:
            self._epoch_buf[stage]["preds"].clear()
            self._epoch_buf[stage]["labels"].clear()

    def _accumulate_epoch(self, stage, preds, labels):
        if stage in self._epoch_buf:
            self._epoch_buf[stage]["preds"].append(preds.detach().argmax(dim=1).cpu())
            self._epoch_buf[stage]["labels"].append(labels.detach().cpu())

    def _compute_epoch_metrics(self, stage):
        buf = self._epoch_buf[stage]
        if not buf["preds"]:
            return
        y_pred = torch.cat(buf["preds"]).numpy()
        y_true = torch.cat(buf["labels"]).numpy()
        acc  = accuracy_score(y_true, y_pred)
        f1m  = f1_score(y_true, y_pred, average="macro",    zero_division=0)
        f1w  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        self.log(f"{stage}_acc",         acc, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_f1_macro",    f1m, prog_bar=True, on_epoch=True, sync_dist=False)
        self.log(f"{stage}_f1_weighted", f1w, prog_bar=True, on_epoch=True, sync_dist=False)

    def on_validation_epoch_start(self):  self._reset_epoch_buffers("val")
    def on_validation_epoch_end(self):    self._compute_epoch_metrics("val")
    def on_test_epoch_start(self):        self._reset_epoch_buffers("test")
    def on_test_epoch_end(self):          self._compute_epoch_metrics("test")

    def _log_metrics(self, preds, labels, loss, stage):
        acc_step = (preds.argmax(dim=1) == labels).float().mean()
        if stage in ("val", "test"):
            self._accumulate_epoch(stage, preds, labels)
        bs = labels.size(0) if labels.dim() > 0 else 1
        self.log(f"{stage}_loss",     loss,     prog_bar=True, on_epoch=True, on_step=True, batch_size=bs)
        self.log(f"{stage}_acc_step", acc_step, prog_bar=False, on_epoch=False, on_step=True, batch_size=bs)
        return loss

    def _build_head(self, hidden_size, num_classes):
        return nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )


# ---------------------------------------------------------------------------
# Image classifier (MuSViT / PaliGemma)
# ---------------------------------------------------------------------------

class ImageClassifier(BaseFinetuneClassifier):
    """
    Unified image classifier for all image encoders.

    Supported encoder_name values: "PaliGemma", "MusViT"

    Notes
    -----
    - MuSViT returns a pooled [B, H] representation.
    - PaliGemma's backbone already projects to 4096 inside the encoder class.
    - If the encoder returns a 4-D feature map [B, C, H, W] (e.g. intermediate layers) we apply adaptive avg pooling before the head.
    """

    def __init__(
        self,
        encoder_name: str,
        num_classes: int,
        lr: float = 3e-5,
        layer_selection: int = -1,
        use_lora: bool = False,
        lora_r: int = 4,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        freeze_encoder: bool = False,
        use_quantization: bool = False,
        qlora_double_quant: bool = True,
        qlora_compute_dtype: str = "auto",
        mtd_mode: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        enc_cfg = ENCODERS[encoder_name]
        backbone_cls = enc_cfg["cls"]

        # PaliGemma: use_quantization is passed separately if needed
        backbone_kwargs = dict(freeze_model=False, layer_selection=layer_selection)
            
        if encoder_name == "MusViT":
            backbone_kwargs["mtd_mode"] = mtd_mode

        self.backbone     = backbone_cls(**backbone_kwargs)
        self.hidden_size  = enc_cfg["hidden_size"]
        self.lr           = lr
        self.encoder_name = encoder_name
        self.to_tensor    = transforms.ToTensor()

        # Processor (get_processor returns image processor for all image models)
        self.processor = self.backbone.get_processor()

        if use_quantization:
            if encoder_name == "PaliGemma":
                self.backbone.vision_tower = _make_peft_compatible(self.backbone.vision_tower)
                self.backbone.vision_tower = prepare_model_for_kbit_training(self.backbone.vision_tower)
                print(f"✅ QLoRA k-bit training prep enabled for {encoder_name}")
            else:
                inner = getattr(self.backbone, "model", None)
                if inner is not None:
                    self.backbone.model = _prepare_qlora(
                        inner,
                        double_quant=qlora_double_quant,
                        compute_dtype=qlora_compute_dtype,
                        model_id=enc_cfg["model_id"],
                    )
                print(f"✅ QLoRA 4-bit quantization enabled for {encoder_name}")

        if use_lora:
            inner = getattr(self.backbone, "model",
                    getattr(self.backbone, "vision_tower", None))
            if inner is not None:
                patched = _apply_lora(inner, lora_r, lora_alpha, lora_dropout,
                                      freeze_encoder, use_quantization)
                if hasattr(self.backbone, "model"):
                    self.backbone.model = patched
                else:
                    self.backbone.vision_tower = patched
            else:
                print(f"⚠️  LoRA: could not find inner model for {encoder_name}")
                
        # Linear-probe baseline: freeze backbone entirely if no LoRA is active
        if freeze_encoder and not use_lora:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"🧊 Backbone frozen (linear-probe baseline) for {encoder_name}")

        self.classifier = self._build_head(self.hidden_size, num_classes)

    def forward(self, pixel_values, patch_mask=None):

        backbone_inputs = {
            "pixel_values": pixel_values
        }

        # Only present for MuSViT + MTD
        if patch_mask is not None:
            backbone_inputs["patch_mask"] = patch_mask

        features = self.backbone(backbone_inputs)

        # Safety: handle 4-D output from intermediate layers
        if features.dim() == 4:
            features = F.adaptive_avg_pool2d(
                features,
                (1, 1)
            )
            features = features.view(
                features.size(0),
                -1
            )

        return self.classifier(features)

    def _shared_step(self, batch, stage):
        images, labels = batch

        # If a dataset returns tensors, convert them back to PIL so each
        # encoder processor can perform its own preprocessing.
        if isinstance(images[0], torch.Tensor):
            import torchvision.transforms.functional as TF
            images = [
                TF.to_pil_image(img)
                for img in images
            ]

        # ----------------------------------------------------------
        # Encoder-specific preprocessing
        #
        # Normal encoders:
        #     {"pixel_values": ...}
        #
        # MuSViT + MTD:
        #     {
        #         "pixel_values": ...,
        #         "patch_mask": ...
        #     }
        # ----------------------------------------------------------
        processed = self.processor(
            images=list(images),
            return_tensors="pt",
        )

        pixel_values = processed["pixel_values"].to(self.device)

        # Only exists for MuSViT + MTD
        patch_mask = processed.get("patch_mask", None)

        if patch_mask is not None:
            patch_mask = patch_mask.to(self.device)

        labels = torch.as_tensor(
            labels,
            dtype=torch.long,
            device=self.device,
        )

        logits = self(
            pixel_values,
            patch_mask=patch_mask
        )

        loss = F.cross_entropy(
            logits,
            labels
        )

        return self._log_metrics(
            logits,
            labels,
            loss,
            stage
        )

    def training_step(self, batch, batch_idx): return self._shared_step(batch, "train")
    def validation_step(self, batch, batch_idx): return self._shared_step(batch, "val")
    def test_step(self, batch, batch_idx): return self._shared_step(batch, "test")


# ---------------------------------------------------------------------------
# Generic Audio Classifier  (MERT · Whisper · Wav2Vec2)
# ---------------------------------------------------------------------------

# Input key and sample rate vary per model
_AUDIO_META = {
    "MERT":     {"input_key": "input_values",   "sample_rate": 24_000},
    "Whisper":  {"input_key": "input_features",  "sample_rate": 16_000},
    "Wav2Vec2": {"input_key": "input_values",   "sample_rate": 16_000},
}


class AudioClassifier(BaseFinetuneClassifier):
    """
    Unified audio classifier for MERT, Whisper, and Wav2Vec2.

    Key differences handled internally:
    - MERT    : 24 kHz,  input_values  (raw waveform)
    - Whisper : 16 kHz,  input_features (log-mel spectrogram built by processor)
    - Wav2Vec2: 16 kHz,  input_values  (raw waveform)
    """

    def __init__(
        self,
        encoder_name: str,
        num_classes: int,
        lr: float = 3e-5,
        layer_selection: int = -1,
        use_lora: bool = False,
        lora_r: int = 4,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        freeze_encoder: bool = False,
        use_quantization: bool = False,
        qlora_double_quant: bool = True,
        qlora_compute_dtype: str = "auto",
    ):
        super().__init__()
        self.save_hyperparameters()

        enc_cfg      = ENCODERS[encoder_name]
        backbone_cls = enc_cfg["cls"]
        meta         = _AUDIO_META[encoder_name]

        self.encoder_name = encoder_name
        self.target_sr    = meta["sample_rate"]
        self.input_key    = meta["input_key"]
        self.lr           = lr

        backbone_kwargs = dict(freeze_model=False, layer_selection=layer_selection)
        if encoder_name == "MERT":
            backbone_kwargs["use_quantization"] = use_quantization

        self.backbone    = backbone_cls(**backbone_kwargs)
        self.processor   = self.backbone.get_processor()
        self.hidden_size = enc_cfg["hidden_size"]

        if use_quantization:
            if encoder_name == "Whisper":
                from transformers import WhisperForConditionalGeneration
                bnb_cfg = _make_bnb_config(double_quant=qlora_double_quant,
                                            compute_dtype=qlora_compute_dtype)
                q_full = WhisperForConditionalGeneration.from_pretrained(
                    enc_cfg["model_id"],
                    device_map=_resolve_single_device_map(),
                    quantization_config=bnb_cfg,
                )
                supports_gc = getattr(q_full.model.encoder, "supports_gradient_checkpointing", False)
                q_full = prepare_model_for_kbit_training(
                    q_full, use_gradient_checkpointing=supports_gc
                )
                self.backbone.encoder = _make_peft_compatible(q_full.model.encoder)
                del q_full
                torch.cuda.empty_cache()
            else:
                inner = getattr(self.backbone, "model",
                        getattr(self.backbone, "encoder", None))
                if inner is not None:
                    patched = _prepare_qlora(inner, double_quant=qlora_double_quant,
                                            compute_dtype=qlora_compute_dtype,
                                            model_id=enc_cfg["model_id"])
                    if hasattr(self.backbone, "model"):
                        self.backbone.model = patched
                    else:
                        self.backbone.encoder = patched
            print(f"✅ QLoRA 4-bit quantization enabled for {encoder_name}")

        if use_lora:
            inner = getattr(self.backbone, "model",
                    getattr(self.backbone, "encoder", None))
            if inner is not None:
                patched = _apply_lora(inner, lora_r, lora_alpha, lora_dropout,
                                      freeze_encoder, use_quantization)
                if hasattr(self.backbone, "model"):
                    self.backbone.model = patched
                else:
                    self.backbone.encoder = patched
                    
        # Linear-probe baseline: freeze backbone entirely if no LoRA is active
        if freeze_encoder and not use_lora:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"🧊 Backbone frozen (linear-probe baseline) for {encoder_name}")

        self.classifier = self._build_head(self.hidden_size, num_classes)

    def _preprocess_audio(self, sample):
        """
        Resample + normalize waveforms, then run through the feature extractor.
        Returns a dict ready to pass to the backbone.
        """
        waveforms, srs = zip(*sample)
        waveforms_rs = [
            resample_audio(w.cpu(), sr, self.target_sr).numpy().squeeze(0)
            for w, sr in zip(waveforms, srs)
        ]
        # Pad to same length
        max_len       = max(len(wf) for wf in waveforms_rs)
        waveforms_rs  = [np.pad(wf, (0, max_len - len(wf))) for wf in waveforms_rs]
        # Normalize
        waveforms_rs  = [(wf - np.mean(wf)) / (np.std(wf) + 1e-6) for wf in waveforms_rs]

        if any(np.isnan(wf).any() or np.isinf(wf).any() for wf in waveforms_rs):
            print("❌ NaN or Inf in waveforms — check resample_audio output.")

        if self.encoder_name == "Wav2Vec2":
            MAX_SAMPLES = 16_000 * 180  # 60 segundos a 16kHz
            waveforms_rs = [wf[:MAX_SAMPLES] if len(wf) > MAX_SAMPLES else wf for wf in waveforms_rs]

        # Feature extractor arguments differ slightly per model
        if self.encoder_name == "Whisper":
            # WhisperFeatureExtractor expects raw_speech kwarg
            inputs = self.processor(
                waveforms_rs,
                sampling_rate=self.target_sr,
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                waveforms_rs,
                sampling_rate=self.target_sr,
                return_tensors="pt",
                return_attention_mask=False,
            )
        return inputs

    def forward(self, inputs):
        features = self.backbone(inputs)

        # Cast to classifier dtype (handles AMP / quantized models)
        target_dtype = next(self.classifier.parameters()).dtype
        features = features.to(dtype=target_dtype)

        return self.classifier(features)

    def _shared_step(self, batch, stage):
        sample, labels = batch
        inputs = self._preprocess_audio(sample)

        # Move & cast tensors
        target_dtype = next(self.parameters()).dtype
        inputs = {k: v.to(device=self.device, dtype=target_dtype) for k, v in inputs.items()}

        labels = torch.tensor(labels, dtype=torch.long).to(self.device)
        logits = self(inputs)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print("❌ NaN or Inf in logits!")

        loss = F.cross_entropy(logits, labels)
        return self._log_metrics(logits, labels, loss, stage)

    def training_step(self, batch, batch_idx): return self._shared_step(batch, "train")
    def validation_step(self, batch, batch_idx): return self._shared_step(batch, "val")
    def test_step(self, batch, batch_idx): return self._shared_step(batch, "test")


# ---------------------------------------------------------------------------
# Generic Text / Symbolic Classifier  (RoBERTa · GraphCodeBERT · SentenceTransformer)
# ---------------------------------------------------------------------------

class TextClassifier(BaseFinetuneClassifier):
    """
    Unified text classifier for RoBERTa, GraphCodeBERT, SentenceTransformer.

    All three share the same tokenizer API and forward interface:
        input_ids + attention_mask → [B, H]

    The only difference is that SentenceTransformer uses attention-mask–
    weighted mean pooling (handled inside its forward method), while the
    others use plain mean pooling — all transparent to this classifier.
    """

    def __init__(
        self,
        encoder_name: str,
        num_classes: int,
        lr: float = 1e-5,
        layer_selection: int = -1,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        freeze_encoder: bool = False,
        use_quantization: bool = False,
        qlora_double_quant: bool = True,
        qlora_compute_dtype: str = "auto",
    ):
        super().__init__()
        self.save_hyperparameters()

        enc_cfg      = ENCODERS[encoder_name]
        backbone_cls = enc_cfg["cls"]

        self.encoder_name = encoder_name
        self.lr           = lr

        self.backbone    = backbone_cls(freeze_model=False, layer_selection=layer_selection)
        self.tokenizer   = self.backbone.get_tokenizer()
        self.hidden_size = enc_cfg["hidden_size"]

        if use_quantization:
            self.backbone.model = _prepare_qlora(
                self.backbone.model,
                double_quant=qlora_double_quant,
                compute_dtype=qlora_compute_dtype,
            )
            print(f"✅ QLoRA 4-bit quantization enabled for {encoder_name}")

        if use_lora:
            self.backbone.model = _apply_lora(
                self.backbone.model, lora_r, lora_alpha, lora_dropout,
                freeze_encoder, use_quantization,
            )
            
        # Linear-probe baseline: freeze backbone entirely if no LoRA is active
        if freeze_encoder and not use_lora:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"🧊 Backbone frozen (linear-probe baseline) for {encoder_name}")

        self.classifier = self._build_head(self.hidden_size, num_classes)

    def forward(self, x):
        features = self.backbone({
            "input_ids":      x["input_ids"],
            "attention_mask": x["attention_mask"],
        })
        return self.classifier(features)

    def _shared_step(self, batch, stage):
        sequences, labels = batch
        tokenized = self.tokenizer(
            list(sequences),
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        labels = torch.tensor(labels, dtype=torch.long).to(self.device)
        logits = self(tokenized)
        loss   = F.cross_entropy(logits, labels)
        return self._log_metrics(logits, labels, loss, stage)

    def training_step(self, batch, batch_idx): return self._shared_step(batch, "train")
    def validation_step(self, batch, batch_idx): return self._shared_step(batch, "val")
    def test_step(self, batch, batch_idx): return self._shared_step(batch, "test")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_MODALITY_TO_CLASSIFIER = {
    "image": ImageClassifier,
    "audio": AudioClassifier,
    "score": TextClassifier,
}


def get_model(encoder_name: str, num_classes: int, **kwargs):
    """
    Instantiate the right classifier for a given encoder.

    Parameters
    ----------
    encoder_name : str
        One of the keys in ENCODERS (e.g. "MusViT", "Whisper", "GraphCodeBERT").
    num_classes  : int
    **kwargs     : forwarded to the classifier __init__
    """
    if encoder_name not in ENCODERS:
        raise ValueError(
            f"Unknown encoder '{encoder_name}'. "
            f"Choose from: {list(ENCODERS.keys())}"
        )
    modality   = ENCODERS[encoder_name]["modality"]
    cls        = _MODALITY_TO_CLASSIFIER[modality]
    return cls(encoder_name=encoder_name, num_classes=num_classes, **kwargs)


# ---------------------------------------------------------------------------
# CUDA memory monitor callback
# ---------------------------------------------------------------------------

class CudaMemoryMonitor(pl.Callback):

    def __init__(self, time_weighted_avg: bool = False):
        self.peak_allocated_gb  = 0.0
        self.peak_reserved_gb   = 0.0
        self._sum_alloc_bytes   = 0
        self._sum_res_bytes     = 0
        self._num_samples       = 0
        self.epoch_avg_alloc_gb = []
        self.epoch_avg_res_gb   = []
        self._epoch_sum_alloc   = 0
        self._epoch_sum_res     = 0
        self._epoch_samples     = 0
        self.time_weighted_avg  = time_weighted_avg
        self._tw_sum_alloc      = 0.0
        self._tw_sum_res        = 0.0
        self._tw_total_time     = 0.0
        self._last_t            = None

    @staticmethod
    def _to_gb(x): return x / (1024 ** 3)

    def on_train_start(self, trainer, pl_module):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(pl_module.device)
        self._sum_alloc_bytes = self._sum_res_bytes = self._num_samples = 0
        self._tw_sum_alloc = self._tw_sum_res = self._tw_total_time = 0.0
        self._last_t = time.perf_counter() if self.time_weighted_avg else None

    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_sum_alloc = self._epoch_sum_res = self._epoch_samples = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not torch.cuda.is_available():
            return
        d = pl_module.device
        a = torch.cuda.memory_allocated(d)
        r = torch.cuda.memory_reserved(d)
        self._sum_alloc_bytes += a
        self._sum_res_bytes   += r
        self._num_samples     += 1
        self._epoch_sum_alloc += a
        self._epoch_sum_res   += r
        self._epoch_samples   += 1
        if self.time_weighted_avg:
            now = time.perf_counter()
            dt  = max(0.0, now - (self._last_t or now))
            self._tw_sum_alloc  += a * dt
            self._tw_sum_res    += r * dt
            self._tw_total_time += dt
            self._last_t = now

    def on_train_epoch_end(self, trainer, pl_module):
        if torch.cuda.is_available() and self._epoch_samples > 0:
            ea = self._to_gb(self._epoch_sum_alloc / self._epoch_samples)
            er = self._to_gb(self._epoch_sum_res   / self._epoch_samples)
            self.epoch_avg_alloc_gb.append(ea)
            self.epoch_avg_res_gb.append(er)
            pl_module.log("epoch_avg_mem_alloc_gb",    ea, prog_bar=False, on_epoch=True)
            pl_module.log("epoch_avg_mem_reserved_gb", er, prog_bar=False, on_epoch=True)

    def on_train_end(self, trainer, pl_module):
        if torch.cuda.is_available():
            torch.cuda.synchronize(pl_module.device)
            self.peak_allocated_gb = self._to_gb(torch.cuda.max_memory_allocated(pl_module.device))
            self.peak_reserved_gb  = self._to_gb(torch.cuda.max_memory_reserved(pl_module.device))
        n = max(1, self._num_samples)
        self.avg_allocated_gb = self._to_gb(self._sum_alloc_bytes / n)
        self.avg_reserved_gb  = self._to_gb(self._sum_res_bytes   / n)
        if self.time_weighted_avg and self._tw_total_time > 0:
            self.time_weighted_alloc_gb = self._to_gb(self._tw_sum_alloc / self._tw_total_time)
            self.time_weighted_res_gb   = self._to_gb(self._tw_sum_res   / self._tw_total_time)
        else:
            self.time_weighted_alloc_gb = self.time_weighted_res_gb = None


# ---------------------------------------------------------------------------
# Main fine-tuning entry point
# ---------------------------------------------------------------------------

def run_finetuning(
    encoder_name: str,
    label_type: str,
    ds_dir: str = "triscore",
    batch_size: int = 4,
    num_workers: int = 11,
    max_epochs: int = 50,
    freeze_encoder: bool = True,
    layer_selection: int = -1,
    lr: float = None,
    ds_name: str = "triscore",
    balance_dataset: bool = False,
    use_lora: bool = False,
    use_qlora: bool = False,
    lora_r: int = 4,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    bnb_double_quant: bool = True,
    bnb_compute_dtype: str = "auto",
    debug_dataloader: bool = False,
    use_wandb: bool = False,
):
    """
    Run fine-tuning for any encoder in the ENCODERS registry.

    Parameters
    ----------
    encoder_name : str
        Key from ENCODERS, e.g. "MusViT", "Whisper", "SentenceTransformer".
    label_type   : str
        Label column to predict.
    All other parameters are identical to the previous API.
    """
    modality = ENCODERS[encoder_name]["modality"]
    print(f"🔧 Fine-tuning  encoder={encoder_name}  modality={modality}  label={label_type}")
    print(f"📐 layer_selection={layer_selection}")

    dm = DataModule(
        root_dir=ds_dir,
        label_type=label_type,
        input_modality=modality,
        encoder_name=encoder_name,
        batch_size=batch_size,
        num_workers=num_workers,
        ds_name=ds_name,
        return_tensor=True,
        augmentations=None,
        balanced_dataset=balance_dataset,
        tiny=debug_dataloader,
    )
    dm.setup("fit")

    num_classes  = dm.get_num_classes()
    quantization = use_qlora
    effective_lora = bool(use_lora or use_qlora)

    model_kwargs = dict(
        freeze_encoder=freeze_encoder,
        layer_selection=layer_selection,
        use_lora=effective_lora,
        use_quantization=quantization,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        qlora_double_quant=bnb_double_quant,
        qlora_compute_dtype=bnb_compute_dtype,
    )
    if lr is not None:
        model_kwargs["lr"] = lr
        
    if encoder_name == "MusViT":
        model_kwargs["mtd_mode"] = (str(ds_name).lower() == "mtd")

    model = get_model(encoder_name, num_classes, **model_kwargs)

    # Precision
    want_bf16       = (bnb_compute_dtype == "bf16") or \
                      (bnb_compute_dtype == "auto" and torch.cuda.is_bf16_supported())
    trainer_precision = "bf16-mixed" if want_bf16 else "16-mixed"

    # Run tag for checkpoints / W&B
    run_tag = (
        f"{encoder_name}-{label_type}-{ds_name}"
        f"-{'qlora' if use_qlora else 'lora' if effective_lora else 'full'}"
        f"-r{lora_r}-a{lora_alpha}-d{lora_dropout}"
    )

    if freeze_encoder and not effective_lora:
        run_tag = f"{encoder_name}-{label_type}-{ds_name}-lp"

    if use_wandb:
        wandb_logger = WandbLogger(project="VisionDocs-WACVW2027", name=run_tag)
        wandb_logger.experiment.config.update({
            "encoder":        encoder_name,
            "modality":       modality,
            "label_type":     label_type,
            "dataset":        ds_name,
            "balance_dataset": balance_dataset,
            "freeze_encoder": freeze_encoder,
            "layer_selection": layer_selection,
            "use_lora":       effective_lora,
            "use_qlora":      use_qlora,
            "lora_r":         lora_r,
            "lora_alpha":     lora_alpha,
            "lora_dropout":   lora_dropout,
            "batch_size":     batch_size,
            "num_workers":    num_workers,
            "max_epochs":     max_epochs,
            "learning_rate":  lr,
        })
        wandb_logger.experiment.watch(model, log="all", log_freq=100)
        loggers = [wandb_logger]
    else:
        os.environ["WANDB_MODE"] = "disabled"
        loggers = False

    weights_dir = (
        f"weights_balanced/{encoder_name}" if balance_dataset
        else f"weights/{encoder_name}"
    )

    early_stop = EarlyStopping(monitor="val_f1_macro", patience=25, mode="max", verbose=False)
    checkpoint = ModelCheckpoint(
        dirpath=weights_dir,
        monitor="val_f1_macro",
        mode="max",
        save_top_k=1,
        save_weights_only=True,
        filename=f"{run_tag}-best",
    )
    mem_cb = CudaMemoryMonitor(time_weighted_avg=False)

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        check_val_every_n_epoch=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=trainer_precision if torch.cuda.is_available() else 32,
        callbacks=[early_stop, checkpoint, mem_cb],
        logger=loggers,
    )

    trainer.fit(model, dm)

    # Memory stats (training only)
    if torch.cuda.is_available():
        peak_mem_alloc    = mem_cb.peak_allocated_gb
        peak_mem_res      = mem_cb.peak_reserved_gb
        avg_mem_alloc     = mem_cb.avg_allocated_gb
        avg_mem_res       = mem_cb.avg_reserved_gb
        epoch_avg_alloc   = mem_cb.epoch_avg_alloc_gb
        epoch_avg_res     = mem_cb.epoch_avg_res_gb
    else:
        peak_mem_alloc = peak_mem_res = avg_mem_alloc = avg_mem_res = 0.0
        epoch_avg_alloc = epoch_avg_res = []

    # Load best checkpoint and test
    best_path  = checkpoint.best_model_path
    print(f"🧩 Loading best checkpoint: {best_path}")
    best_model = type(model).load_from_checkpoint(best_path, strict=False)

    dm.setup("test")
    test_results = trainer.test(model=best_model, datamodule=dm, ckpt_path=None)
    test_metrics = test_results[0] if test_results else {}

    return {
        "encoder":                  encoder_name,
        "modality":                 modality,
        "test_f1_weighted":         test_metrics.get("test_f1_weighted", 0.0),
        "test_f1_macro":            test_metrics.get("test_f1_macro",    0.0),
        "test_acc":                 test_metrics.get("test_acc",         0.0),
        "n_epochs":                 int(trainer.current_epoch),
        "peak_memory_alloc_gb":     peak_mem_alloc,
        "peak_memory_reserved_gb":  peak_mem_res,
        "avg_memory_alloc_gb":      avg_mem_alloc,
        "avg_memory_reserved_gb":   avg_mem_res,
        "epoch_avg_reserved_gb":    epoch_avg_res,
        "precision":                trainer_precision,
    }