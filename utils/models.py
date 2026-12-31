from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import (
    AutoModel,
    AutoConfig,
    AutoTokenizer,
    AutoFeatureExtractor,
    ViTModel,
    Wav2Vec2FeatureExtractor,
    WhisperModel,
    WhisperFeatureExtractor,
)


# =============================================================================
# IMAGE ENCODERS
# =============================================================================

class PaliGemma(nn.Module):
    """
    PaliGemma2-3B vision encoder (SigLIP ViT-So400M/14)
    google/paligemma2-3b-pt-896 — hidden_size declared as 4096 (LM dim)

    Strategy
    --------
    We extract ONLY the vision tower (SigLIP encoder, ~400 M params, real
    hidden dim = 1152) and project linearly to 4096 to match the declared
    hidden_size in the ENCODERS dict.  This avoids loading the 3 B LM head
    and keeps GPU memory manageable.

    Input : dict {"pixel_values": Tensor[B, 3, 896, 896]}
    Output: Tensor[B, 4096]

    Requirements
    ------------
        pip install transformers>=4.41 accelerate
        The model requires accepting the HuggingFace licence.
    """
    MODEL_ID   = "google/paligemma2-3b-pt-896"
    VISION_DIM = 1152   # SigLIP So400M hidden size
    PROJ_DIM   = 4096   # target hidden_size (matches ENCODERS dict)

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        from transformers import PaliGemmaForConditionalGeneration

        # Load full model in low-memory mode, then discard LM head
        full = PaliGemmaForConditionalGeneration.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="cpu",          # caller moves to GPU via .to(device)
        )
        self.vision_tower = full.vision_tower          # SigLIP encoder
        del full                                        # free LM weights
        torch.cuda.empty_cache()

        self.hidden_size = self.PROJ_DIM
        self.num_layers  = self.vision_tower.vision_model.config.num_hidden_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.vision_tower.parameters():
                p.requires_grad = False

        if hasattr(self.vision_tower, "gradient_checkpointing_enable"):
            self.vision_tower.gradient_checkpointing_enable()

        # Linear projection from SigLIP dim → declared hidden_size
        self.proj = nn.Linear(self.VISION_DIM, self.PROJ_DIM)

    def get_processor(self):
        """
        Returns only the image processor part of the PaliGemma processor.
        Callers should NOT pass text tokens — only pixel_values.
        """
        from transformers import AutoProcessor as _AP
        proc = _AP.from_pretrained(self.MODEL_ID)
        # Wrap so callers can call processor(images=...) and get pixel_values
        return proc.image_processor

    def forward(self, args):
        """
        args: dict with key "pixel_values" — Tensor[B, 3, 896, 896]
        """
        outputs = self.vision_tower(
            pixel_values=args["pixel_values"],
            output_hidden_states=True,
        )
        if self.layer_selection == -1:
            x = outputs.last_hidden_state   # [B, seq, 1152]
        else:
            x = outputs.hidden_states[self.layer_selection]  # [B, seq, 1152]

        x = x.mean(dim=1)          # [B, 1152]  — mean pool over patches
        x = self.proj(x)           # [B, 4096]
        return x



class MusViTProcessor:
    """
    Processor for MuSViT.

    Modes
    -----
    mtd_mode=False:
        Original TriScore behaviour:
        - Direct resize to 1024x1024
        - ToTensor
        - No patch mask

    mtd_mode=True:
        MTD fragment behaviour:
        - Preserve aspect ratio
        - Resize to fit inside 1024x1024
        - Pad remaining area with white
        - Generate a mask identifying valid (non-padding) patches
    """

    def __init__(
        self,
        size=(1024, 1024),
        patch_size=16,
        mtd_mode=False
    ):
        self.target_h, self.target_w = size
        self.patch_size = patch_size
        self.mtd_mode = mtd_mode

        self.grid_h = self.target_h // patch_size
        self.grid_w = self.target_w // patch_size

        # Original TriScore transform
        self.triscore_transform = T.Compose([
            T.Resize(size),
            T.ToTensor(),
        ])

        self.to_tensor = T.ToTensor()

    def __call__(self, images, return_tensors="pt"):
        if not isinstance(images, (list, tuple)):
            images = [images]

        # ==============================================================
        # TRISCORE: preserve original behaviour
        # ==============================================================
        if not self.mtd_mode:
            processed = []

            for img in images:
                img = img.convert("RGB")
                img = self.triscore_transform(img)
                processed.append(img)

            return {
                "pixel_values": torch.stack(processed)
            }

        # ==============================================================
        # MTD: preserve aspect ratio + padding + patch mask
        # ==============================================================
        processed = []
        patch_masks = []

        for img in images:
            img = img.convert("RGB")

            original_w, original_h = img.size

            # ----------------------------------------------------------
            # Resize while preserving aspect ratio
            # ----------------------------------------------------------
            scale = min(
                self.target_w / original_w,
                self.target_h / original_h
            )

            new_w = max(1, round(original_w * scale))
            new_h = max(1, round(original_h * scale))

            img = img.resize(
                (new_w, new_h),
                Image.Resampling.LANCZOS
            )

            # ----------------------------------------------------------
            # White 1024x1024 canvas
            #
            # Image is placed at top-left so valid patches form a
            # contiguous rectangular region:
            #
            #   [ score score score ]
            #   [ score score score ]
            #   [ padding ..........]
            #
            # ----------------------------------------------------------
            canvas = Image.new(
                "RGB",
                (self.target_w, self.target_h),
                color=(255, 255, 255)
            )

            canvas.paste(img, (0, 0))

            processed.append(self.to_tensor(canvas))

            # ----------------------------------------------------------
            # Compute valid patch mask
            #
            # MuSViT patch size = 16
            # 1024 / 16 = 64
            # => 64 x 64 = 4096 patches
            #
            # ceil() is implemented using integer arithmetic so that
            # partially occupied patches are considered valid.
            # ----------------------------------------------------------
            valid_cols = (
                new_w + self.patch_size - 1
            ) // self.patch_size

            valid_rows = (
                new_h + self.patch_size - 1
            ) // self.patch_size

            valid_cols = min(valid_cols, self.grid_w)
            valid_rows = min(valid_rows, self.grid_h)

            patch_mask = torch.zeros(
                (self.grid_h, self.grid_w),
                dtype=torch.bool
            )

            patch_mask[:valid_rows, :valid_cols] = True

            # [64, 64] -> [4096]
            patch_masks.append(patch_mask.flatten())

        return {
            "pixel_values": torch.stack(processed),
            "patch_mask": torch.stack(patch_masks)
        }


class MusViT(nn.Module):
    MODEL_ID = "PRAIG/musvit"
    IMAGE_SIZE = (1024, 1024)
    PATCH_SIZE = 16

    def __init__(
        self,
        freeze_model=True,
        layer_selection=-1,
        mtd_mode=False
    ):
        super().__init__()

        self.mtd_mode = mtd_mode

        self.model = ViTModel.from_pretrained(
            self.MODEL_ID,
            trust_remote_code=True,
            add_pooling_layer=False,
        )

        self.hidden_size = self.model.config.hidden_size
        self.num_layers = self.model.config.num_hidden_layers

        assert (
            layer_selection == -1
            or 0 <= layer_selection < self.num_layers
        )

        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

    def get_processor(self):
        return MusViTProcessor(
            size=self.IMAGE_SIZE,
            patch_size=self.PATCH_SIZE,
            mtd_mode=self.mtd_mode
        )

    def forward(self, args):
        need_hidden_states = self.layer_selection != -1

        outputs = self.model(
            pixel_values=args["pixel_values"],
            output_hidden_states=need_hidden_states,
        )

        # --------------------------------------------------------------
        # Select transformer layer
        # --------------------------------------------------------------
        if self.layer_selection == -1:
            hidden = outputs.last_hidden_state
        else:
            # +1 because hidden_states[0] corresponds to embeddings
            hidden = outputs.hidden_states[
                self.layer_selection + 1
            ]

        # MuSViT:
        # 1 CLS + 64*64 patch tokens = 4097
        if hidden.shape[1] != 4097:
            raise RuntimeError(
                f"Expected 4097 MusViT tokens, "
                f"got {hidden.shape[1]}"
            )

        # ==============================================================
        # TRISCORE
        #
        # EXACTLY the original behaviour:
        # mean over CLS + all 4096 patches
        # ==============================================================
        if not self.mtd_mode:
            return hidden.mean(dim=1)

        # ==============================================================
        # MTD
        #
        # Remove CLS and mean-pool only valid score patches.
        # ==============================================================
        patches = hidden[:, 1:, :]

        # [B, 4096, H]
        patch_mask = args.get("patch_mask", None)

        if patch_mask is None:
            raise RuntimeError(
                "MTD mode requires 'patch_mask' in processor output."
            )

        if patch_mask.shape[1] != patches.shape[1]:
            raise RuntimeError(
                f"Patch mask has {patch_mask.shape[1]} patches, "
                f"but MuSViT produced {patches.shape[1]} patch tokens."
            )

        # [B, 4096] -> [B, 4096, 1]
        mask = patch_mask.unsqueeze(-1).to(
            device=patches.device,
            dtype=patches.dtype
        )

        # Sum only valid patches
        summed = (patches * mask).sum(dim=1)

        # Number of valid patches for each sample
        count = mask.sum(dim=1).clamp(min=1.0)

        # [B, hidden_size]
        pooled = summed / count

        return pooled

# =============================================================================
# AUDIO ENCODERS
# =============================================================================

class MERT(nn.Module):
    """
    MERT-v1-330M music encoder
    m-a-p/MERT-v1-330M — hidden_size=1024, sample_rate=24000
    Input : dict {"input_values": Tensor[B, T]}
    Output: Tensor[B, 1024]
    """
    MODEL_ID     = "m-a-p/MERT-v1-330M"
    SAMPLE_RATE  = 24_000

    def __init__(self, freeze_model=True, layer_selection=-1, use_quantization=False):
        super().__init__()
        config = AutoConfig.from_pretrained(self.MODEL_ID, trust_remote_code=True)
        if not hasattr(config, "conv_pos_batch_norm"):
            config.conv_pos_batch_norm = False

        self.model = AutoModel.from_pretrained(
            self.MODEL_ID,
            config=config,
            trust_remote_code=True,
        )
        self.hidden_size = self.model.config.hidden_size
        self.num_layers  = self.model.config.num_hidden_layers

        if isinstance(layer_selection, str):
            try:
                layer_selection = int(layer_selection)
            except ValueError:
                pass
        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1)
        self.layer_selection = layer_selection

        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

    def get_processor(self):
        return Wav2Vec2FeatureExtractor.from_pretrained(self.MODEL_ID, trust_remote_code=True)

    def forward(self, args, collect_hidden: bool = False):
        if self.layer_selection == -1 and self.training and not collect_hidden:
            out = self.model(**args, output_hidden_states=False)
            return out.last_hidden_state.mean(dim=1)

        out = self.model(**args, output_hidden_states=True)
        h = out.hidden_states[self.layer_selection]   # [B, T, H]
        return h.mean(dim=1)                          # [B, H]


class Whisper(nn.Module):
    """
    Whisper-Medium encoder (audio only, no decoder)
    openai/whisper-medium — hidden_size=1024, sample_rate=16000

    Input : dict {"input_features": Tensor[B, 80, 3000]}  (log-mel spectrogram)
    Output: Tensor[B, 1024]

    Notes
    -----
    - WhisperFeatureExtractor resamples to 16 kHz and builds the mel spectrogram.
    - We use only the encoder; the decoder is never instantiated.
    - layer_selection selects among the 24 encoder transformer layers.
    """
    MODEL_ID    = "openai/whisper-medium"
    SAMPLE_RATE = 16_000

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        _full = WhisperModel.from_pretrained(self.MODEL_ID)
        self.encoder = _full.encoder     # only the encoder
        del _full
        torch.cuda.empty_cache()

        self.hidden_size = self.encoder.config.d_model
        self.num_layers  = self.encoder.config.encoder_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.encoder.parameters():
                p.requires_grad = False

        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def get_processor(self):
        return WhisperFeatureExtractor.from_pretrained(self.MODEL_ID)

    def forward(self, args):
        """
        args: dict with "input_features" — Tensor[B, 80, 3000]
        """
        outputs = self.encoder(
            input_features=args["input_features"],
            output_hidden_states=(self.layer_selection != -1),
        )
        if self.layer_selection == -1:
            x = outputs.last_hidden_state   # [B, T', H]
        else:
            x = outputs.hidden_states[self.layer_selection]  # [B, T', H]

        return x.mean(dim=1)   # [B, H]


class Wav2Vec2(nn.Module):
    """
    Wav2Vec2-Large (AudioSet fine-tuned)
    ALM/wav2vec2-large-audioset — hidden_size=1024, sample_rate=16000

    Input : dict {"input_values": Tensor[B, T]}
    Output: Tensor[B, 1024]

    Notes
    -----
    - AutoFeatureExtractor resamples to 16 kHz.
    - layer_selection indexes the transformer layers (0..23 for Large).
    """
    MODEL_ID    = "ALM/wav2vec2-large-audioset"
    SAMPLE_RATE = 16_000

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.hidden_size = self.model.config.hidden_size
        self.num_layers  = self.model.config.num_hidden_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        self.model.config.use_cache = False

    def get_processor(self):
        return AutoFeatureExtractor.from_pretrained(self.MODEL_ID)

    def forward(self, args):
        outputs = self.model(**args, output_hidden_states=True)

        if self.layer_selection == -1:
            x = outputs.last_hidden_state   # [B, T, H]
        else:
            x = outputs.hidden_states[self.layer_selection]  # [B, T, H]

        return x.mean(dim=1)   # [B, H]


# =============================================================================
# SYMBOLIC / TEXT ENCODERS
# =============================================================================

class RoBERTa(nn.Module):
    """
    RoBERTa-Base
    roberta-base — hidden_size=768
    Input : dict {"input_ids": Tensor[B, L], "attention_mask": Tensor[B, L]}
    Output: Tensor[B, 768]
    """
    MODEL_ID = "roberta-base"

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.hidden_size = self.model.config.hidden_size
        self.num_layers  = self.model.config.num_hidden_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.MODEL_ID)

    def forward(self, args):
        outputs = self.model(**args, output_hidden_states=True)
        hidden = torch.stack(outputs.hidden_states)   # [L+1, B, seq, H]
        hidden = hidden.permute(1, 2, 3, 0)           # [B, seq, H, L+1]
        x = hidden[..., self.layer_selection]         # [B, seq, H]
        return x.mean(dim=1)                          # [B, H]


class GraphCodeBERT(nn.Module):
    """
    GraphCodeBERT — code-aware BERT variant
    microsoft/graphcodebert-base — hidden_size=768

    Interface is identical to RoBERTa (same tokenizer API, same forward pass).
    Input : dict {"input_ids": Tensor[B, L], "attention_mask": Tensor[B, L]}
    Output: Tensor[B, 768]
    """
    MODEL_ID = "microsoft/graphcodebert-base"

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.hidden_size = self.model.config.hidden_size
        self.num_layers  = self.model.config.num_hidden_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.MODEL_ID)

    def forward(self, args):
        outputs = self.model(**args, output_hidden_states=True)
        hidden = torch.stack(outputs.hidden_states)   # [L+1, B, seq, H]
        hidden = hidden.permute(1, 2, 3, 0)           # [B, seq, H, L+1]
        x = hidden[..., self.layer_selection]         # [B, seq, H]
        return x.mean(dim=1)                          # [B, H]


class SentenceTransformer(nn.Module):
    """
    Sentence-BERT (all-mpnet-base-v2)
    sentence-transformers/all-mpnet-base-v2 — hidden_size=768

    Uses attention-mask–weighted mean pooling, which is the canonical
    sentence-transformer pooling strategy and gives significantly better
    sentence representations than simple mean pooling.

    Input : dict {"input_ids": Tensor[B, L], "attention_mask": Tensor[B, L]}
    Output: Tensor[B, 768]
    """
    MODEL_ID = "sentence-transformers/all-mpnet-base-v2"

    def __init__(self, freeze_model=True, layer_selection=-1):
        super().__init__()
        self.model = AutoModel.from_pretrained(self.MODEL_ID)
        self.hidden_size = self.model.config.hidden_size
        self.num_layers  = self.model.config.num_hidden_layers

        assert (layer_selection is None
                or 0 <= layer_selection < self.num_layers
                or layer_selection == -1), \
            f"layer_selection must be in [0, {self.num_layers-1}] or -1."
        self.layer_selection = layer_selection

        if freeze_model:
            for p in self.model.parameters():
                p.requires_grad = False

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.MODEL_ID)

    @staticmethod
    def _mean_pooling(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Attention-mask–weighted mean pooling.
        hidden_state  : [B, seq, H]
        attention_mask: [B, seq]
        returns       : [B, H]
        """
        mask = attention_mask.unsqueeze(-1).expand(hidden_state.size()).float()
        summed     = (hidden_state * mask).sum(dim=1)
        count      = mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(summed / count, p=2, dim=1)  # L2-normalize as SBERT does

    def forward(self, args):
        outputs = self.model(**args, output_hidden_states=True)

        if self.layer_selection == -1:
            x = outputs.last_hidden_state            # [B, seq, H]
        else:
            x = outputs.hidden_states[self.layer_selection]  # [B, seq, H]

        return self._mean_pooling(x, args["attention_mask"])  # [B, H]