import os
import argparse
from pytorch_lightning import seed_everything

from utils.helpers import load_experiment_config, load_parameters_config
from utils.models_finetuning import run_finetuning

# Encoders disponibles agrupados por modality (solo informativo para el help)
_IMAGE_ENCODERS    = ["PaliGemma", "MusViT"]
_AUDIO_ENCODERS    = ["MERT", "Whisper", "Wav2Vec2"]
_SYMBOLIC_ENCODERS = ["RoBERTa", "GraphCodeBERT", "SentenceTransformer"]
_ALL_ENCODERS      = _IMAGE_ENCODERS + _AUDIO_ENCODERS + _SYMBOLIC_ENCODERS


def main(
    dataset_name, encoder_name, label_type, experiment_id,
    balanced_dataset, use_lora, use_qlora, linear_probe,
    batch_size=4, num_workers=8,
    lora_r=4, lora_alpha=16, lora_dropout=0.1,
    bnb_double_quant=True, bnb_compute_dtype="auto",
    debug_dataloader=False, use_wandb=False, max_epochs=50,
):
    datasets_dirs = {
        "mtd":     os.environ.get("MTD_ROOT", "data/MTD_KERN"),
        "triscore": os.environ.get("TRISCORE_ROOT", "data/TriScore"),
    }
    dataset_dir    = datasets_dirs[dataset_name]
    effective_lora = bool(use_lora or use_qlora)
    freeze_encoder = bool(linear_probe or effective_lora)

    print(
        f"🚀 Starting fine-tuning for {dataset_name.upper()} | "
        f"Encoder: {encoder_name} | Label: {label_type} | "
        f"LoRA: {effective_lora} | QLoRA: {use_qlora} | Linear-probe: {linear_probe} | "
    )

    config          = load_experiment_config(experiment_id)
    layer_selection = load_parameters_config().get("layer_selection", -1)
    
    if encoder_name == "MusViT" and linear_probe:
        lr = 3e-4
    else:
        lr = 1e-5

    metrics = run_finetuning(
        encoder_name=encoder_name,
        label_type=label_type,
        ds_dir=dataset_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        max_epochs=max_epochs,
        freeze_encoder=freeze_encoder,
        layer_selection=layer_selection,
        lr=lr,
        ds_name=dataset_name,
        balance_dataset=balanced_dataset,
        use_lora=effective_lora,
        use_qlora=use_qlora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bnb_double_quant=bnb_double_quant,
        bnb_compute_dtype=bnb_compute_dtype,
        debug_dataloader=debug_dataloader,
        use_wandb=use_wandb,
    )

    print("✅ Fine-tuning completed. Metrics:")
    for key, value in metrics.items():
        print(f"   {key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune image/audio/symbolic encoders on MTD/TriScore",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--dataset", type=str, required=True,
        choices=["mtd", "triscore"],
        help="Dataset name.",
    )
    parser.add_argument(
        "--encoder", type=str, required=True,
        choices=_ALL_ENCODERS,
        metavar="ENCODER",
        help=(
            "Encoder to fine-tune. Options:\n"
            f"  image:    {_IMAGE_ENCODERS}\n"
            f"  audio:    {_AUDIO_ENCODERS}\n"
            f"  symbolic: {_SYMBOLIC_ENCODERS}"
        ),
    )
    parser.add_argument(
        "--label_type", type=str, required=True,
        help="Label column to predict (e.g. composer, genre, instruments).",
    )
    parser.add_argument(
        "--experiment_id", type=int, required=True, choices=[1, 2, 3, 4],
        help="Experiment ID to load YAML config.",
    )

    # Optional flags
    parser.add_argument("--balanced_dataset", action="store_true",
                        help="Use a balanced training dataset.")
    parser.add_argument("--use_lora",  action="store_true",
                        help="Enable LoRA (parameter-efficient fine-tuning).")
    parser.add_argument("--use_qlora", action="store_true",
                        help="Enable QLoRA (4-bit quantized LoRA).")
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument("--num_workers",  type=int,   default=8)
    parser.add_argument("--max_epochs",   type=int,   default=50)
    parser.add_argument("--debug_dataloader", action="store_true",
                        help="Use tiny dataset subsets for quick debugging.")
    parser.add_argument("--wandb", dest="use_wandb", action="store_true",
                        help="Enable optional Weights & Biases logging.")
    parser.add_argument("--no_wandb", dest="use_wandb", action="store_false",
                        help="Disable Weights & Biases logging (default).")
    parser.set_defaults(use_wandb=False)

    # LoRA / QLoRA hyperparams
    parser.add_argument("--lora_r",          type=int,   default=4)
    parser.add_argument("--lora_alpha",      type=int,   default=16)
    parser.add_argument("--lora_dropout",    type=float, default=0.1)
    parser.add_argument("--bnb_double_quant", action="store_true",
                        help="Double quantization for QLoRA.")
    parser.add_argument("--bnb_compute_dtype", type=str, default="auto",
                        choices=["auto", "bf16", "fp16"],
                        help="Compute dtype for QLoRA.")
    
    parser.add_argument("--linear_probe", action="store_true",
                        help="Freeze the encoder entirely and only train the classifier head "
                        "(reports the frozen-encoder baseline).")

    args = parser.parse_args()
    seed_everything(42)

    main(
        dataset_name=args.dataset,
        encoder_name=args.encoder,
        label_type=args.label_type,
        experiment_id=args.experiment_id,
        balanced_dataset=args.balanced_dataset,
        use_lora=args.use_lora,
        use_qlora=args.use_qlora,
        linear_probe=args.linear_probe,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bnb_double_quant=args.bnb_double_quant,
        bnb_compute_dtype=args.bnb_compute_dtype,
        debug_dataloader=args.debug_dataloader,
        use_wandb=args.use_wandb,
        max_epochs=args.max_epochs,
    )