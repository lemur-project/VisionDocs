import os
import json
import glob
import pandas as pd

import torch
import torchaudio
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

from data_utils.data_preprocessing import preprocess_audio, NUM_FREQ_BINS
from pdf2image import convert_from_path

class MTDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        label_type: str, 
        input_modality: str, 
        partition: str,
        spectrogram_height: int = None,
        balanced_dataset=False,
        oversample=False,
        show_info=False,
        transform_image=None,
        return_tensor=False,
        encoder_name=None,
    ):
        self.root_dir = root_dir
        self.encoder_name = encoder_name  
        
        self.label_type = self.validate_label_type(label_type)
        self.input_modality = self.validate_input_modality(input_modality)
        self.partition = self.validate_partition(partition)
        
        self.metadata = self.load_metadata(root_dir, partition)
        self.balanced_dataset = balanced_dataset
        if self.balanced_dataset:
            self.metadata = self.balance_dataset(self.label_type, oversample, partition)

        # Create label mappings
        self.unique_labels = sorted(self.metadata[self.label_type].unique())
        self.l2i = {label: idx for idx, label in enumerate(self.unique_labels)}
        self.i2l = {idx: label for label, idx in self.l2i.items()}

        # Set image height
        self.spectrogram_height = self.get_spectrogam_height(input_modality, spectrogram_height)
        
        self.return_tensor = return_tensor
        self.transform_image = transform_image
        
        if show_info: self.print_dataset_info()

    # VALIDATTION OF INPUTS ---------------------------------------------------

    def validate_input_modality(self, input_modality):
        if input_modality not in ["audio", "spectrogram", "image", "score"]:
            raise ValueError(f"Invalid input_modality '{input_modality}'. Valid options are ['audio', 'spectrogram', 'image'. 'score'].")
        return input_modality
        
    def validate_label_type(self, label_type):
        if label_type not in ["composer", "ensemble", "instruments"]:
            raise ValueError(f"Invalid label_type '{label_type}'. Valid options are ['ComposerID', 'Ensemble', 'ThemeInstruments'].")
        label_map = {
            "composer": "ComposerID",
            "ensemble": "Ensemble",
            "instruments": "ThemeInstruments"
        }
        return label_map[label_type]

    def validate_partition(self, partition):
        if partition not in ["train", "val", "test"]:
            raise ValueError(f"Invalid partition '{partition}'. Valid options are ['train', 'val', 'test'].")
        return partition
    

    # UTILITY METHODS --------------------------------------------------------

    def get_spectrogam_height(self, input_modality, spectrogram_height):
        if (input_modality == "spectrogram" or input_modality == "all") and spectrogram_height is None:
            spectrogram_height = NUM_FREQ_BINS
        else:
            spectrogram_height = spectrogram_height
        return spectrogram_height
    

    def balance_dataset(self, label_type, oversample, partition):
        metadata = self.metadata
        
        if partition == "train":
            if oversample:
                max_count = metadata[label_type].value_counts().max()
                sampled_list = []
                for cls, group in metadata.groupby(label_type):
                    group_size = len(group)
                    if group_size < max_count:
                        # Calculate how many extra samples needed
                        n_extra = max_count - group_size
                        extra_samples = group.sample(n_extra, replace=True)
                        # Combine original + extra samples
                        balanced_group = pd.concat([group, extra_samples])
                    else:
                        # If class already has max_count, keep all
                        balanced_group = group
                    sampled_list.append(balanced_group)
                metadata_sampled = pd.concat(sampled_list).reset_index(drop=True)
            else:
                # Undersample: make all classes have the same min count
                min_count = metadata[label_type].value_counts().min()
                metadata_sampled = metadata.groupby(label_type).head(min_count).reset_index(drop=True)
            
            return metadata_sampled
        else:
            return metadata
        

    def print_dataset_info(self):
        print(f"Input modality: {self.input_modality}")
        print(f"Label type: {self.label_type}")
        print(f"Number of samples: {len(self.metadata)}")
        print(f"Number of unique {self.label_type}s: {len(self.metadata[self.label_type].unique())}")
        print(f"Unique {self.label_type}s: {self.metadata[self.label_type].unique()}")
        print(f"Number of samples in each class: {self.metadata[self.label_type].value_counts()}")

    
    def get_classes(self):
        return self.metadata[self.label_type].unique()
    
    def load_metadata(self, root_dir, partition):
        meta_dir = os.path.join(root_dir, "data_META")
        meta_files = glob.glob(os.path.join(meta_dir, "*.json"))

        metadata = []
        for meta_file in meta_files:
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                metadata.append({
                    "MTDID": data["MTDID"],
                    "WorkID": data["WorkID"],
                    "WorkTitle": data.get("WorkTitle", "Unknown"),
                    "ComposerID": data["ComposerID"],
                    "ThemeInstruments": data.get("ThemeInstruments", "Unknown"),
                    "Ensemble": data.get("Ensemble", "Unknown"),
                    "Polyphony": data.get("Polyphony", "Unknown"),
                })

        metadata = pd.DataFrame(metadata)
        # get the metadata from the corresponding partition
        partition_file = os.path.join(root_dir, "partitions", self.label_type, f"{partition}.lst")
        if os.path.exists(partition_file):
            with open(partition_file, "r") as f:
                partition_ids = [line.strip() for line in f]
            metadata = metadata[metadata["MTDID"].isin(partition_ids)]
        else:
            raise ValueError(f"Partition file {partition_file} not found, please prepare the dataset first.")
        
        return metadata


    # GETTERS FOR THE DATASET ------------------------------------------------
    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        row = self.metadata.iloc[idx]
        label = self.l2i[row[self.label_type]]

        # MusViT gets the original score image (first PDF page, no canvas).
        # Its own processor will pad-to-square and resize to 1024x1024.
        if self.input_modality == "image" and self.encoder_name == "MusViT":
            sample = self.__getitem_image_musvit__(idx)
        else:
            sample = getattr(self, f"__getitem_{self.input_modality}__")(idx)

        return sample, label

    def __getitem_score__(self, idx):
        row = self.metadata.iloc[idx] 
        krn_path = os.path.join(self.root_dir, "data_SCORE_KERN", f"MTD{row['MTDID']}_{row['ComposerID']}_{row['WorkID']}.krn")
        # open the score file
        with open(krn_path, "r", encoding="utf-8") as f:
            score = f.read()
        # remove line starting with !!! (Comments with the metadata)
        score = "\n".join(line for line in score.splitlines() if not line.startswith("!!!"))
        return score

    def __getitem_audio__(self, idx):
        """Load waveform data for audio modality."""
        row = self.metadata.iloc[idx]
        wav_path = os.path.join(self.root_dir, "data_AUDIO", f"MTD{row['MTDID']}_{row['ComposerID']}_{row['WorkID']}.wav")
        waveform, sr = torchaudio.load(wav_path)
        # Convert waveform to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return waveform, sr
        
    def __getitem_spectrogram__(self, idx):
        row = self.metadata.iloc[idx]
        wav_path = os.path.join(self.root_dir, "data_AUDIO", f"MTD{row['MTDID']}_{row['ComposerID']}_{row['WorkID']}.wav")
        spectrogram = preprocess_audio(wav_path)
        # Resize the spectrogram to the desired height
        if self.spectrogram_height is not None:
            # keep the width
            spectrogram = transforms.Resize((self.spectrogram_height, spectrogram.shape[2]))(spectrogram)
        return spectrogram


    def __getitem_image__(self, idx):
        row = self.metadata.iloc[idx]
        pdf_path = os.path.join(self.root_dir, "data_SCORE_IMG", f"MTD{row['MTDID']}_{row['ComposerID']}_{row['WorkID']}.pdf")
        images = convert_from_path(pdf_path)
        if len(images) > 0:
            image = images[0]  # PIL image

            # --- Document-like canvas size ---
            target_width = 800
            target_height = 1120
            margin_ratio = 0.05  # 5% margin on all sides

            # Compute usable space after applying margin
            usable_width = int(target_width * (1 - 2 * margin_ratio))
            usable_height = int(target_height * (1 - 2 * margin_ratio))

            # Resize preserving aspect ratio to fit inside usable area
            original_width, original_height = image.size
            width_scale = usable_width / original_width
            height_scale = usable_height / original_height
            scale = min(width_scale, height_scale)

            new_width = int(original_width * scale)
            new_height = int(original_height * scale)
            image = image.resize((new_width, new_height), Image.LANCZOS)

            # Create white canvas
            canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))

            # Compute position to paste with margin
            left = (target_width - new_width) // 2
            top = int(target_height * margin_ratio)
            canvas.paste(image, (left, top))
            image = canvas  # still PIL
            
            if self.return_tensor:
                if self.transform_image is not None:
                    image = self.transform_image(image)
                else:
                    image = transforms.ToTensor()(image)
        return image
    
    def __getitem_image_musvit__(self, idx):
        row = self.metadata.iloc[idx]
        pdf_path = os.path.join(
            self.root_dir, "data_SCORE_IMG",
            f"MTD{row['MTDID']}_{row['ComposerID']}_{row['WorkID']}.pdf"
        )
        images = convert_from_path(pdf_path)
        if len(images) == 0:
            raise ValueError(f"No pages found in PDF: {pdf_path}")

        image = images[0].convert("RGB")   # raw PIL, no resize/canvas/tensor

        # No resize, no padding, no canvas, no ToTensor.
        # MusViTProcessor is responsible for all of that.
        return image