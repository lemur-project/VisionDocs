import os
import torch
import torchaudio
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
from PIL import Image
import json

from data_utils.data_preprocessing import preprocess_audio, NUM_FREQ_BINS

class TriScoreDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        input_modality: str,
        label_type: str,
        partition: str,
        spectrogram_height: int = None,
        score_encoding: str = "kern",
        balanced_dataset=False,
        oversample=False,
        show_info=False,
        encoder_name=None,
    ):
        self.root_dir = root_dir
        self.encoder_name = encoder_name

        self.input_modality = self.validate_modality(input_modality)

        self.label_type = self.validate_label(label_type)
        self.validate_score_encoding(score_encoding)
        self.partition = self.validate_partition(partition)

        self.metadata = self.load_metadata(partition)
        self.balanced_dataset = balanced_dataset
        if self.balanced_dataset:
            self.metadata = self.balance_dataset(label_type, oversample, partition)

        # Create label mappings
        self.unique_labels = sorted(self.metadata[label_type].unique())
        self.l2i = {label: idx for idx, label in enumerate(self.unique_labels)}
        self.i2l = {idx: label for label, idx in self.l2i.items()}

        # Set image height
        self.spectrogram_height = self.get_spectrogam_height(input_modality, spectrogram_height)
        if show_info: self.print_dataset_info()
        
    # VALIDATION -----------------------------------------------------------

    def validate_label(self, label_type):
        if label_type not in ["composer", "title", "instruments"]:
            raise ValueError(f"Invalid label_type '{label_type}'. Valid options are: composer, title, instruments.")
        return label_type

    def validate_modality(self, input_modality):
        if input_modality not in ["audio", "spectrogram", "image", "score"]:
            raise ValueError(f"Invalid input_modality '{input_modality}'. Valid options are audio, spectrogram, image, all.")
        return input_modality

    def validate_score_encoding(self, score_encoding):
        if score_encoding not in ["kern"]:
            raise ValueError(f"Invalid score_encoding '{score_encoding}'. Only 'kern' is supported.")
        return score_encoding

    def validate_partition(self, partition):
        if partition not in ["train", "val", "test"]:
            raise ValueError(f"Invalid partition '{partition}'. Valid options are: train, val, test.")
        return partition

    # UTILS ---------------------------------------------------------------

    def get_spectrogam_height(self, input_modality, spectrogram_height):
        if (input_modality == "spectrogram") and spectrogram_height is None:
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
    

    def load_metadata(self, partition):
        # load the partition paths
        partition_file = os.path.join(self.root_dir, "partitions", self.label_type, f"{partition}.lst")
        if not os.path.exists(partition_file):
            raise ValueError(f"Partition file {partition_file} not found, please prepare the dataset first.")
        with open(partition_file, "r", encoding="utf-8") as f:
            paths = [line.strip() for line in f if line.strip()]

        # create a dataframe with the metadata
        metadata = []
        for path in paths:
            # split the path with "_-_" to remove the cut suffix
            root_file_name = path.split("_-_")[0]
            # get the metadata file
            metadata_file = os.path.join(self.root_dir, f"{root_file_name}.json")
            with open(metadata_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if self.label_type == "instruments": data[self.label_type] = data[self.label_type][0]
                data["file_path"] = path
                metadata.append(data)
        return pd.DataFrame(metadata)


    def __len__(self):
        return len(self.metadata)
    
    # DATA LOADING --------------------------------------------------------
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.metadata.iloc[idx]
        label = self.l2i[row[self.label_type]]

        # MusViT gets the original score image.
        # Its own processor will resize it to 1024x1024.
        if self.input_modality == "image" and self.encoder_name == "MusViT":
            sample = self.__getitem_image_musvit__(idx)
        else:
            sample = getattr(
                self,
                f"__getitem_{self.input_modality}__"
            )(idx)

        return sample, label

    def __getitem_score__(self, idx):
        score_path = os.path.join(self.root_dir, f"{self.metadata.iloc[idx]['file_path']}.krn")
        # open the score file
        with open(score_path, "r", encoding="utf-8") as f:
            score = f.read()
        # remove line starting with !!! (Comments with the metadata)
        score = "\n".join(line for line in score.splitlines() if not line.startswith("!!!"))
        return score

    def __getitem_audio__(self, idx):
        audio_path = os.path.join(self.root_dir, f"{self.metadata.iloc[idx]['file_path']}.mp3")
        waveform, sr = torchaudio.load(audio_path)
        # Convert waveform to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return waveform, sr
        
    def __getitem_spectrogram__(self, idx):
        audio_path = os.path.join(self.root_dir, f"{self.metadata.iloc[idx]['file_path']}.mp3")
        spectrogram = preprocess_audio(audio_path)
        # Resize the spectrogram to the desired height
        if self.spectrogram_height is not None:
            # keep the width
            spectrogram = transforms.Resize((self.spectrogram_height, spectrogram.shape[2]))(spectrogram)
        return spectrogram


    def __getitem_image__(self, idx):
        png_path = os.path.join(self.root_dir, f"{self.metadata.iloc[idx]['file_path']}.png")            
        image = Image.open(png_path).convert("RGB")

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
        return image
    
    def __getitem_image_musvit__(self, idx):
        png_path = os.path.join(
            self.root_dir,
            f"{self.metadata.iloc[idx]['file_path']}.png"
        )

        # No resize, no padding, no canvas.
        # MusViTProcessor is responsible for preprocessing.
        return Image.open(png_path).convert("RGB")