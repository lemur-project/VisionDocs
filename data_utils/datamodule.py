from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
from data_utils.mtd_dataset import MTDataset
from data_utils.triscore_dataset import TriScoreDataset
from collections import defaultdict
import random
from torch.utils.data import Subset

def collate_fn(batch):
    return tuple(zip(*batch))

# helpers tiny -------------------------------------------------
def _labels_from_dataset(ds):
    """
    Intenta obtener la lista de labels (uno por índice del dataset).
    Cambia aquí si tus datasets exponen otro atributo.
    """
    for attr in ("targets", "labels", "y", "labels_idx", "ys"):
        if hasattr(ds, attr):
            vals = getattr(ds, attr)
            # convierte tensores a ints si hace falta
            try: return [int(x) for x in vals]
            except Exception: return list(vals)
    # Fallback: iterar (O(N)) -> se hace una vez al activar tiny.
    labels = []
    for i in range(len(ds)):
        _, y = ds[i]         # asume __getitem__ -> (x, y)
        labels.append(int(y))
    return labels

def _stratified_indices(labels, per_class, seed=42):
    rnd = random.Random(seed)
    by_class = defaultdict(list)
    for idx, y in enumerate(labels):
        by_class[int(y)].append(idx)
    tiny = []
    for _, idxs in by_class.items():
        rnd.shuffle(idxs)
        tiny.extend(idxs[:min(per_class, len(idxs))])
    rnd.shuffle(tiny)
    return tiny
# -------------------------------------------------------------

class DataModule(LightningDataModule):
    def __init__(
        self,
        root_dir: str,
        label_type: str,
        input_modality: str,
        ds_name: str,
        encoder_name: str = None,
        batch_size: int = 16,
        num_workers: int = 0,
        balanced_dataset=False,
        oversample=False,
        show_info=False,
        return_tensor=False,
        augmentations=None,
        # tiny mode
        tiny: bool = False,
        tiny_per_class_train: int = 2,
        tiny_per_class_val: int = 1,
        tiny_seed: int = 42,
    ):
        super(DataModule, self).__init__()
        self.root_dir = root_dir
        self.label_type = label_type
        self.input_modality = input_modality
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balanced_dataset = balanced_dataset
        self.oversample = oversample
        self.show_info = show_info
        self.ds_name = ds_name
        self.encoder_name = encoder_name
        self.return_tensor = return_tensor
        self.augmentations = augmentations
        self.tiny = tiny
        self.tiny_per_class_train = tiny_per_class_train
        self.tiny_per_class_val = tiny_per_class_val
        self.tiny_seed = tiny_seed

    def setup(self, stage=None):
        if self.ds_name == "mtd":
            if stage == "fit" or stage is None:
                self.train_ds = MTDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="train",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    return_tensor=self.return_tensor,
                    transform_image=self.augmentations,
                    encoder_name=self.encoder_name,
                )
                self.val_ds = MTDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="val",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    return_tensor=self.return_tensor,
                    transform_image=self.augmentations,
                    encoder_name=self.encoder_name,
                )
                self.num_classes = len(self.train_ds.unique_labels)
            if stage == "test" or stage is None:
                self.test_ds = MTDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="test",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    return_tensor=self.return_tensor,
                    transform_image=self.augmentations,
                    encoder_name=self.encoder_name,
                )
                if not hasattr(self, "num_classes"):
                    self.num_classes = len(self.test_ds.unique_labels)
        elif self.ds_name == "triscore":
            if stage == "fit" or stage is None:
                self.train_ds = TriScoreDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="train",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    encoder_name=self.encoder_name
                )
                self.val_ds = TriScoreDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="val",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    encoder_name=self.encoder_name
                )
                self.num_classes = len(self.train_ds.unique_labels)
            if stage == "test" or stage is None:
                self.test_ds = TriScoreDataset(
                    root_dir=self.root_dir,
                    label_type=self.label_type,
                    input_modality=self.input_modality,
                    partition="test",
                    balanced_dataset=self.balanced_dataset,
                    oversample=self.oversample,
                    show_info=self.show_info,
                    encoder_name=self.encoder_name
                )
                if not hasattr(self, "num_classes"):
                    self.num_classes = len(self.test_ds.unique_labels)
        else:
            raise ValueError(f"Dataset {self.ds_name} is not supported.")
        
        # Class indices are assigned by the dataset loaders. Check that the
        # original partitions use the same mapping before supervised evaluation.
        if hasattr(self, "train_ds") and hasattr(self.train_ds, "i2l"):
            for name in ("val_ds", "test_ds"):
                other = getattr(self, name, None)
                if other is not None and hasattr(other, "i2l") and other.i2l != self.train_ds.i2l:
                    raise ValueError(f"Class-index mapping differs for {name}; check the original partitions.")

        # ---------- aplicar subset tiny (estratificado) ----------
        if self.tiny:
            # TRAIN
            tr_labels = _labels_from_dataset(self.train_ds)
            tr_idx = _stratified_indices(tr_labels, self.tiny_per_class_train, seed=self.tiny_seed)
            # VAL
            va_labels = _labels_from_dataset(self.val_ds)
            va_idx = _stratified_indices(va_labels, self.tiny_per_class_val, seed=self.tiny_seed + 1)
            # TEST (opcional: igual que val)
            if hasattr(self, "test_ds"):
                te_labels = _labels_from_dataset(self.test_ds)
                te_idx = _stratified_indices(te_labels, self.tiny_per_class_val, seed=self.tiny_seed + 2)
            else:
                te_idx = None

            # garantiza al menos 1 batch por split
            bs = max(1, int(self.batch_size))
            if len(tr_idx) < bs:
                reps = (bs + len(tr_idx) - 1) // max(1, len(tr_idx))
                tr_idx = (tr_idx * reps)[:bs]
            if len(va_idx) < 1:      # val/test usan batch_size=1 más abajo
                va_idx = va_idx * 1 or [va_idx[0]] if va_idx else [0]
            if te_idx is not None and len(te_idx) < 1:
                te_idx = te_idx * 1 or [te_idx[0]] if te_idx else [0]

            self.train_ds = Subset(self.train_ds, tr_idx)
            self.val_ds   = Subset(self.val_ds,   va_idx)
            if te_idx is not None:
                self.test_ds  = Subset(self.test_ds,  te_idx)
        
    def get_num_classes(self):
        return self.num_classes
    
    def get_i2l(self):
        return self.train_ds.i2l if hasattr(self, 'train_ds') else self.test_ds.i2l

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def predict_dataloader(self):
        return self.test_dataloader()