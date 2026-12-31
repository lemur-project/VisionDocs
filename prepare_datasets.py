import os
import json
import pandas as pd
import glob
import fire
from sklearn.model_selection import train_test_split
from data_utils.mtd_dataset import MTDataset
from data_utils.triscore_dataset import TriScoreDataset
from collections import defaultdict

def analyze_label_distribution(ds_name, ds_dir, save_csv=True):
    if ds_name == "mtd":
        label_types = ["composer", "ensemble", "instruments"]
    elif ds_name == "triscore":
        label_types = ["composer", "title", "instruments"]
    
    partitions = ["train", "val", "test"]

    for label_type in label_types:
        print(f"\n=== Checking label type: {label_type.upper()} ===")
        label_counts = defaultdict(lambda: {"count_train": 0, "count_val": 0, "count_test": 0})

        for partition in partitions:
            if ds_name == "mtd":
                dataset = MTDataset(
                    root_dir=ds_dir,
                    label_type=label_type,
                    input_modality="score",
                    partition=partition,
                    balanced_dataset=False,
                    oversample=False,
                    show_info=False,
                )
            elif ds_name == "triscore":
                dataset = TriScoreDataset(
                    root_dir=ds_dir,
                    input_modality="score",
                    label_type=label_type,
                    partition=partition,
                    balanced_dataset=False,
                    oversample=False,
                    show_info=False,
                )

            counts = dataset.metadata[dataset.label_type].value_counts()

            for label, count in counts.items():
                label_counts[label][f"count_{partition}"] = count
    
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(label_counts, orient='index').reset_index()
        df.rename(columns={'index': 'label'}, inplace=True)
        df["total_count"] = df[["count_train", "count_val", "count_test"]].sum(axis=1)
        df = df.sort_values(by="total_count", ascending=False)

        # Show summary
        print("\nCombined counts:")
        print(df.to_string(index=False))

        if save_csv:
            csv_path = os.path.join(ds_dir, f"{label_type}_label_counts.csv")
            df.to_csv(csv_path, index=False)
            print(f"Saved label counts to: {csv_path}")

    print("\n✅ Done.")

def retrieve_metadata_mtd(root_dir):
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
    return pd.DataFrame(metadata)

def retrieve_metadata_triscore(root_dir):
    files_data_path = os.path.join(root_dir,"files.lst")
    # read metadata
    with open(files_data_path, "r", encoding="utf-8") as f:
        file_paths = [line.strip() for line in f]

    metadata = []
    for path in file_paths:
        # split the path with "_-_", to remove the cut suffix
        root_file_name = path.split("_-_")[0]
        # get the metadata file
        metadata_file = os.path.join(root_dir, f"{root_file_name}.json") 
        if not os.path.exists(metadata_file):
            raise ValueError(f"Metadata file {metadata_file} not found, please prepare the dataset first.")
        with open(metadata_file, "r") as f:
            data = json.load(f)
            data["instruments"] = data.get("instruments")[0]  # Ensure instruments is a single string
            data["file_path"] = path
            metadata.append(data)
    return pd.DataFrame(metadata)

def create_partitions(dataset, root_dir, test_size):
    print("Creating NEW partitions; these are not guaranteed to reproduce the paper.")
    if os.path.isdir(os.path.join(root_dir, "partitions")):
        raise FileExistsError("Existing partitions will not be overwritten. Use a separate dataset copy.")

    if dataset == "mtd":
        df = retrieve_metadata_mtd(root_dir)
        labels = ["ComposerID", "ThemeInstruments", "Ensemble", "Polyphony"]
    elif dataset == "triscore":
        df = retrieve_metadata_triscore(root_dir)
        labels = ["composer", "title", "instruments"]

    
    partitions_dir = os.path.join(root_dir, "partitions")
    if not os.path.exists(partitions_dir):
        os.makedirs(partitions_dir)

    for label in labels:
        train, val, test = [], [], []
        
        def filtr_partition(df, label, num_samples):
            label_counts = df[label].value_counts()
            valid_classes = label_counts[label_counts >= num_samples].index.tolist()            
            df = df[df[label].isin(valid_classes)]
            return df
        
        # shuffle and split with stratification
        # filter the dataset for current label to have at least 3 samples
        df_filtered = filtr_partition(df, label, num_samples=3)

        # stratified split
        train, test_and_val = train_test_split(
            df_filtered, test_size=test_size, stratify=df_filtered[label], random_state=42
        )

        test_and_val = filtr_partition(test_and_val, label, num_samples=2)

        val, test = train_test_split(
            test_and_val, test_size=0.5, stratify=test_and_val[label], random_state=42
        )

        value_counts = pd.concat([train[label].value_counts(), val[label].value_counts(), test[label].value_counts()], axis=1)
        drop_classes = value_counts[value_counts.isnull().any(axis=1)].index.tolist()
        train = train[~train[label].isin(drop_classes)]
        val = val[~val[label].isin(drop_classes)]
        test = test[~test[label].isin(drop_classes)]
        print(f"Number of training samples: {len(train)}")
        print(f"Number of test samples: {len(test)}")
        print(f"Number of validation samples: {len(val)}")

        # check if label dir exists
        label_dir = os.path.join(root_dir, "partitions", label)
        if not os.path.exists(label_dir):
            os.makedirs(label_dir)
        # save to train.lst val.lst test.lst
        for key, partition in zip(["train", "val", "test"], [train, val, test]):
            with open(os.path.join(root_dir,"partitions", label, f"{key}.lst"), "w", encoding="utf-8") as f:
                for idx, row in partition.iterrows():
                    if dataset == "mtd":
                        f.write(row["MTDID"] + "\n")
                    elif dataset == "triscore":
                        f.write(row["file_path"] + "\n")

    print("Partitions saved!")

def prepare_dataset(dataset="triscore", test_size=0.2):
    datasets_dirs = {
        "triscore": os.environ.get("TRISCORE_ROOT", "data/TriScore"),
        "mtd": os.environ.get("MTD_ROOT", "data/MTD_KERN"),
    }
    
    root_dir = datasets_dirs.get(dataset)
    
    
    create_partitions(dataset, root_dir, test_size)
    analyze_label_distribution(dataset, root_dir, save_csv=True)
    
if __name__ == "__main__":
    fire.Fire(prepare_dataset)