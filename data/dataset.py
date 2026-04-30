import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader


class ExpressionDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_expression_data(
    csv_path,
    label_column="label",
    sample_id_column="sample_id",
    test_size=0.2,
    batch_size=64,
    random_state=42,
    label_mapping_output_path="outputs/label_mapping.json",
):
    """
    Expected CSV:
        sample_id,gene_1,gene_2,...,gene_N,label
    """
    df = pd.read_csv(csv_path)

    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found.")

    drop_cols = [label_column]

    if sample_id_column in df.columns:
        drop_cols.append(sample_id_column)

    X_df = df.drop(columns=drop_cols)
    y_raw = df[label_column].astype(str)

    X_df = X_df.apply(pd.to_numeric, errors="coerce")

    if X_df.isna().any().any():
        X_df = X_df.fillna(X_df.median(numeric_only=True))

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_df.values,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    train_loader = DataLoader(
        ExpressionDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        ExpressionDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    label_mapping = {
        class_name: int(class_id)
        for class_id, class_name in enumerate(label_encoder.classes_)
    }

    output_path = Path(label_mapping_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(label_mapping, f, indent=2)

    metadata = {
        "input_dim": X_df.shape[1],
        "num_classes": len(label_encoder.classes_),
        "class_names": list(label_encoder.classes_),
        "label_mapping": label_mapping,
    }

    return train_loader, test_loader, metadata
