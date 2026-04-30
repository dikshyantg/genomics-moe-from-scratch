from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_expression(
    output_path="data/synthetic_expression.csv",
    n_samples=1500,
    n_genes=1000,
    n_classes=5,
    informative_genes_per_class=80,
    random_state=42,
):
    """
    Generate a synthetic gene-expression dataset.

    Each class has a different block of elevated genes.
    This mimics tissue-specific or cell-type-specific expression signatures.
    """
    rng = np.random.default_rng(random_state)

    labels = np.repeat(np.arange(n_classes), n_samples // n_classes)
    remainder = n_samples - len(labels)

    if remainder > 0:
        labels = np.concatenate([labels, rng.choice(n_classes, remainder)])

    rng.shuffle(labels)

    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_genes))

    class_names = [
        "Brain_like",
        "Liver_like",
        "Immune_like",
        "Muscle_like",
        "Epithelial_like",
    ]

    if n_classes > len(class_names):
        class_names = [f"Class_{i}" for i in range(n_classes)]

    for class_id in range(n_classes):
        start = class_id * informative_genes_per_class
        end = start + informative_genes_per_class
        class_mask = labels == class_id

        X[class_mask, start:end] += rng.normal(
            loc=2.5,
            scale=0.5,
            size=(class_mask.sum(), informative_genes_per_class),
        )

    gene_cols = [f"gene_{i:04d}" for i in range(n_genes)]

    df = pd.DataFrame(X, columns=gene_cols)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(n_samples)])
    df["label"] = [class_names[i] for i in labels]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved synthetic expression dataset to: {output_path}")
    print(f"Shape: {df.shape}")
    print("Label counts:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    generate_synthetic_expression()
