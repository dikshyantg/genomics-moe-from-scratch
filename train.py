import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from data.dataset import load_expression_data
from models.classifier import GenomicsMoEClassifier
from models.baseline import ExpressionMLPBaseline
from utils import load_config, set_seed, get_device, accuracy_score, ensure_dir


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    for X, y in tqdm(train_loader, desc="Training", leave=False):
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_score(logits.detach(), y)

    return total_loss / len(train_loader), total_acc / len(train_loader)


@torch.no_grad()
def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    for X, y in tqdm(test_loader, desc="Evaluating", leave=False):
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = criterion(logits, y)

        total_loss += loss.item()
        total_acc += accuracy_score(logits, y)

    return total_loss / len(test_loader), total_acc / len(test_loader)


@torch.no_grad()
def collect_expert_usage(model, data_loader, device, num_experts, class_names):
    model.eval()

    expert_counts = np.zeros(num_experts, dtype=np.int64)
    usage_by_class = {
        class_name: np.zeros(num_experts, dtype=np.int64)
        for class_name in class_names
    }

    for X, y in tqdm(data_loader, desc="Collecting expert usage", leave=False):
        X = X.to(device)

        _, router_info = model(X, return_router_info=True)
        topk_indices = router_info["topk_indices"].cpu().numpy()
        y_np = y.numpy()

        for sample_idx in range(topk_indices.shape[0]):
            class_name = class_names[y_np[sample_idx]]

            for expert_id in topk_indices[sample_idx]:
                expert_counts[expert_id] += 1
                usage_by_class[class_name][expert_id] += 1

    usage_by_class_df = pd.DataFrame(
        usage_by_class,
        index=[f"expert_{i}" for i in range(num_experts)],
    ).T

    return expert_counts, usage_by_class_df


def build_model(config, input_dim, num_classes):
    model_type = config["model"]["type"]

    if model_type == "moe":
        return GenomicsMoEClassifier(
            input_dim=input_dim,
            hidden_dim=config["model"]["hidden_dim"],
            num_classes=num_classes,
            num_experts=config["model"]["num_experts"],
            top_k=config["model"]["top_k"],
            dropout=config["model"]["dropout"],
        )

    if model_type == "baseline":
        return ExpressionMLPBaseline(
            input_dim=input_dim,
            hidden_dim=config["model"]["hidden_dim"],
            num_classes=num_classes,
            dropout=config["model"]["dropout"],
        )

    raise ValueError(f"Unknown model type: {model_type}")


def main(config_path):
    config = load_config(config_path)
    set_seed(config["seed"])

    output_dir = Path(config["outputs"]["output_dir"])
    ensure_dir(output_dir)

    device = get_device(config["training"]["device"])
    print(f"Using device: {device}")

    label_mapping_output_path = output_dir / config["outputs"]["label_mapping_name"]

    train_loader, test_loader, metadata = load_expression_data(
        csv_path=config["dataset"]["csv_path"],
        label_column=config["dataset"]["label_column"],
        sample_id_column=config["dataset"]["sample_id_column"],
        test_size=config["dataset"]["test_size"],
        batch_size=config["dataset"]["batch_size"],
        random_state=config["seed"],
        label_mapping_output_path=str(label_mapping_output_path),
    )

    input_dim = metadata["input_dim"]
    num_classes = metadata["num_classes"]
    class_names = metadata["class_names"]

    print(f"Input genes/features: {input_dim}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {class_names}")

    model = build_model(config, input_dim=input_dim, num_classes=num_classes).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            checkpoint_path = output_dir / config["outputs"]["checkpoint_name"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "best_acc": best_acc,
                },
                checkpoint_path,
            )

            print(f"Saved best model to {checkpoint_path}")

    if config["model"]["type"] == "moe":
        expert_usage, expert_usage_by_class = collect_expert_usage(
            model,
            test_loader,
            device,
            config["model"]["num_experts"],
            class_names,
        )

        usage_path = output_dir / config["outputs"]["expert_usage_name"]
        np.save(usage_path, expert_usage)

        usage_by_class_path = output_dir / config["outputs"]["expert_usage_by_class_name"]
        expert_usage_by_class.to_csv(usage_by_class_path)

        print(f"Saved expert usage to {usage_path}")
        print(f"Saved expert usage by class to {usage_by_class_path}")
        print("Expert usage:", expert_usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/genomics_moe.yaml")
    args = parser.parse_args()
    main(args.config)
