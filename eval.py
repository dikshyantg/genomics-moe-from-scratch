import argparse

import torch
import torch.nn as nn

from data.dataset import load_expression_data
from train import build_model, evaluate
from utils import load_config, get_device


def main(config_path, checkpoint_path):
    config = load_config(config_path)
    device = get_device(config["training"]["device"])
    print(f"Using device: {device}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    _, test_loader, _ = load_expression_data(
        csv_path=config["dataset"]["csv_path"],
        label_column=config["dataset"]["label_column"],
        sample_id_column=config["dataset"]["sample_id_column"],
        test_size=config["dataset"]["test_size"],
        batch_size=config["dataset"]["batch_size"],
        random_state=config["seed"],
        label_mapping_output_path="outputs/label_mapping_eval.json",
    )

    model = build_model(
        config,
        input_dim=checkpoint["input_dim"],
        num_classes=checkpoint["num_classes"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/genomics_moe.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/best_model.pt")
    args = parser.parse_args()
    main(args.config, args.checkpoint)
