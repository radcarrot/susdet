import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from training.dataset import SequenceDataset, compute_feature_stats, load_sequence_manifest
from training.gru_model import GRUSequenceClassifier


def split_records(records: list[dict], train_ratio: float, val_ratio: float, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    records = [records[i] for i in indices]

    train_end = int(len(records) * train_ratio)
    val_end = train_end + int(len(records) * val_ratio)
    return records[:train_end], records[train_end:val_end], records[val_end:]


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().item())


def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    loss_sum = 0.0
    acc_sum = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            loss_sum += float(loss.item())
            acc_sum += accuracy_from_logits(logits, labels)
            batches += 1

    if batches == 0:
        return {"loss": 0.0, "accuracy": 0.0}
    return {"loss": loss_sum / batches, "accuracy": acc_sum / batches}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight GRU on exported behavior sequences.")
    parser.add_argument("--manifest", default="data/manifests/sequence_manifest.csv")
    parser.add_argument("--output-dir", default="artifacts/gru")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    records = load_sequence_manifest(args.manifest)
    if len(records) < 3:
        raise ValueError("Need at least 3 records in the manifest to train and evaluate a GRU.")

    train_records, val_records, test_records = split_records(
        records, args.train_ratio, args.val_ratio, args.seed
    )
    if not train_records or not val_records or not test_records:
        raise ValueError("Train/val/test split produced an empty partition. Increase dataset size or adjust split ratios.")

    feature_mean, feature_std = compute_feature_stats(train_records)
    train_ds = SequenceDataset(train_records, normalize=True, feature_mean=feature_mean, feature_std=feature_std)
    val_ds = SequenceDataset(val_records, normalize=True, feature_mean=feature_mean, feature_std=feature_std)
    test_ds = SequenceDataset(test_records, normalize=True, feature_mean=feature_mean, feature_std=feature_std)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    input_dim = train_records[0]["feature_dim"]
    model = GRUSequenceClassifier(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
    ).to(args.device)

    class_counts = np.bincount([row["label"] for row in train_records], minlength=2)
    class_weights = class_counts.sum() / np.clip(class_counts, 1, None)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=args.device)
    )
    optimizer = Adam(model.parameters(), lr=args.learning_rate)

    best_val_loss = float("inf")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "gru_sequence_classifier.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_acc_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            features = batch["features"].to(args.device)
            labels = batch["label"].to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_acc_sum += accuracy_from_logits(logits, labels)
            train_batches += 1

        train_metrics = {
            "loss": train_loss_sum / max(1, train_batches),
            "accuracy": train_acc_sum / max(1, train_batches),
        }
        val_metrics = evaluate(model, val_loader, criterion, args.device)
        print(
            f"[epoch {epoch:02d}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_mean": feature_mean,
                    "feature_std": feature_std,
                    "input_dim": input_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                    "bidirectional": args.bidirectional,
                    "feature_names": None,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, args.device)
    print(
        f"[test] loss={test_metrics['loss']:.4f} accuracy={test_metrics['accuracy']:.4f}"
    )

    metadata = {
        "manifest": str(Path(args.manifest).resolve()),
        "num_records": len(records),
        "num_train": len(train_records),
        "num_val": len(val_records),
        "num_test": len(test_records),
        "input_dim": input_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "bidirectional": args.bidirectional,
        "device": args.device,
        "test_metrics": test_metrics,
        "class_counts_train": class_counts.tolist(),
    }
    with open(output_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    np.save(output_dir / "feature_mean.npy", feature_mean)
    np.save(output_dir / "feature_std.npy", feature_std)
    print(f"[INFO] Saved checkpoint and metadata to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
