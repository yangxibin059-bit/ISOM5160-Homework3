"""Fine-tune and compare DistilBERT classifiers on labeled request text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)


PATCH = "Patch v1"
DATASET_ID = "YangYang-Research/web-attack-detection"
BASE_MODEL_ID = "distilbert/distilbert-base-uncased"
ID_TO_LABEL = {0: "BENIGN", 1: "PAYLOAD"}
LABEL_TO_ID = {label: index for index, label in ID_TO_LABEL.items()}
EPOCH_FIELDS = (
    "run_id",
    "learning_rate",
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "seconds",
)


@dataclass(slots=True)
class TextGroup:
    """Track the first row and label of a text and the number of copies."""

    first_index: int
    label: int | None
    count: int = 1


@dataclass(frozen=True, slots=True)
class Sample:
    """Represent one selected dataset row and its original zero-based index."""

    index: int
    text: str
    label: int


@dataclass(slots=True)
class ExperimentData:
    """Share encoded training features and the evaluation batches across runs."""

    train_features: list[dict]
    collator: DataCollatorWithPadding
    probe_loader: DataLoader
    val_loader: DataLoader
    cleaning: dict[str, int]
    split: dict[str, Any]


def parse_args() -> argparse.Namespace:
    """Return the validated data, training, and output settings from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-file", type=Path, help="Local copy of the official CSV")
    parser.add_argument("--dataset-revision", help="Exact Hub dataset revision, if known")
    parser.add_argument("--base-model-dir", type=Path, help="Local copy of the base model")
    parser.add_argument("--base-model-revision", help="Exact base model revision, if known")
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument("--val-size", type=int, default=2_000)
    parser.add_argument("--train-probe-size", type=int, default=1_000)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[2e-5, 5e-5])
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()

    if args.train_size < 2 or args.val_size < 2 or args.val_size % 2:
        parser.error("Use at least two training rows and a positive, even validation size.")
    positive_settings = (
        args.train_probe_size,
        args.max_epochs,
        args.patience,
        args.batch_size,
        args.eval_batch_size,
        args.torch_threads,
    )
    if min(positive_settings) < 1 or not 4 <= args.max_length <= 512:
        parser.error("Sizes, epochs, patience and threads must be positive. Use 4 to 512 tokens.")
    if not 0 <= args.seed < 2**32:
        parser.error("Use a seed between 0 and 2**32 - 1.")
    if not all(0 < rate < float("inf") for rate in args.learning_rates):
        parser.error("Learning rates must be finite and positive.")
    if not 0 <= args.weight_decay < float("inf"):
        parser.error("Weight decay must be finite and nonnegative.")
    return args


def source_rows(args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    """Yield rows in source order from the Hub split or a local official CSV.

    The dataset path and revision in args identify the source. Each yielded row
    includes Sentence and Label.
    """
    required_columns = {"Sentence", "Label"}
    if args.dataset_file:
        with args.dataset_file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required_columns.issubset(reader.fieldnames or ()):
                raise ValueError("The dataset CSV must have Sentence and Label columns.")
            yield from reader
        return

    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, split="train", revision=args.dataset_revision)
    if not required_columns.issubset(dataset.column_names):
        raise ValueError("The Hub dataset split must have Sentence and Label columns.")
    yield from dataset


def collect_unique_rows(
    rows: Iterable[dict[str, Any]],
) -> tuple[dict[int, list[Sample]], dict[str, int]]:
    """Return label-keyed sample pools and cleaning counters for the source rows.

    Read Sentence and Label from each row. Keep the first source index for each
    repeated text with a consistent label. Drop texts with conflicting labels.
    """
    stats = dict.fromkeys(
        ("source_rows", "blank_text_rows", "invalid_label_rows", "duplicate_rows",
         "conflicting_texts", "conflicting_rows", "usable_unique_rows"),
        0,
    )
    groups: dict[str, TextGroup] = {}
    for index, row in enumerate(rows):
        stats["source_rows"] += 1
        text = row.get("Sentence")
        if not isinstance(text, str) or not text.strip():
            stats["blank_text_rows"] += 1
            continue
        label_value = str(row.get("Label")).strip()
        if label_value not in ("0", "1"):
            stats["invalid_label_rows"] += 1
            continue
        label = int(label_value)
        group = groups.get(text)
        if group is None:
            groups[text] = TextGroup(index, label)
        else:
            group.count += 1
            if group.label != label:
                group.label = None

    pools: dict[int, list[Sample]] = {label: [] for label in ID_TO_LABEL}
    for text, group in groups.items():
        if group.label is None:
            stats["conflicting_texts"] += 1
            stats["conflicting_rows"] += group.count
        else:
            stats["duplicate_rows"] += group.count - 1
            pools[group.label].append(Sample(group.first_index, text, group.label))
    stats["usable_unique_rows"] = sum(len(pool) for pool in pools.values())
    return pools, stats


def build_splits(
    pools: dict[int, list[Sample]], args: argparse.Namespace
) -> tuple[list[Sample], list[Sample], list[int]]:
    """Return training rows, validation rows, and training-probe positions.

    Shuffle the label pools in place using the seed in args. The sample sizes
    in args control each split. Probe positions refer to the returned training list.
    """
    validation_per_label = args.val_size // 2
    if any(len(pool) <= validation_per_label for pool in pools.values()):
        raise ValueError("Each label needs enough unique rows for validation and training.")
    available = {label: len(pool) - validation_per_label for label, pool in pools.items()}
    total_available = sum(available.values())
    if args.train_size > total_available:
        raise ValueError("Requested training size exceeds the unique rows left after validation.")
    benign_target = round(args.train_size * available[0] / total_available)
    benign_min = max(1, args.train_size - available[1])
    benign_max = min(args.train_size - 1, available[0])
    benign_count = max(benign_min, min(benign_target, benign_max))
    train_counts = {0: benign_count, 1: args.train_size - benign_count}

    rng = random.Random(args.seed)
    train, val = [], []
    for label, pool in pools.items():
        rng.shuffle(pool)
        val.extend(pool[:validation_per_label])
        train.extend(pool[validation_per_label:validation_per_label + train_counts[label]])
    rng.shuffle(train)
    rng.shuffle(val)
    if {sample.index for sample in train} & {sample.index for sample in val}:
        raise RuntimeError("Source indices overlap between training and validation.")
    if {sample.text for sample in train} & {sample.text for sample in val}:
        raise RuntimeError("Exact text overlaps between training and validation.")

    probe_indices = sorted(rng.sample(range(len(train)), min(args.train_probe_size, len(train))))
    return train, val, probe_indices


def label_counts(samples: Iterable[Sample]) -> dict[str, int]:
    """Return the number of samples belonging to each semantic label."""
    counts = dict.fromkeys(ID_TO_LABEL.values(), 0)
    for sample in samples:
        counts[ID_TO_LABEL[sample.label]] += 1
    return counts


def encode_samples(tokenizer: Any, samples: list[Sample], max_length: int) -> list[dict]:
    """Return one feature dictionary per sample with its label and tokenizer outputs.

    Limit each sequence to max_length tokens. The batch collator pads the
    sequences later when assembling a training or evaluation batch.
    """
    features = []
    batch_size = 512
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        encoded = tokenizer(
            [row.text for row in batch], truncation=True, max_length=max_length
        )
        for index, row in enumerate(batch):
            feature = {key: values[index] for key, values in encoded.items()}
            feature["labels"] = row.label
            features.append(feature)
    return features


def count_long_samples(tokenizer: Any, samples: list[Sample], max_length: int) -> int:
    """Use the tokenizer to count samples longer than max_length before truncation."""
    count = 0
    batch_size = 256
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        encoded = tokenizer(
            [row.text for row in batch], truncation=False, return_length=True, verbose=False
        )
        count += sum(length > max_length for length in encoded["length"])
    return count


def resolve_device(preference: str) -> torch.device:
    """Return the requested torch device, or choose CUDA, MPS, then CPU for auto."""
    available = {"cpu": True, "mps": torch.backends.mps.is_available(),
                 "cuda": torch.cuda.is_available()}
    if preference == "auto":
        preference = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[preference]:
        raise ValueError(f"Requested device {preference!r} is unavailable.")
    return torch.device(preference)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    """Evaluate the model on the loader's labeled batches on the given device.

    Return per-sample mean loss, accuracy, and true/false positive/negative
    counts. PAYLOAD is the positive label.
    """
    model.eval()
    total_loss = 0.0
    confusion = [[0, 0], [0, 0]]
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        labels = batch["labels"].tolist()
        predictions = output.logits.argmax(dim=1).tolist()
        total_loss += float(output.loss) * len(labels)
        for actual, predicted in zip(labels, predictions, strict=True):
            confusion[actual][predicted] += 1
    (tn, fp), (fn, tp) = confusion
    sample_count = tn + fp + fn + tp
    return {
        "loss": total_loss / sample_count,
        "accuracy": (tn + tp) / sample_count,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    """Update model weights in place, taking one optimizer step per loader batch.

    Move the labeled batches to device before computing loss and gradients.
    """
    model.train()
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()


def train_run(
    args: argparse.Namespace,
    run_id: str,
    learning_rate: float,
    model_source: str,
    config: Any,
    device: torch.device,
    data: ExperimentData,
    epoch_writer: csv.DictWriter,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Fit one learning rate and return its evaluation record and best CPU weights.

    Start from model_source with the supplied two-label config. Apply the
    training and stopping settings in args on device with the shared data.
    Write each metric row to epoch_writer under run_id.
    """
    torch.manual_seed(args.seed)
    training_loader = DataLoader(
        data.train_features,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=data.collator,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        config=config,
        revision=None if args.base_model_dir else args.base_model_revision,
        use_safetensors=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=args.weight_decay
    )
    best_accuracy = -1.0
    best_epoch = 0
    best_state = {}
    best_val = {}
    epoch_rows = []
    stop_reason = "maximum epochs"
    for epoch in range(1, args.max_epochs + 1):
        start = time.perf_counter()
        print(f"{run_id} epoch {epoch}/{args.max_epochs}, {len(training_loader)} batches",
              flush=True)
        train_one_epoch(model, training_loader, optimizer, device)
        train_metrics = evaluate(model, data.probe_loader, device)
        val_metrics = evaluate(model, data.val_loader, device)
        if not all(math.isfinite(metrics["loss"]) for metrics in (train_metrics, val_metrics)):
            raise RuntimeError(f"{run_id} epoch {epoch} produced non-finite loss.")
        row = {
            "run_id": run_id,
            "learning_rate": learning_rate,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "seconds": round(time.perf_counter() - start, 3),
        }
        epoch_rows.append(row)
        epoch_writer.writerow(row)
        print(
            f"  train loss {row['train_loss']:.4f}, accuracy {row['train_accuracy']:.2%} | "
            f"validation loss {row['val_loss']:.4f}, accuracy {row['val_accuracy']:.2%} | "
            f"{row['seconds']:.1f}s",
            flush=True,
        )
        if val_metrics["accuracy"] > best_accuracy:
            best_epoch = epoch
            best_accuracy = val_metrics["accuracy"]
            best_val = val_metrics
            best_state = {
                key: value.detach().to("cpu", copy=True)
                for key, value in model.state_dict().items()
            }
        if epoch < args.max_epochs and epoch - best_epoch >= args.patience:
            stop_reason = "validation accuracy did not improve within patience"
            break
    return {
        "run_id": run_id,
        "learning_rate": learning_rate,
        "epochs": epoch_rows,
        "best_epoch": best_epoch,
        "actual_stop_epoch": epoch_rows[-1]["epoch"],
        "stop_reason": stop_reason,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_val["loss"],
        "confusion_matrix": best_val["confusion_matrix"],
    }, best_state


def write_json(path: Path, body: dict[str, Any]) -> None:
    """Write body as readable UTF-8 JSON to path."""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_data(args: argparse.Namespace, tokenizer: Any) -> ExperimentData:
    """Return tokenized training features, evaluation loaders, and data statistics.

    Use the source, split sizes, token limit, and evaluation batch size in args.
    Apply the same tokenizer to all rows and write split provenance to the
    selected output directory.
    """
    pools, cleaning = collect_unique_rows(source_rows(args))
    train, val, probe_indices = build_splits(pools, args)
    del pools
    write_json(args.output_dir / "split.json", {
        "index_definition": "Zero-based parsed data row in the source, excluding the CSV header",
        "seed": args.seed,
        "training": [sample.index for sample in train],
        "validation": [sample.index for sample in val],
        "training_probe": [train[index].index for index in probe_indices],
    })

    collator = DataCollatorWithPadding(tokenizer)
    train_features = encode_samples(tokenizer, train, args.max_length)
    val_features = encode_samples(tokenizer, val, args.max_length)
    probe = [train[index] for index in probe_indices]
    probe_loader = DataLoader(
        [train_features[index] for index in probe_indices],
        batch_size=args.eval_batch_size, collate_fn=collator,
    )
    val_loader = DataLoader(val_features, batch_size=args.eval_batch_size, collate_fn=collator)
    split = {
        "seed": args.seed,
        "training_size": len(train),
        "training_label_counts": label_counts(train),
        "validation_size": len(val),
        "validation_label_counts": label_counts(val),
        "training_probe_size": len(probe),
        "training_probe_label_counts": label_counts(probe),
        "validation_rows_above_token_cap": count_long_samples(tokenizer, val, args.max_length),
        "method": (
            "Exact raw text deduplication before splitting, exclusion of conflicting text, "
            "balanced shuffled validation, stratified training from the remaining rows, "
            "and a fixed training-only probe for per-epoch metrics."
        ),
    }
    print(
        f"Using {len(train):,} training rows, {len(val):,} validation rows, "
        f"and {len(probe):,} training-probe rows.",
        flush=True,
    )
    return ExperimentData(train_features, collator, probe_loader, val_loader, cleaning, split)


def compare_runs(
    args: argparse.Namespace, model_source: str, config: Any, device: torch.device,
    data: ExperimentData,
) -> tuple[list[dict], dict[str, Any], dict[str, torch.Tensor]]:
    """Return all run records, the selected run record, and its best CPU weights.

    Compare the learning rates in args using the same model_source, config,
    device, and prepared datasets. Record each epoch to the output CSV.
    """
    runs = []
    winner = {}
    winner_score = (-1.0, -math.inf)
    winner_state: dict[str, torch.Tensor] = {}
    csv_path = args.output_dir / "epochs.csv"
    with csv_path.open("w", encoding="utf-8", newline="", buffering=1) as stream:
        epoch_writer = csv.DictWriter(stream, fieldnames=EPOCH_FIELDS)
        epoch_writer.writeheader()
        for index, rate in enumerate(args.learning_rates, 1):
            run, best_state = train_run(
                args, f"run_{index}", rate, model_source, config, device, data, epoch_writer,
            )
            runs.append(run)
            score = (run["best_validation_accuracy"], -run["best_validation_loss"])
            if score > winner_score:
                winner, winner_score, winner_state = run, score, best_state
    return runs, winner, winner_state


def write_metrics(
    args: argparse.Namespace, config: Any, device: torch.device, data: ExperimentData,
    runs: list[dict], winner: dict[str, Any], model_dir: Path,
) -> None:
    """Save metrics.json with the configuration, data provenance, and comparison.

    Use args, config, and device for run settings. Data provides the cleaning
    and split statistics. Record runs, the winner, and the exported model_dir.
    """
    dataset_info = {
        "hub_id": DATASET_ID,
        "revision": args.dataset_revision,
        "split": "train",
        "source": "local official CSV" if args.dataset_file else "Hugging Face Hub",
        "cleaning": data.cleaning,
        "label_mapping": ID_TO_LABEL,
    }
    if args.dataset_file:
        with args.dataset_file.open("rb") as stream:
            dataset_info["local_csv_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(args.output_dir / "metrics.json", {
        "patch": PATCH,
        "dataset": dataset_info,
        "split": data.split,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
        },
        "settings": {
            "base_model": BASE_MODEL_ID,
            "base_model_revision": getattr(config, "_commit_hash", None) or args.base_model_revision,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.patience,
            "max_length": args.max_length,
            "optimizer": "AdamW, constant learning rate, default betas and epsilon",
            "weight_decay": args.weight_decay,
            "gradient_accumulation_steps": 1,
            "best_epoch_rule": "Highest validation accuracy, then earliest epoch",
        },
        "runs": runs,
        "selection": {
            "run_id": winner["run_id"],
            "epoch": winner["best_epoch"],
            "validation_accuracy": winner["best_validation_accuracy"],
            "rule": "Highest validation accuracy, then lowest validation loss, then first run",
            "artifact_dir": model_dir.name,
        },
    })


def main() -> None:
    """Load assets, prepare shared data, compare settings, and export the winner."""
    print(PATCH, flush=True)
    args = parse_args()
    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit("Choose a new output directory for this comparison.") from None
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    print(f"Preparing the official dataset on {device}", flush=True)

    model_source = str(args.base_model_dir) if args.base_model_dir else BASE_MODEL_ID
    model_revision = None if args.base_model_dir else args.base_model_revision
    config = AutoConfig.from_pretrained(
        model_source, revision=model_revision, num_labels=len(ID_TO_LABEL),
        id2label=ID_TO_LABEL, label2id=LABEL_TO_ID,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_source, revision=model_revision)
    tokenizer.model_max_length = args.max_length

    data = prepare_data(args, tokenizer)
    runs, winner, winner_state = compare_runs(args, model_source, config, device, data)
    model_dir = args.output_dir / "model"
    model = AutoModelForSequenceClassification.from_config(config)
    model.load_state_dict(winner_state)
    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    write_metrics(args, config, device, data, runs, winner, model_dir)
    print(
        f"Saved {winner['run_id']} epoch {winner['best_epoch']} to {model_dir} "
        f"(validation accuracy {winner['best_validation_accuracy']:.2%}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
