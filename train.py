"""Fine-tune a sequence classifier on labelled hospital reviews."""

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


DEFAULT_LABELS = ("positive", "negative", "mixed")
SUPPORTED_LABELS = {"positive", "negative", "mixed", "neutral"}
DATASET_RECOMMENDATION = (
    "For a more reliable fine-tune, aim for at least 300 human-labelled reviews "
    "total and at least 80 examples per class. Label the overall sentiment of "
    "each review: positive = mostly favorable, negative = mostly unfavorable, "
    "mixed = meaningful praise and criticism together (or use neutral when "
    "the review is genuinely neither). Use consistent labels and review "
    "ambiguous examples before training."
)


def parse_labels(value):
    labels = tuple(label.strip().lower() for label in value.split(","))
    if len(labels) < 2 or any(not label for label in labels):
        raise argparse.ArgumentTypeError("provide at least two comma-separated labels")
    if len(set(labels)) != len(labels):
        raise argparse.ArgumentTypeError("labels must not contain duplicates")
    unknown = sorted(set(labels) - SUPPORTED_LABELS)
    if unknown:
        raise argparse.ArgumentTypeError(
            "unsupported label(s): "
            + ", ".join(unknown)
            + "; use positive,negative,mixed or positive,negative,neutral"
        )
    return labels


def build_parser():
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate a hospital-review sentiment classifier.",
        epilog=DATASET_RECOMMENDATION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        default="labelled_reviews.csv",
        help="CSV file with exactly the required review and label columns "
        "(default: labelled_reviews.csv).",
    )
    parser.add_argument(
        "--base-model",
        default="distilbert/distilbert-base-uncased",
        help="Hugging Face sequence-classification base checkpoint "
        "(default: distilbert/distilbert-base-uncased).",
    )
    parser.add_argument(
        "--labels",
        type=parse_labels,
        default=DEFAULT_LABELS,
        help="Comma-separated class labels (default: positive,negative,mixed; "
        "also supports positive,negative,neutral).",
    )
    parser.add_argument(
        "--output-dir",
        default="./hospital-sentiment-model",
        help="Directory for the fine-tuned model and tokenizer "
        "(default: ./hospital-sentiment-model).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--epochs", type=float, default=5, help="Maximum epochs (default: 5).")
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Per-device batch size (default: 8)."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5).",
    )
    parser.add_argument(
        "--max-length", type=int, default=256, help="Maximum token length (default: 256)."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early-stopping patience in validation evaluations (default: 2).",
    )
    return parser


def load_and_validate_csv(csv_path, labels):
    path = Path(csv_path)
    if not path.is_file():
        raise ValueError(f"CSV file not found: {path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read CSV file {path}: {exc}") from exc

    required = {"review", "label"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "CSV must contain columns named review and label; missing: "
            + ", ".join(missing_columns)
        )
    if frame.empty:
        raise ValueError("CSV contains no labelled reviews.")

    frame = frame.loc[:, ["review", "label"]].copy()
    if frame["review"].isna().any():
        raise ValueError("CSV contains an empty review; fill it in or remove that row.")
    if frame["label"].isna().any():
        raise ValueError("CSV contains a missing label; fill it in or remove that row.")
    frame["review"] = frame["review"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    if frame["review"].eq("").any():
        raise ValueError("CSV contains a blank review; fill it in or remove that row.")
    if frame["label"].eq("").any():
        raise ValueError("CSV contains a blank label; fill it in or remove that row.")

    unknown = sorted(set(frame["label"]) - set(labels))
    if unknown:
        raise ValueError(
            "CSV contains labels not included in --labels: "
            + ", ".join(unknown)
            + ". Check spelling or pass the intended label list."
        )
    absent = [label for label in labels if label not in set(frame["label"])]
    if absent:
        raise ValueError(
            "CSV has no examples for configured label(s): "
            + ", ".join(absent)
            + ". Add labelled examples for every class."
        )
    counts = frame["label"].value_counts()
    too_small = [label for label in labels if counts[label] < 3]
    if too_small:
        details = ", ".join(f"{label}={counts[label]}" for label in too_small)
        raise ValueError(
            "Need at least 3 examples per configured class to attempt a "
            f"stratified train/validation/test split ({details}). "
            "The argparse help includes a larger dataset recommendation."
        )
    return frame


def make_stratified_splits(frame, labels, seed):
    label_ids = frame["label"].map({label: i for i, label in enumerate(labels)}).to_numpy()
    indices = np.arange(len(frame))
    try:
        train_indices, remainder_indices = train_test_split(
            indices,
            test_size=0.30,
            random_state=seed,
            stratify=label_ids,
        )
        validation_indices, test_indices = train_test_split(
            remainder_indices,
            test_size=0.50,
            random_state=seed,
            stratify=label_ids[remainder_indices],
        )
    except ValueError as exc:
        raise ValueError(
            "Could not create a stratified 70/15/15 split from these class "
            f"counts: {exc} Add more examples to each label."
        ) from exc
    return train_indices, validation_indices, test_indices


def compute_metrics(eval_prediction):
    predictions = eval_prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predicted_ids = np.argmax(predictions, axis=-1)
    return {
        "accuracy": accuracy_score(eval_prediction.label_ids, predicted_ids),
        "macro_f1": f1_score(
            eval_prediction.label_ids, predicted_ids, average="macro", zero_division=0
        ),
    }


class ClassWeightedTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs
    ):
        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels")
        outputs = model(**model_inputs)
        loss = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(outputs.logits.device)
        )(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def make_training_arguments(args, output_dir):
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    strategy_parameter = (
        "eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"
    )
    if strategy_parameter not in parameters or "load_best_model_at_end" not in parameters:
        raise RuntimeError(
            "This transformers version does not expose the evaluation and "
            "best-checkpoint options required for early stopping. Upgrade transformers."
        )

    values = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "data_seed": args.seed,
        strategy_parameter: "epoch",
        "logging_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "report_to": "none",
    }
    return TrainingArguments(
        **{name: value for name, value in values.items() if name in parameters}
    )


def make_dataset(frame, indices, label_to_id, tokenizer, max_length):
    subset = frame.iloc[indices]
    dataset = Dataset.from_dict(
        {
            "text": subset["review"].tolist(),
            "labels": [label_to_id[label] for label in subset["label"]],
        }
    )

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return dataset.map(tokenize_batch, batched=True, remove_columns=["text"])


def run_training(args):
    frame = load_and_validate_csv(args.csv, args.labels)
    train_indices, validation_indices, test_indices = make_stratified_splits(
        frame, args.labels, args.seed
    )
    label_to_id = {label: index for index, label in enumerate(args.labels)}

    print(
        "Validated "
        f"{len(frame)} reviews. Split: train={len(train_indices)}, "
        f"validation={len(validation_indices)}, test={len(test_indices)}."
    )
    print(f"Loading base checkpoint: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(args.labels),
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id,
    )

    datasets = {
        "train": make_dataset(
            frame, train_indices, label_to_id, tokenizer, args.max_length
        ),
        "validation": make_dataset(
            frame, validation_indices, label_to_id, tokenizer, args.max_length
        ),
        "test": make_dataset(frame, test_indices, label_to_id, tokenizer, args.max_length),
    }
    train_label_ids = [
        label_to_id[label] for label in frame.iloc[train_indices]["label"].tolist()
    ]
    class_counts = np.bincount(train_label_ids, minlength=len(args.labels))
    class_weights = torch.tensor(
        len(train_label_ids) / (len(args.labels) * class_counts),
        dtype=torch.float,
    )

    output_dir = Path(args.output_dir)
    training_args = make_training_arguments(args, output_dir)
    trainer_parameters = inspect.signature(Trainer.__init__).parameters
    trainer_options = {
        "model": model,
        "args": training_args,
        "train_dataset": datasets["train"],
        "eval_dataset": datasets["validation"],
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=args.patience)],
    }
    trainer = ClassWeightedTrainer(
        class_weights=class_weights,
        **{
            name: value
            for name, value in trainer_options.items()
            if name in trainer_parameters
        },
    )

    print("Fine-tuning with class-weighted loss and validation macro-F1 early stopping.")
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    prediction = trainer.predict(datasets["test"], metric_key_prefix="test")
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
    predicted_ids = np.argmax(logits, axis=-1)
    matrix = confusion_matrix(
        prediction.label_ids,
        predicted_ids,
        labels=list(range(len(args.labels))),
    )
    print(f"Test accuracy: {accuracy_score(prediction.label_ids, predicted_ids):.4f}")
    print(
        "Test macro-F1: "
        f"{f1_score(prediction.label_ids, predicted_ids, average='macro', zero_division=0):.4f}"
    )
    print("Test confusion matrix (rows=true, columns=predicted):")
    print("Labels: " + ", ".join(args.labels))
    print(matrix)
    print(f"Saved fine-tuned model and tokenizer to: {output_dir}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.max_length <= 0:
        parser.error("--epochs, --batch-size, and --max-length must be greater than zero.")
    if args.patience < 1:
        parser.error("--patience must be at least one evaluation.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be greater than zero.")
    try:
        run_training(args)
    except (ValueError, RuntimeError) as exc:
        print(f"Training could not start or complete: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
