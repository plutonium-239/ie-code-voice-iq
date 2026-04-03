import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import comet_ml
import evaluate
import mlflow
import mlflow.config
import numpy as np
from sklearn.utils import compute_class_weight
import torch
from datasets import load_dataset
from loguru import logger
from simple_parsing import ArgumentGenerationMode, ArgumentParser, subgroups
from transformers import (
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import models

logger.remove()
logger.add(
    sys.stderr,
    level='INFO',
    format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{function}]</> <level>{level.name:.4} {message}</>",
)

@dataclass
class VariableLengthSequenceCollator:
    """
    A simple collator that pads variable-length sequences (both 1D raw audio and 2D LLDs)
    to the maximum length in the batch.
    """
    def __call__(self, features: List[Dict[str, Union[torch.Tensor, int]]]) -> Dict[str, torch.Tensor]:
        # Extract inputs and labels
        input_values = [feature["input_values"].float() for feature in features]
        labels = [feature["labels"] for feature in features]

        # Pad sequences to max length in this batch
        # batch_first=True returns shape (batch_size, seq_len, num_features)
        input_values_padded = torch.nn.utils.rnn.pad_sequence(input_values, batch_first=True, padding_value=0.0)

        # Create an attention mask (1 for real data, 0 for padding)
        # We look at the first feature dimension to determine length
        attention_mask = torch.zeros(input_values_padded.shape[:2], dtype=torch.long)
        for i, seq in enumerate(input_values):
            attention_mask[i, :len(seq)] = 1

        return {
            "input_values": input_values_padded,
            "attention_mask": attention_mask,
            "labels": torch.tensor(labels, dtype=torch.long),
        }

@dataclass
class ModelDataArguments:
    # The name of the dataset to use (via the datasets library)
    dataset_name: str
    # Path to pretrained model or model identifier from huggingface.co/models
    model_name_or_path: str = "facebook/wav2vec2-base"
    # The configuration name of the dataset to use
    dataset_config: str | None = None
    # Name of the column containing low level audio features
    lld_column: str = "lld"
    # Name of the label column
    label_column: str = "emotion"
    # extra model config (has model specific args!)
    model_config: models.CustomConfig = subgroups({'conv1d': models.Conv1DConfig, 'mamba': models.MambaCustomConfig}, default='conv1d')

def main():
    parser = ArgumentParser(add_config_path_arg=True, argument_generation_mode=ArgumentGenerationMode.BOTH)
    parser.add_arguments(ModelDataArguments, dest="x")
    parser.add_arguments(TrainingArguments, dest="train")
    allargs = parser.parse_args()
    args : ModelDataArguments = allargs.x
    training_args : TrainingArguments = allargs.train
    model_config : models.CustomConfig = args.model_config

    mlflow.set_experiment('LLDs')
    # os.environ["MLFLOW_EXPERIMENT_NAME"] = 
    # os.environ["MLFLOW_FLATTEN_PARAMS"] = "1"
    mlflow.config.enable_system_metrics_logging()
    mlflow.config.set_system_metrics_sampling_interval(5)
    comet_ml.login(workspace='ieai', project_name='LLDs')

    logger.info(f"Loading dataset {args.dataset_name}")
    dataset = load_dataset(args.dataset_name, args.dataset_config, split="train") # using 10% for quick testing, remove `[:10%]` for full run
    eval_dataset = load_dataset(args.dataset_name, args.dataset_config, split="test") # adjust split name if needed

    # 3. Prepare Dataset
    def prepare_dataset(sample, mean, std):
        # collator is responsible for padding (called automatically by trainer)
        # also normalize here
        sample["input_values"] = (np.asarray(sample[args.lld_column]) - mean)/std
        sample["labels"] = sample[args.label_column]
        # length needs to be added if we want to use training_args.group_by_length (which reduces compute wasted on padding)
        sample["length"] = len(sample[args.lld_column])
        return sample

    logger.info(f"Processing datasets with lengths {len(dataset)}, {len(eval_dataset)}")

    # Extract number of labels from the dataset features
    num_labels = dataset.features[args.label_column].num_classes
    id2label = {str(i): name for i, name in enumerate(dataset.features[args.label_column].names)}
    label2id = {name: str(i) for i, name in enumerate(dataset.features[args.label_column].names)}
    label_names = dataset.features[args.label_column].names
    num_features = dataset.features[args.lld_column].shape[1]
    model_config.num_classes = num_labels
    model_config.input_dim = num_features

    dataset.set_format('numpy')
    eval_dataset.set_format('numpy')

    # normalize each column over all samples
    all_values = np.concatenate([*dataset[args.lld_column]]) # [S1+S2+...+Sn, 26]
    mean = all_values.mean(axis=0)
    std = all_values.std(axis=0) + 1e-9
    if model_config.scale_loss:
        all_labels = np.asarray(dataset[args.label_column])
        model_config._loss_scaling = torch.from_numpy(compute_class_weight(class_weight='balanced', classes=np.arange(num_labels), y=all_labels)).float()

    dataset.set_format('torch')
    eval_dataset.set_format('torch')

    train_dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names, num_proc=8, fn_kwargs={'mean': mean, 'std': std})
    eval_dataset = eval_dataset.map(prepare_dataset, remove_columns=eval_dataset.column_names, num_proc=8, fn_kwargs={'mean': mean, 'std': std})

    # 4. Setup Metrics and Collator
    data_collator = VariableLengthSequenceCollator()
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    roc_auc_metric = evaluate.load("roc_auc", "multiclass")
    mcc_metric = evaluate.load("matthews_correlation")

    # 1. Load Processor and Model
    logger.info(f"Loading model {args.model_name_or_path}")
    model = models.get_model(args.model_name_or_path, model_config)
    logger.critical(f'No. of trainable parameters {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M')

    # assumed in f1_binary
    assert label2id["Neutral"] == "0"

    def compute_metrics(eval_pred: EvalPrediction):
        predictions = np.argmax(eval_pred.predictions, axis=1)
        labels = eval_pred.label_ids
        probs = torch.softmax(torch.from_numpy(eval_pred.predictions), dim=1).numpy()
        comet_ml.get_running_experiment().log_confusion_matrix(y_true=labels, y_predicted=predictions, labels=label_names)

        # probability of neutral is col 0, probability of not-neutral is sum of all other columns
        probs_binary = probs[:, 1:].sum(axis=-1)[:, None]

        return {
            "accuracy": accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"],
            "f1": f1_metric.compute(predictions=predictions, references=labels, average="weighted")["f1"],
            # using average="binary" with a pos_class doesn't work for us as we only have a defined negitive class (0), all other classes are positive.
            "f1_binary": f1_metric.compute(predictions=predictions.astype(bool).astype(int), references=labels.astype(bool).astype(int))["f1"],
            "roc_auc": roc_auc_metric.compute(prediction_scores=probs, references=labels, multi_class="ovr")["roc_auc"],
            "roc_auc_binary": roc_auc_metric.compute(prediction_scores=probs_binary, references=labels.astype(bool).astype(int))["roc_auc"],
            "mcc": mcc_metric.compute(predictions=predictions, references=labels)["matthews_correlation"],
        }

    # 4. Configure Training Arguments
    training_args.group_by_length = True
    # training_args.gradient_checkpointing = True
    training_args.bf16 = torch.cuda.is_available()
    training_args.output_dir = (Path(training_args.output_dir) / f"{datetime.now().strftime('%d%b%yT%H%M')}/" ).as_posix()

    mlflow.start_run()
    mlflow.log_params(asdict(args))

    # 5. Initialize Trainer and Train
    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=[PrinterCallback()]
    )

    logger.info("Starting training")
    trainer.train()

    logger.success(f"Saving final model to {training_args.output_dir}")
    trainer.save_model(training_args.output_dir)
    logger.success("Training completed")
    mlflow.end_run()

class PrinterCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, logs=None, **kwargs):
        logger.info(
            f"Max Allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
            f" | Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB"
            f" | Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB"
        )

if __name__ == "__main__":
    main()
