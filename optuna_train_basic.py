import argparse
import sys
from datetime import datetime

import evaluate
import numpy as np
import optuna
import torch
from datasets import load_dataset
from loguru import logger
from sklearn.utils import compute_class_weight
from transformers import EvalPrediction, Trainer, TrainingArguments

import models
from train_basic import VariableLengthSequenceCollator

logger.remove()
logger.add(
    sys.stderr,
    level='INFO',
    format="<dim>{time:YYYY-MM-DD HH:mm:ss zz} [{function}]</> <level>{level.name:.4} {message}</>",
)


def main(args):
    args.dataset_name="IEnergizer-AI/speech-anomalies"
    args.label_column="emotion"
    args.lld_column="lld"
    # training_args : TrainingArguments = allargs.train
    dataset = load_dataset(args.dataset_name, split="train")
    eval_dataset = load_dataset(args.dataset_name, split="test")

    def prepare_dataset(sample, mean, std):
        # collator is responsible for padding (called automatically by trainer)
        # also normalize here
        sample["input_values"] = (np.asarray(sample[args.lld_column]) - mean)/std
        sample["labels"] = sample[args.label_column]
        # length needs to be added if we want to use training_args.group_by_length (which reduces compute wasted on padding)
        sample["length"] = len(sample[args.lld_column])
        return sample

    # Extract number of labels from the dataset features
    num_labels = dataset.features[args.label_column].num_classes
    id2label = {str(i): name for i, name in enumerate(dataset.features[args.label_column].names)}
    label2id = {name: str(i) for i, name in enumerate(dataset.features[args.label_column].names)}
    label_names = dataset.features[args.label_column].names
    num_features = dataset.features[args.lld_column].shape[1]

    dataset.set_format('numpy')
    eval_dataset.set_format('numpy')

    # normalize each column over all samples
    all_values = np.concatenate([*dataset[args.lld_column]]) # [S1+S2+...+Sn, 26]
    mean = all_values.mean(axis=0)
    std = all_values.std(axis=0) + 1e-9
    all_labels = np.asarray(dataset[args.label_column])
    _loss_scaling = torch.from_numpy(compute_class_weight(class_weight='balanced', classes=np.arange(num_labels), y=all_labels)).float()

    dataset.set_format('torch')
    eval_dataset.set_format('torch')

    train_dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names, num_proc=8, fn_kwargs={'mean': mean, 'std': std})
    eval_dataset = eval_dataset.map(prepare_dataset, remove_columns=eval_dataset.column_names, num_proc=8, fn_kwargs={'mean': mean, 'std': std})

    data_collator = VariableLengthSequenceCollator()
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    roc_auc_metric = evaluate.load("roc_auc", "multiclass")
    mcc_metric = evaluate.load("matthews_correlation")

    # assumed in f1_binary
    assert label2id["Neutral"] == "0"

    def compute_metrics(eval_pred: EvalPrediction):
        predictions = np.argmax(eval_pred.predictions, axis=1)
        labels = eval_pred.label_ids
        probs = torch.softmax(torch.from_numpy(eval_pred.predictions), dim=1).numpy()
        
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

    def model_init(trial: optuna.Trial):
        if trial is None:
            config = models.Conv1DConfig(hidden_channels=128, num_hidden_layers=1)
            config.num_classes = num_labels
            config.input_dim = num_features
            return models.get_model("conv1d", config)
        
        model_name = trial.params['model_name_or_path']

        if model_name == "conv1d":
            model_config = models.Conv1DConfig(
                hidden_channels=trial.suggest_categorical("hidden_channels", [128, 256, 512, 1024, 2048, 4096]),
                num_hidden_layers=trial.suggest_int("num_hidden_layers", 1, 12),
                pooling=trial.suggest_categorical("pooling", ["mean", "max"]),
                activation=trial.suggest_categorical("activation", ["relu", "silu"]),
                dropout=trial.suggest_float("dropout", 0, 0.5, step=0.05),
                residual=trial.suggest_categorical("residual", [True, False]),
                scale_loss=trial.suggest_categorical("scale_loss", [True, False]),
                loss_type=trial.suggest_categorical("loss_type", ["xent", "customhxent"]),
            )
        else:
            model_config = models.MambaCustomConfig(
                hidden_size=trial.suggest_categorical("hidden_size", [128, 256, 512, 768, 1024]),
                num_hidden_layers=trial.suggest_int("num_hidden_layers", 1, 32),
                mamba_version=trial.suggest_categorical("mamba_version", ["mamba", "mamba2"]),
                bidirectional=trial.suggest_categorical("bidirectional", [True, False]),
                state_size=trial.suggest_categorical("state_size", [16, 32, 64, 128, 256]),
                feature_projector=trial.suggest_categorical("feature_projector", ["conv", "linear"]),
                scale_loss=trial.suggest_categorical("scale_loss", [True, False]),
                loss_type=trial.suggest_categorical("loss_type", ["xent", "customhxent"]),
            )
            if model_config.mamba_version == 'mamba2':
                model_config.num_heads = trial.suggest_categorical("num_heads", [8, 16, 24, 32])
                hd = model_config.hidden_size * model_config.expand / model_config.num_heads
                if not hd.is_integer():
                    raise optuna.TrialPruned()
                model_config.head_dim = int(hd)

        if model_config.scale_loss:
            model_config._loss_scaling = _loss_scaling

        model_config.num_classes = num_labels
        model_config.input_dim = num_features

        logger.info(f"Decided to run with {model_config}")
        model = models.get_model(model_name, model_config)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        trial.set_user_attr('num_params', f"{num_params/1e6:.2f}M")
        if num_params > args.size_thresh:
            logger.warning(f"Trial {trial.number} has {num_params/1e6:.2f}M parameters, which is too large. Pruning.")
            raise optuna.TrialPruned()
        return model

    # Trainer automatically merges these into training_args per trial
    def hp_space(trial: optuna.Trial):
        if args.force_model is None:
            model_name = trial.suggest_categorical("model_name_or_path", ["conv1d", "mamba"])
        else:
            model_name = trial.suggest_categorical("model_name_or_path", [args.force_model])

        return {
            "gradient_checkpointing": True if model_name == "mamba" else False,
            "gradient_accumulation_steps": 4 if model_name == "mamba" else 1,
            "per_device_train_batch_size": 16 if model_name == "mamba" else 64,
            "learning_rate": trial.suggest_float("learning_rate", 1e-7, 1e-4, log=True),
            "lr_scheduler_type": trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine", "constant"]),
            "weight_decay": trial.suggest_categorical("weight_decay", [0, 0.01, 0.1]),
        }

    study_name = (
        args.resume_study
        or f"DL_Search_{args.dataset_name.replace('/', '-')}_{args.force_model or ''}_{datetime.now().strftime('%d%b%yT%H%M')}"
    )

    # 3. Base Training Arguments
    training_args = TrainingArguments(
        output_dir=f"./optuna_runs/{study_name}",
        do_train=True,
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        num_train_epochs=20,
        metric_for_best_model="mcc",  # MUST match the key returned by compute_metrics
        greater_is_better=True,
        save_total_limit=1,
        auto_find_batch_size=True,
        report_to=[],                      # Prevent MLflow/Comet spam per trial
        # disable_tqdm=True,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing_kwargs= {'use_reentrant': True},
        seed=1337
    )

    # 4. Initialize Trainer
    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    logger.info("Starting HF Trainer Hyperparameter Search...")

    def compute_objective(metrics: dict[str, float]) -> float:
        best_metric = trainer.state.best_metric
        if trainer.state.best_global_step is None:
            # : minimum MCC = -1, not 0.
            best_metric = -1
        assert best_metric is not None
        if trainer.state.epoch == trainer.state.num_train_epochs:
            logger.success(f"Best metric occured at step {trainer.state.best_global_step // len(trainer.get_train_dataloader()) } with value {best_metric}")
        return best_metric

    # We pass Optuna-specific study configs directly as kwargs
    best_run = trainer.hyperparameter_search(
        direction="maximize",
        backend="optuna",
        n_trials=args.num_trials,
        compute_objective=compute_objective,
        hp_space=hp_space,
        # The following kwargs are passed straight through to optuna.create_study()
        storage="sqlite:///optuna_studies_llds.sqlite3",
        study_name=study_name,
        load_if_exists=args.resume_study is not None,
        sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.HyperbandPruner() if args.prune else optuna.pruners.NopPruner(),
    )
    
    logger.success(f"\nBest Run:\n{best_run}")
    import ipdb; ipdb.set_trace()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_trials", "-n", default=100, type=int, help="Number of optimization runs")
    parser.add_argument("--force_model", type=str, help="If you want to only force a single model_name")
    parser.add_argument("--resume_study", type=str, help="Name of the study to resume")
    parser.add_argument("--size_thresh", default=50e6, type=float, help="Dont allow trials with more than this size to proceed (e.g. 50e6)")
    parser.add_argument("--prune", default=False, action=argparse.BooleanOptionalAction, help="Whether to stop runs early")

    args = parser.parse_args()
    main(args)