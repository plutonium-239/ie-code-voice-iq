from typing import Union, Tuple
from datetime import datetime
import logging
import sys

import optuna
import optuna_dashboard
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
import argparse
import plotly.express as px

from train import evaluate_binary

random_state = 1337

def evaluate_binary_returning(model, x, y, threshold=0.5) -> Tuple[float, float]:
	"""Evaluate a binary classifier and print metrics."""
	y_pred_probs = model.predict_proba(x)[:, 1]
	y_pred = (y_pred_probs > threshold).astype(int)
	# print(f"=== Binary model – {mode.upper()} === ({threshold=})")
	# metrics: dict = classification_report(y, y_pred, output_dict=True)
	auc: float = roc_auc_score(y, y_pred_probs)
	mcc = matthews_corrcoef(y, y_pred)

	return auc, mcc

def make_binary_model(trial: Union[optuna.Trial, optuna.trial.FrozenTrial], pos_scaling: float):
	model_bin = XGBClassifier(
		booster=trial.suggest_categorical('booster', ['gbtree', 'dart', ]),
		max_depth=trial.suggest_int('max_depth', 1, 10),
		learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
		n_estimators=trial.suggest_int('n_estimators', 10, 200, step=10),
		min_child_weight=trial.suggest_float('min_child_weight', 0, 10),
		subsample=trial.suggest_float('subsample', 0.05, 1.0, step=0.05),
		colsample_bytree=trial.suggest_float('colsample_bytree', 0.05, 1.0, step=0.05),
		min_split_loss=trial.suggest_float('min_split_loss', 0, 10),
		reg_alpha=trial.suggest_float('reg_alpha', 0, 10),
		reg_lambda=trial.suggest_float('reg_lambda', 0, 10),
		objective='binary:logistic',
		eval_metric='auc',
		scale_pos_weight=pos_scaling,
		random_state=random_state,
	)
	return model_bin

def train_one_kfolds(trial: optuna.Trial) -> Tuple[float, float]:
	# # Anomaly Binary Model
	all_metrics = []
	trial.set_user_attr('random_state', random_state)
	# since we are using stratified k fold cv, the pos_scaling will be identical for each fold.
	pos_scaling = (~y_binary).sum()/y_binary.sum() # #neg / #pos

	model_bin = make_binary_model(trial, pos_scaling)
	
	for train_idx, test_idx in skf.split(x, y_binary):
		model_bin.fit(x.iloc[train_idx], y_binary.iloc[train_idx])
		metrics = evaluate_binary_returning(model_bin, x.iloc[test_idx], y_binary.iloc[test_idx], threshold=args.threshold)
		all_metrics.append(metrics)
	trial.set_user_attr('all_metrics', str(all_metrics))
	return tuple(np.mean(all_metrics, axis=0).tolist())

def best_trial_analyzer(trial: optuna.trial.FrozenTrial):
	x_train, x_test, y_bin_train, y_bin_test = train_test_split(
		x, y_binary, test_size=0.2, stratify=y_binary, random_state=42,
	)
	pos_scaling = (~y_binary).sum()/y_binary.sum() # #neg / #pos
	model_bin = make_binary_model(trial, pos_scaling)
	model_bin.fit(x_train, y_bin_train)

	note = f'# Evaluations (Trial {trial.number})\n'
	note += f'`{trial.number},{trial.values[0]:.3f},{trial.values[1]:.3f}`\n'
	note += '## Train Set\n'
	note += evaluate_binary(model_bin, x_train, y_bin_train, 'train', threshold=args.threshold, markdown=True)
	note += '\n## Test Set\n'
	note += evaluate_binary(model_bin, x_test, y_bin_test, 'test', threshold=args.threshold, markdown=True)

	feat_imp = pd.Series(model_bin.feature_importances_, index=model_bin.feature_names_in_)
	feat_imp = feat_imp[feat_imp > 0].sort_values(ascending=False)

	note += '\n# Feature Importances\n```\n'
	note += feat_imp.to_string(length=True)
	note += '\n```\n'

	if args.track:
		optuna_dashboard.save_note(trial, note)
	else:
		print(note)
	# fig = px.bar(feat_imp, title="Feature Importances")
	# import ipdb; ipdb.set_trace()
	# optuna_dashboard.save_plotly_graph_object()

def main(args):
	study_name = args.resume_study or f"xgboost MCC {args.dataset.split('/')[-1].split('.')[0]} {datetime.now().strftime('%Y/%m/%d-%H:%M')}"
	if args.track:
		storage = optuna.storages.RDBStorage('sqlite:///optuna_studies.sqlite3')
	else:
		storage=None
	study = optuna.create_study(
		study_name=study_name,
		storage=storage,
		directions=["maximize", "maximize"],
		# sampler=optuna.samplers.GPSampler(), # GPSampler hangs for some reason -> its complexity is O(n^3) in no of finished trials
		sampler=optuna.samplers.TPESampler(),
		pruner=optuna.pruners.NopPruner(),
		load_if_exists=args.resume_study is not None
	)
	study.set_metric_names(['ROC-AUC-test', 'MCC-test'])
	if args.track:
		optuna_dashboard.set_objective_names(study, study.metric_names)
	study.optimize(train_one_kfolds, n_trials=args.num_trials, n_jobs=8, show_progress_bar=True)
	for t in study.best_trials:
		t.storage = storage
		t.study = study
		best_trial_analyzer(t)
	import ipdb; ipdb.set_trace()

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('dataset', type=str, help='Dataset to train and test on (splits will be made automatically)')
	parser.add_argument('--threshold', '-t', default=0.5, type=float, help='Classification threshold')
	parser.add_argument('--track', default=True, action=argparse.BooleanOptionalAction, help='Whether to track this study in Optuna Dashboard or not (default: True)')
	parser.add_argument('--num_trials', '-n', default=100, type=int, help='Number of optimization runs')
	parser.add_argument('--resume_study', type=str, help='Name of the study to resume (the study must exist in the database)')

	args = parser.parse_args()

	dataset = pd.read_parquet(args.dataset)
	dataset = dataset[dataset.emotion != "Vocal Fry / Disengagement"].reset_index(drop=True)

	x : pd.DataFrame = dataset.drop(columns=['call_id', 'start', 'end', 'emotion', 'is_anomaly'])
	y_binary : pd.Series = dataset['is_anomaly']	

	# x_train, x_test, y_bin_train, y_bin_test = train_test_split(
	# 	x, y_binary, test_size=0.2,
	# 	stratify=y_binary,
	# 	random_state=42,
	# )
	skf = StratifiedKFold(5)

	main(args)
