import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
import plotext as plt
import argparse

plt.theme('pro')


def evaluate_binary(model, x, y, mode='train'):
	"""Evaluate a binary classifier and print metrics."""
	y_pred = model.predict(x)
	print(f"=== Binary model – {mode.upper()} ===")
	print(classification_report(y, y_pred))
	print("ROC-AUC:", roc_auc_score(y, model.predict_proba(x)[:, 1]))


def evaluate_multiclass(model, x, y, label_names, mode='train'):
	"""Evaluate a multi-class classifier and print/plot metrics."""
	y_pred = model.predict(x)
	print(f"\n=== Multi-class model – {mode.upper()} ===")
	print(classification_report(y, y_pred, target_names=label_names, labels=range(len(label_names)), zero_division=0))
	print("ROC-AUC (ovr):", roc_auc_score(y, model.predict_proba(x), multi_class="ovr", labels=range(len(label_names))))

	plt.clf()
	plt.cmatrix(y.values, y_pred, color=(51,198,226), labels=label_names)
	plt.plot_size(width=280, height=40)
	plt.show()

class_map = {
	'Neutral': 0,
	'Cognitive Load / Hesitation': 1,
	'Cold Anger / Tension': 2,
	'Hot Anger / Aggression': 3,
	'Psychological Distress': 4,
	'Vocal Fry / Disengagement': 5,
}

def main(args):
	dataset = pd.read_parquet(args.dataset)
	dataset = dataset[dataset.emotion != "Vocal Fry / Disengagement"]

	x = dataset.drop(columns=['call_id', 'start','end','emotion', 'is_anomaly'])
	y_binary = dataset['is_anomaly']

	_y = dataset['emotion'].astype('category')
	y_multi = _y.cat.codes
	label_names = _y.cat.categories

	x_train, x_test, y_multi_train, y_multi_test, y_bin_train, y_bin_test, indx_train, indx_test = train_test_split(
		x, y_multi, y_binary, np.arange(len(dataset)), test_size=0.2, random_state=42,
		stratify=y_multi
	)
	import ipdb; ipdb.set_trace()
	# _y.take()
	y_multi_train = y_multi_train[y_bin_train]
	y_multi_test = y_multi_test[y_bin_test]
	

	# # Anomaly Binary Model

	pos_scaling = (~y_bin_train).sum()/y_bin_train.sum() # #neg / #pos
	
	model_bin = XGBClassifier(scale_pos_weight=pos_scaling)
	model_bin.fit(x_train, y_bin_train)

	evaluate_binary(model_bin, x_train, y_bin_train, 'train')
	evaluate_binary(model_bin, x_test, y_bin_test, 'test')


	# # Anomaly Multi Model

	sample_weights = compute_sample_weight(class_weight='balanced', y=y_multi_train)
	import ipdb; ipdb.set_trace()
	
	model = XGBClassifier()
	model.fit(x_train, y_multi_train, sample_weight=sample_weights)

	evaluate_multiclass(model, x_train, y_multi_train, label_names, 'train')
	evaluate_multiclass(model, x_test, y_multi_test, label_names, 'test')

	import ptpython; ptpython.embed(globals(), locals())

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('dataset', type=str, help='Dataset to train and test on (splits will be made automatically)')
	args = parser.parse_args()

	main(args)
