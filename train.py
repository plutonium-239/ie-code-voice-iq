import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, matthews_corrcoef
from sklearn.utils.class_weight import compute_sample_weight
import plotext as plt
import argparse

plt.theme('pro')


def evaluate_binary(model, x, y, mode='train', threshold=0.5, markdown=False):
	"""Evaluate a binary classifier and print metrics."""
	y_pred_probs = model.predict_proba(x)[:, 1]
	y_pred = (y_pred_probs > threshold).astype(int)
	res = ''
	res += f"=== Binary model – {mode.upper()} === ({threshold=})\n"
	if markdown:
		res += '```\n'
	res += classification_report(y, y_pred) + '\n'
	res += f"ROC-AUC: {roc_auc_score(y, y_pred_probs)}\n"
	res += f"MCC: {matthews_corrcoef(y, y_pred)}\n"
	if markdown:
		res += '```\n'
	return res

def evaluate_multiclass(model, x, y, label_names, mode='train', threshold=0.5):
	"""Evaluate a multi-class classifier and print/plot metrics."""
	y_pred_probs = model.predict_proba(x)
	y_pred = np.argmax(y_pred_probs > threshold, axis=-1)
	print(f"\n=== Multi-class model – {mode.upper()} === ({threshold=})")
	print(classification_report(y, y_pred, target_names=label_names, labels=range(len(label_names)), zero_division=0))
	print("ROC-AUC (ovr):", roc_auc_score(y, y_pred_probs, multi_class="ovr", labels=range(len(label_names))))

	plt.clf()
	plt.cmatrix(y.values, y_pred, color=(51,198,226), labels=label_names)
	plt.plot_size(width=280, height=40)
	plt.show()

class_map = {
	0: 'Neutral',
	1: 'Cognitive Load / Hesitation',
	2: 'Cold Anger / Tension',
	3: 'Hot Anger / Aggression',
	4: 'Psychological Distress',
	5: 'Vocal Fry / Disengagement',
}

def main(args, params={}):
	dataset = pd.read_parquet(args.dataset)
	dataset = dataset[dataset.emotion != "Vocal Fry / Disengagement"]

	x = dataset.drop(columns=['call_id', 'start','end','emotion', 'is_anomaly'])
	y_binary = dataset['is_anomaly']	

	x_train, x_test, y_bin_train, y_bin_test = train_test_split(
		x, y_binary, test_size=0.2,
		stratify=y_binary
	)
	# import ipdb; ipdb.set_trace()


	# # Anomaly Binary Model

	pos_scaling = (~y_bin_train).sum()/y_bin_train.sum() # #neg / #pos
	
	model_bin = XGBClassifier(
	    eval_metric='auc',
		scale_pos_weight=pos_scaling,
	    random_state=42,
	    **params
	)
	model_bin.fit(x_train, y_bin_train)

	print(evaluate_binary(model_bin, x_train, y_bin_train, 'train', threshold=args.threshold))
	print(evaluate_binary(model_bin, x_test, y_bin_test, 'test', threshold=args.threshold))

	return

	# # Anomaly Multi Model
	import ipdb; ipdb.set_trace()

	x_multi = x[y_binary]
	_y = dataset[y_binary]['emotion'].astype('category')
	y_multi = _y.cat.codes
	label_names = _y.cat.categories.map(class_map)
	x_multi_train, x_multi_test, y_multi_train, y_multi_test = train_test_split(x_multi, y_multi, test_size=0.2, random_state=42, stratify=y_multi)

	sample_weights = compute_sample_weight(class_weight='balanced', y=y_multi_train)

	model = XGBClassifier()
	model.fit(x_multi_train, y_multi_train, sample_weight=sample_weights)

	evaluate_multiclass(model, x_multi_train, y_multi_train, label_names, 'train')
	evaluate_multiclass(model, x_multi_test, y_multi_test, label_names, 'test')

	import ptpython; ptpython.embed(globals(), locals())

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('dataset', type=str, help='Dataset to train and test on (splits will be made automatically)')
	parser.add_argument('--threshold', '-t', default=0.5, type=float, help='Classification threshold')

	args = parser.parse_args()

	main(args)
