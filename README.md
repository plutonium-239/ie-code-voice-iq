# voice-iq

Branches:

- main/         Audio and text QA, labelling, reports, anomaly detection.
- x_train_xgb/  XGBoost training with Optuna hyperparameter search (train.py,
                train_bayoptimize.py, train_bayoptimize_multi.py, data_train.py).
- x_train_deep/ Deep learning training with Optuna (models.py, train_basic.py,
                train_w2v2_head.py, optuna_train_basic.py, data_train.py).
- x_labelling/  Labelling adapted for the new "gemini-high" label source.

The branches share most of their files.