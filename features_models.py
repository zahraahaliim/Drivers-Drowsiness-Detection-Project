import os
import datetime
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
from mage_ai.data_preparation.decorators import data_loader, transformer, data_exporter

LABEL2ID = {'awake': 0, 'drowsy': 1, 'yawning': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

@data_loader
def load_feature_csv(csv_path: str, *args, **kwargs):
    df = pd.read_csv(csv_path)
    return df

@transformer
def train_tabular_models(df: pd.DataFrame, *args, **kwargs):
    X = df[['EAR', 'MAR', 'Pitch', 'Yaw', 'Roll']]
    y = df['Label'].map(LABEL2ID)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    mlflow.set_experiment("Drowsiness Detection Tabular Models")

    results = {}

    with mlflow.start_run(run_name="XGBoost_Model") as run:
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)

        xgb_params = {
            "objective": "multi:softprob",
            "num_class": 3,
            "learning_rate": 0.05,
            "max_depth": 7,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "gamma": 0.2,
            "min_child_weight": 5,
            "reg_alpha": 0.3,
            "reg_lambda": 1.5,
            "eval_metric": "mlogloss",
            "seed": 42
        }

        model = xgb.train(xgb_params, dtrain, num_boost_round=800,
                          evals=[(dtrain, "train"), (dval, "eval")],
                          early_stopping_rounds=30, verbose_eval=False)

        dtest = xgb.DMatrix(X_test)
        preds = model.predict(dtest).argmax(axis=1)

        report = classification_report(y_test, preds, output_dict=True, target_names=LABEL2ID.keys())
        cm = confusion_matrix(y_test, preds)

        mlflow.log_metrics({"test_accuracy": report['accuracy']})
        mlflow.log_dict(report, "xgb_classification_report.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "xgb_confusion_matrix.json")

        model_uri = "xgboost_model"
        mlflow.xgboost.log_model(model, artifact_path=model_uri)

        client = MlflowClient()
        model_path = f"runs:/{run.info.run_id}/{model_uri}"
        client.create_registered_model("XGB_Drowsiness")
        client.create_model_version("XGB_Drowsiness", model_path, run.info.run_id)

        results['xgboost'] = {
            "run_id": run.info.run_id,
            "metrics": report,
            "confusion_matrix": cm.tolist(),
            "model_uri": model_path
        }

    with mlflow.start_run(run_name="LightGBM_Model") as run:
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val)

        lgb_params = {
            'objective': 'multiclass',
            'num_class': 3,
            'learning_rate': 0.05,
            'max_depth': 6,
            'num_leaves': 50,
            'metric': 'multi_logloss',
            'verbose': -1,
            'seed': 42,
            'reg_alpha': 0.5,
            'reg_lambda': 1.2,
            'feature_fraction': 0.85,
            'bagging_fraction': 0.85,
            'bagging_freq': 5,
            'min_data_in_leaf': 30
        }

        model = lgb.train(lgb_params, train_data, num_boost_round=800,
                          valid_sets=[train_data, val_data],
                          valid_names=['train', 'eval'],
                          callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])

        preds = model.predict(X_test).argmax(axis=1)
        report = classification_report(y_test, preds, output_dict=True, target_names=LABEL2ID.keys())
        cm = confusion_matrix(y_test, preds)

        mlflow.log_metrics({"test_accuracy": report['accuracy']})
        mlflow.log_dict(report, "lgb_classification_report.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "lgb_confusion_matrix.json")

        model_uri = "lightgbm_model"
        mlflow.lightgbm.log_model(model, artifact_path=model_uri)

        client = MlflowClient()
        model_path = f"runs:/{run.info.run_id}/{model_uri}"
        client.create_registered_model("LGB_Drowsiness")
        client.create_model_version("LGB_Drowsiness", model_path, run.info.run_id)

        results['lightgbm'] = {
            "run_id": run.info.run_id,
            "metrics": report,
            "confusion_matrix": cm.tolist(),
            "model_uri": model_path
        }

    with mlflow.start_run(run_name="RandomForest_Model") as run:
        rf = RandomForestClassifier(n_estimators=500, random_state=42,
                                    oob_score=True, min_samples_split=10,
                                    min_samples_leaf=5, max_features='sqrt')
        rf.fit(X_train, y_train)
        preds = rf.predict(X_test)

        report = classification_report(y_test, preds, output_dict=True, target_names=LABEL2ID.keys())
        cm = confusion_matrix(y_test, preds)

        mlflow.log_metrics({"test_accuracy": report['accuracy']})
        mlflow.log_dict(report, "rf_classification_report.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "rf_confusion_matrix.json")

        model_uri = "randomforest_model"
        mlflow.sklearn.log_model(rf, artifact_path=model_uri)

        client = MlflowClient()
        model_path = f"runs:/{run.info.run_id}/{model_uri}"
        client.create_registered_model("RF_Drowsiness")
        client.create_model_version("RF_Drowsiness", model_path, run.info.run_id)

        results['randomforest'] = {
            "run_id": run.info.run_id,
            "metrics": report,
            "confusion_matrix": cm.tolist(),
            "model_uri": model_path
        }

    with mlflow.start_run(run_name="LogisticRegression_Model") as run:
        logreg = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs', random_state=42)
        logreg.fit(X_train, y_train)
        preds = logreg.predict(X_test)

        report = classification_report(y_test, preds, output_dict=True, target_names=LABEL2ID.keys())
        cm = confusion_matrix(y_test, preds)

        mlflow.log_metrics({"test_accuracy": report['accuracy']})
        mlflow.log_dict(report, "logreg_classification_report.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "logreg_confusion_matrix.json")

        model_uri = "logistic_regression_model"
        mlflow.sklearn.log_model(logreg, artifact_path=model_uri)

        client = MlflowClient()
        model_path = f"runs:/{run.info.run_id}/{model_uri}"
        client.create_registered_model("LogReg_Drowsiness")
        client.create_model_version("LogReg_Drowsiness", model_path, run.info.run_id)

        results['logistic_regression'] = {
            "run_id": run.info.run_id,
            "metrics": report,
            "confusion_matrix": cm.tolist(),
            "model_uri": model_path
        }

    with mlflow.start_run(run_name="SVC_Model") as run:
        svc = SVC(C=10, gamma='auto', kernel='rbf', probability=True)
        svc.fit(X_train, y_train)
        preds = svc.predict(X_test)

        report = classification_report(y_test, preds, output_dict=True, target_names=LABEL2ID.keys())
        cm = confusion_matrix(y_test, preds)

        mlflow.log_metrics({"test_accuracy": report['accuracy']})
        mlflow.log_dict(report, "svc_classification_report.json")
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "svc_confusion_matrix.json")

        model_uri = "svc_model"
        mlflow.sklearn.log_model(svc, artifact_path=model_uri)

        client = MlflowClient()
        model_path = f"runs:/{run.info.run_id}/{model_uri}"
        client.create_registered_model("SVC_Drowsiness")
        client.create_model_version("SVC_Drowsiness", model_path, run.info.run_id)

        results['svc'] = {
            "run_id": run.info.run_id,
            "metrics": report,
            "confusion_matrix": cm.tolist(),
            "model_uri": model_path
        }

    return results

@data_exporter
def summarize_results(results: dict, *args, **kwargs):
    for model_name, data in results.items():
        print(f"Model: {model_name.upper()}")
        print(f"  Run ID: {data['run_id']}")
        print(f"  URI: {data['model_uri']}")
        print(f"  Accuracy: {data['metrics']['accuracy']:.4f}\n")
    return results
