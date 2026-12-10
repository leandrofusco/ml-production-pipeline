"""Train, tune a threshold on validation data, and evaluate a future test window."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import joblib,mlflow,numpy as np,pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score,brier_score_loss,f1_score,precision_score,recall_score,roc_auc_score
from churn_ml.data import make_synthetic_churn_data
from churn_ml.features import FEATURE_COLUMNS,TARGET,prepare_features,temporal_train_validation_test_split

def select_f1_threshold(y_true,probabilities)->float:
    """Select a demonstration threshold using validation data only."""
    probabilities=np.asarray(probabilities,dtype=float)
    candidates=[i/100 for i in range(5,96,5)]
    scores=[(f1_score(y_true,probabilities>=t,zero_division=0),t) for t in candidates]
    return float(max(scores,key=lambda item:(item[0],item[1]))[1])

def train(output_dir:Path,n_rows:int=6000,random_state:int=42)->dict:
    data=make_synthetic_churn_data(n_rows=n_rows,random_state=random_state)
    train_data,validation_data,test_data=temporal_train_validation_test_split(data)
    x_train,x_validation,x_test=map(prepare_features,(train_data,validation_data,test_data))
    y_train,y_validation,y_test=(part[TARGET] for part in (train_data,validation_data,test_data))
    model=LGBMClassifier(n_estimators=350,learning_rate=0.04,num_leaves=24,max_depth=-1,class_weight="balanced",random_state=random_state,verbosity=-1)
    model.fit(x_train,y_train,categorical_feature=["contract_type"])
    validation_probabilities=model.predict_proba(x_validation)[:,1]
    threshold=select_f1_threshold(y_validation,validation_probabilities)
    test_probabilities=model.predict_proba(x_test)[:,1]
    test_predictions=(test_probabilities>=threshold).astype(int)
    metrics={
      "roc_auc":float(roc_auc_score(y_test,test_probabilities)),
      "pr_auc":float(average_precision_score(y_test,test_probabilities)),
      "brier_score":float(brier_score_loss(y_test,test_probabilities)),
      "precision":float(precision_score(y_test,test_predictions,zero_division=0)),
      "recall":float(recall_score(y_test,test_predictions,zero_division=0)),
      "f1":float(f1_score(y_test,test_predictions,zero_division=0)),
      "selected_threshold":threshold,"train_rows":int(len(train_data)),
      "validation_rows":int(len(validation_data)),"test_rows":int(len(test_data)),
      "train_end":str(train_data.snapshot_date.max().date()),
      "validation_start":str(validation_data.snapshot_date.min().date()),
      "validation_end":str(validation_data.snapshot_date.max().date()),
      "test_start":str(test_data.snapshot_date.min().date()),"test_end":str(test_data.snapshot_date.max().date()),
      "feature_columns":FEATURE_COLUMNS,
      "threshold_selection":"max validation F1 over thresholds 0.05 to 0.95 in 0.05 increments"}
    output_dir.mkdir(parents=True,exist_ok=True)
    model_path=output_dir/"churn_model.joblib"; metrics_path=output_dir/"metrics.json"
    joblib.dump(model,model_path); metrics_path.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    mlflow.set_experiment("enterprise-churn-prediction")
    with mlflow.start_run(run_name="lightgbm-temporal-baseline"):
      mlflow.log_params({"model":"LightGBM","n_estimators":350,"learning_rate":0.04,"num_leaves":24,"random_state":random_state,"train_fraction":0.6,"validation_fraction":0.2})
      mlflow.log_metrics({k:v for k,v in metrics.items() if isinstance(v,(int,float))})
      mlflow.log_artifact(str(model_path)); mlflow.log_artifact(str(metrics_path))
    return metrics

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output-dir",type=Path,default=Path("artifacts")); parser.add_argument("--rows",type=int,default=6000); parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args(); print(json.dumps(train(args.output_dir,args.rows,args.seed),indent=2))
if __name__=="__main__": main()
