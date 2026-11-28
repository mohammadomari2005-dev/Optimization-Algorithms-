import time 
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from evaluate import evaluate
from pathlib import Path
from plot_baselines import plot_model_results

train =pd.read_parquet("data/splits/train.parquet")
val= pd.read_parquet("data/splits/val.parquet")
pre =joblib.load("models/preprocessor.joblib")
x_train=pre.transform(train)
y_train=train["attack_cat"]
x_val=pre.transform(val)
y_val=val["attack_cat"]
def save_baseline_results(model_name,row,training_time):
    comparison_file=Path("results/baseline_comparison.csv")
    comparison_file.parent.mkdir(parents=True,exist_ok=True)
    baseline_result={"model":model_name,"feature_set":"full","original_features":41,"processed_features":x_train.shape[1],"accuracy":row["accuracy"],"precision":row["precision"],"recall":row["recall"],"macro_f1":row["macro_f1"],"training_time_s":training_time}
    results =pd.DataFrame([baseline_result])
    if comparison_file.exists():
        old_results=pd.read_csv(comparison_file)
        results=pd.concat([old_results,results],ignore_index=True)
    results=results.drop_duplicates(subset=["model","feature_set"],keep="last")
    results.to_csv(comparison_file, index=False)
    print(f"\nBaseline saved: {model_name}")

def train_and_evaluate(model,model_name,model_id):
    if isinstance(model,XGBClassifier):
        encoder=LabelEncoder()
        y_train_encoded=encoder.fit_transform(y_train)
        start=time.perf_counter()
        model.fit(x_train,y_train_encoded)
        training_time=time.perf_counter()-start
        y_pred_encoded=model.predict(x_val)
        y_pred=encoder.inverse_transform(y_pred_encoded.astype(int))
        joblib.dump(encoder,f"models/{model_id}_encoder.joblib")
    else:
        start=time.perf_counter()
        model.fit(x_train,y_train)
        training_time=time.perf_counter()-start
        y_pred=model.predict(x_val)
    row,cm=evaluate(y_val,y_pred,model=model_name,scenario="baseline_full_features")
    joblib.dump(model,f"models/{model_id}.joblib")
    print(f"\n{model_name} Results")

    print("Accuracy:", row["accuracy"])
    print("Macro Precision:", row["precision"])
    print("Macro Recall:", row["recall"])
    print("Macro F1:", row["macro_f1"])
    print("Training Time:", training_time)

    print("\nConfusion Matrix:")
    print(cm)
    save_baseline_results(model_name,row,training_time)
    plot_model_results(y_val,y_pred,model_name,model_id)
    return row,cm,training_time

if __name__=="__main__":
    #lr_model=LogisticRegression(max_iter=1000,random_state=42)
    #row,cm,training_time=train_and_evaluate(lr_model,"Logistic Regression","logistic_regression")

    #rf_model=RandomForestClassifier(n_estimators=50,random_state=42,n_jobs=-1)
    #rf_row,rf_cm,rf_training_time=train_and_evaluate(rf_model,"Random Forest","random_forest")
    #xgb_model=XGBClassifier(n_estimators=50,max_depth=6,learning_rate=0.1,objective="multi:softprob",random_state=42,n_jobs=-1,tree_method="hist",eval_metric="mlogloss")
    #xgb_row,xgb_cm,xgb_training_time=train_and_evaluate(xgb_model,"XGBoost","xgboost")
    mlp_model=MLPClassifier(hidden_layer_sizes=(64,32),activation="relu",solver="adam",learning_rate_init=0.001,batch_size=256,max_iter=100,random_state=42)
    mlp_row,mlp_cm,mlp_training_time=train_and_evaluate(mlp_model,"MLP","mlp")