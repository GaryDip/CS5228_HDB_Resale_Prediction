import os
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history, 
                        output_path, use_features):

    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs = range(1, len(train_rmse_history) + 1)
    
    # RMSE曲线
    ax1.plot(epochs, train_rmse_history, 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, val_rmse_history, 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('RMSE')
    ax1.set_title('RMSE Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, train_mape_history, 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, val_mape_history, 'r-', label='Validation', linewidth=2)
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('MAPE (%)')
    ax2.set_title('MAPE Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    feature_type = "Selected Features" if use_features else "All Features"
    fig.suptitle(f'CatBoost Training - {feature_type}', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def calculate_mape(y_true, y_pred):
    """Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100


def prepare_data(df: pd.DataFrame, target_col: str, categorical_cols: list, 
                numerical_cols: list, target_standardize: bool = False, 
                log_loss: bool = False, use_features: bool = True):
    df = df.copy()
    
    if not use_features:
        all_numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in all_numerical_cols if col != target_col]
        
        all_categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        categorical_cols = [col for col in all_categorical_cols if col != target_col]
        
        print(f"numerical_cols: {len(numerical_cols)}")
        print(f"categorical_cols: {len(categorical_cols)}")
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("missing")
    
    for col in numerical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    feature_cols = categorical_cols + numerical_cols
    X = df[feature_cols]
    y = df[target_col].values.astype(np.float32)
    
    y_scaler = None
    if target_standardize and not log_loss:
        y_scaler = StandardScaler()
        y = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
    elif log_loss:
        y = np.log1p(y)
    
    return X, y, y_scaler, categorical_cols, numerical_cols


def train_and_eval(X_train: pd.DataFrame, y_train: np.ndarray, 
                  X_val: pd.DataFrame, y_val: np.ndarray,
                  categorical_cols: list, numerical_cols: list,
                  n_estimators: int = 1000, max_depth: int = 6,
                  learning_rate: float = 0.1, subsample: float = 0.8,
                  colsample_bylevel: float = 0.8, reg_lambda: float = 3.0,
                  early_stopping_rounds: int = 50, target_standardize: bool = False,
                  log_loss: bool = False, y_scaler=None):
    """train and evaluate CatBoost model"""
    
    cat_features = []
    for i, col in enumerate(X_train.columns):
        if col in categorical_cols:
            cat_features.append(i)
    
    print(f"categorical_features: {cat_features}")
    print(f"categorical_features_names: {[X_train.columns[i] for i in cat_features]}")
    
    model = CatBoostRegressor(
        iterations=n_estimators,
        depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bylevel=colsample_bylevel,
        reg_lambda=reg_lambda,
        random_seed=RANDOM_SEED,
        verbose=100,
        early_stopping_rounds=early_stopping_rounds,
        cat_features=cat_features,
        loss_function='RMSE',
        eval_metric='RMSE',
        bagging_temperature=0.2,
    )
    
    print("start training CatBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
        plot=False
    )
    
    # get training history
    train_history = model.get_evals_result()
    train_rmse_history = train_history['learn']['RMSE']
    val_rmse_history = train_history['validation']['RMSE']
    
    # predict
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    
    # calculate metrics
    if target_standardize and y_scaler is not None:
        # inverse transform prediction result
        train_pred_orig = y_scaler.inverse_transform(train_pred.reshape(-1, 1)).ravel()
        val_pred_orig = y_scaler.inverse_transform(val_pred.reshape(-1, 1)).ravel()
        y_train_orig = y_scaler.inverse_transform(y_train.reshape(-1, 1)).ravel()
        y_val_orig = y_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()
    elif log_loss:
        # inverse transform log prediction result
        train_pred_orig = np.expm1(train_pred)
        val_pred_orig = np.expm1(val_pred)
        y_train_orig = np.expm1(y_train)
        y_val_orig = np.expm1(y_val)
    else:
        train_pred_orig = train_pred
        val_pred_orig = val_pred
        y_train_orig = y_train
        y_val_orig = y_val
    
    # calculate RMSE, MAE and MAPE
    train_rmse = np.sqrt(mean_squared_error(y_train_orig, train_pred_orig))
    val_rmse = np.sqrt(mean_squared_error(y_val_orig, val_pred_orig))
    train_mae = np.mean(np.abs(y_train_orig - train_pred_orig))
    val_mae = np.mean(np.abs(y_val_orig - val_pred_orig))
    train_mape = calculate_mape(y_train_orig, train_pred_orig)
    val_mape = calculate_mape(y_val_orig, val_pred_orig)
    
    # calculate MAPE history
    train_mape_history = []
    val_mape_history = []
    
    # since CatBoost does not directly provide MAPE history, we use RMSE history as an approximation
    for i in range(len(train_rmse_history)):
        # here we use the scaling of RMSE as an approximation for MAPE
        train_mape_approx = train_rmse_history[i] / np.mean(y_train_orig) * 100
        val_mape_approx = val_rmse_history[i] / np.mean(y_val_orig) * 100
        train_mape_history.append(train_mape_approx)
        val_mape_history.append(val_mape_approx)
    
    print(f"train RMSE: {train_rmse:.4f}, train MAE: {train_mae:.4f}, train MAPE: {train_mape:.2f}%")
    print(f"val RMSE: {val_rmse:.4f}, val MAE: {val_mae:.4f}, val MAPE: {val_mape:.2f}%")
    
    return model, train_rmse, val_rmse, train_mae, val_mae, train_mape, val_mape, train_rmse_history, val_rmse_history, train_mape_history, val_mape_history


def main():
    parser = argparse.ArgumentParser(description="CatBoost resale price prediction training experiment")
    parser.add_argument("--n_estimators", type=int, default=12000, help="number of trees")
    parser.add_argument("--max_depth", type=int, default=8, help="tree max depth")
    parser.add_argument("--learning_rate", type=float, default=0.02, help="learning rate")
    parser.add_argument("--subsample", type=float, default=1, help="sample sampling ratio")
    parser.add_argument("--colsample_bylevel", type=float, default=1, help="feature sampling ratio")
    parser.add_argument("--reg_lambda", type=float, default=0.1, help="L2 regularization parameter")
    parser.add_argument("--early_stopping_rounds", type=int, default=200, help="early stopping rounds")
    parser.add_argument("--target_standardize", action="store_true", help="standardize target")
    parser.add_argument("--log_loss", action="store_true", help="use log1p transformed target")
    parser.add_argument("--use_features", action="store_true", help="use predefined features, otherwise use all features")
    args = parser.parse_args()
    
    base_dir = "../"
    train_path = os.path.join(base_dir, "merge", "train_loc_poi_lag_merged.csv")
    test_path = os.path.join(base_dir, "merge", "test_loc_poi_lag_merged.csv")
    
    ts = get_timestamp()
    feature_suffix = "features" if args.use_features else "all"
    experiment_name = f"catboost_{feature_suffix}_{ts}"
    out_dir = os.path.join(base_dir, "experiment", experiment_name)
    os.makedirs(out_dir, exist_ok=True)

    df_train = pd.read_csv(train_path)
    print(f"train shape: {df_train.shape}")
    
    # 定义特征列
    target_col = "resale_price"
    
    if args.use_features:
        categorical_cols = [c for c in ["flat_type", "flat_model","floor_range"] if c in df_train.columns]
        numerical_cols = [c for c in ["floor_area_sqm","lease_commence_date","lag1","lag2","lag3","lag4","lag5","lat","lng","hawker_nearest_m","hawker_cnt_500m","hawker_cnt_1000m","hawker_cnt_1500m","mrt_nearest_m","mrt_cnt_500m","mrt_cnt_1000m","mrt_cnt_1500m","primary_nearest_m","primary_cnt_500m","primary_cnt_1000m","primary_cnt_1500m","secondary_nearest_m","secondary_cnt_500m","secondary_cnt_1000m","secondary_cnt_1500m","mall_nearest_m","mall_cnt_500m","mall_cnt_1000m","mall_cnt_1500m","year","flat_age"] if c in df_train.columns]
    else:
        categorical_cols = []
        numerical_cols = []
    
    print(f"numerical_cols: {len(numerical_cols)}")
    print(f"categorical_cols: {categorical_cols}")
    print(f"numerical_cols: {numerical_cols[:10]}...")
    
    X, y, y_scaler, categorical_cols, numerical_cols = prepare_data(
        df_train, target_col, categorical_cols, numerical_cols,
        args.target_standardize, args.log_loss, args.use_features
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=RANDOM_SEED
    )
    
    print(f"train shape: {X_train.shape}, val shape: {X_val.shape}")
    
    # train model
    model, train_rmse, val_rmse, train_mae, val_mae, train_mape, val_mape, train_rmse_history, val_rmse_history, train_mape_history, val_mape_history = train_and_eval(
        X_train, y_train, X_val, y_val,
        categorical_cols, numerical_cols,
        args.n_estimators, args.max_depth, args.learning_rate,
        args.subsample, args.colsample_bylevel, args.reg_lambda,
        args.early_stopping_rounds, args.target_standardize,
        args.log_loss, y_scaler
    )
    
    # generate training curves
    plot_path = os.path.join(out_dir, "training_curves.pdf")
    plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history,
                        plot_path, args.use_features)
    
    # predict test set
    print("\npredict test set...")
    df_test = pd.read_csv(test_path)
    X_test = df_test.drop(columns=[target_col] if target_col in df_test.columns else [])
    
    # handle missing values in test set
    for col in categorical_cols:
        if col in X_test.columns:
            X_test[col] = X_test[col].fillna("missing")
    
    for col in numerical_cols:
        if col in X_test.columns:
            X_test[col] = X_test[col].fillna(X_test[col].median())
    
    # ensure test set columns order is the same as train set
    X_test = X_test[X_train.columns]
    
    test_predictions = model.predict(X_test)
    
    # inverse transform prediction result
    if args.target_standardize and y_scaler is not None:
        test_predictions = y_scaler.inverse_transform(test_predictions.reshape(-1, 1)).ravel()
    elif args.log_loss:
        test_predictions = np.expm1(test_predictions)
    
    # save prediction results
    results_path = os.path.join(out_dir, "test_predictions.csv")
    submission_df = pd.DataFrame({
        'Id': range(len(test_predictions)),
        'Predicted': test_predictions
    })
    submission_df.to_csv(results_path, index=False)
    
    # save model
    model_path = os.path.join(out_dir, "best_model.cbm")
    model.save_model(model_path)
    
    # save preprocessor info
    preprocessor_info = {
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols,
        'target_standardize': args.target_standardize,
        'log_loss': args.log_loss,
        'use_features': args.use_features,
        'y_scaler_mean': y_scaler.mean_[0] if y_scaler is not None else None,
        'y_scaler_scale': y_scaler.scale_[0] if y_scaler is not None else None,
        'feature_names': list(X_train.columns)
    }
    
    preprocessor_path = os.path.join(out_dir, "preprocessor.pkl")
    joblib.dump(preprocessor_info, preprocessor_path)
    
    # prepare final experiment name
    final_experiment_name = f"catboost_{feature_suffix}_{val_rmse:.2f}_{ts}"
    
    # save model metadata
    metadata = {
        'experiment_info': {
            'experiment_name': final_experiment_name,
            'model_type': 'CatBoost',
            'timestamp': ts,
            'feature_selection': 'predefined' if args.use_features else 'all',
        },
        'hyperparameters': {
            'n_estimators': args.n_estimators,
            'max_depth': args.max_depth,
            'learning_rate': args.learning_rate,
            'subsample': args.subsample,
            'colsample_bylevel': args.colsample_bylevel,
            'reg_lambda': args.reg_lambda,
            'early_stopping_rounds': args.early_stopping_rounds,
            'target_standardize': args.target_standardize,
            'log_loss': args.log_loss,
        },
        'data_info': {
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test) if os.path.exists(test_path) else 0,
            'categorical_cols': categorical_cols,
            'numerical_cols': numerical_cols,
            'categorical_cols_count': len(categorical_cols),
            'numerical_cols_count': len(numerical_cols),
            'feature_names': list(X_train.columns)
        },
        'results': {
            'train_rmse': float(train_rmse),
            'val_rmse': float(val_rmse),
            'train_mae': float(train_mae),
            'val_mae': float(val_mae),
            'train_mape': float(train_mape),
            'val_mape': float(val_mape),
            'total_iterations': len(train_rmse_history),
        },
        'training_history': {
            'train_rmse': train_rmse_history,
            'val_rmse': val_rmse_history,
            'train_mape': train_mape_history,
            'val_mape': val_mape_history,
        },
        'feature_importance': {
            'importance_scores': model.get_feature_importance().tolist(),
            'feature_names': list(X_train.columns)
        },
        'files': {
            'model_file': 'best_model.cbm',
            'training_curves': 'training_curves.pdf',
            'test_predictions': 'test_predictions.csv' if os.path.exists(test_path) else None,
            'preprocessor': 'preprocessor.pkl',
            'metadata': 'metadata.json',
        }
    }
    
    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(json.loads(json.dumps(metadata, default=lambda o: float(o) if isinstance(o, (np.floating, np.float32, np.float64)) else (
            o.tolist() if isinstance(o, np.ndarray) else str(o)
        ))), f, indent=2, ensure_ascii=False)

    
    final_out_dir = os.path.join(base_dir, "experiment", final_experiment_name)
    if final_out_dir != out_dir:
        os.rename(out_dir, final_out_dir)
        out_dir = final_out_dir
        print(f"rename experiment folder to: {out_dir}")
    
    print(f"\ntraining completed!")
    print(f"train RMSE: {train_rmse:.4f}, train MAE: {train_mae:.4f}, train MAPE: {train_mape:.2f}%")
    print(f"val RMSE: {val_rmse:.4f}, val MAE: {val_mae:.4f}, val MAPE: {val_mape:.2f}%")
    print(f"prediction results saved to: {results_path}")
    print(f"model saved to: {model_path}")
    print(f"preprocessor info saved to: {preprocessor_path}")
    print(f"metadata saved to: {metadata_path}")
    print(f"experiment completed! folder: {out_dir}")
    
    # show feature importance
    feature_importance = model.get_feature_importance()
    feature_names = X_train.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print(f"\nfirst 10 important features:")
    print(importance_df.head(10))


if __name__ == "__main__":
    main()
