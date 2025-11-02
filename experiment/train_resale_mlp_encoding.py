import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.metrics import mean_squared_error
import joblib


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history, 
                        output_path, encoding_method, use_features):
    """plot training curves"""
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs = range(1, len(train_rmse_history) + 1)
    
    ax1.plot(epochs, train_rmse_history, 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, val_rmse_history, 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('RMSE')
    ax1.set_title('RMSE Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, train_mape_history, 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, val_mape_history, 'r-', label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAPE (%)')
    ax2.set_title('MAPE Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    feature_type = "Selected Features" if use_features else "All Features"
    fig.suptitle(f'MLP Training - {encoding_method} - {feature_type}', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"training curves saved to: {output_path}")


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1,
                 norm: Optional[str] = None):
        """
        norm: None | 'bn' | 'ln'
        """
        super().__init__()
        self.lin1 = nn.Linear(in_dim, out_dim)
        self.act  = nn.ReLU()
        self.do   = nn.Dropout(dropout)
        self.lin2 = nn.Linear(out_dim, out_dim)

        if norm == 'bn':
            self.norm1 = nn.BatchNorm1d(out_dim)
            self.norm2 = nn.BatchNorm1d(out_dim)
        elif norm == 'ln':
            self.norm1 = nn.LayerNorm(out_dim)
            self.norm2 = nn.LayerNorm(out_dim)
        else:
            self.norm1 = None
            self.norm2 = None

        self.proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)

    def forward(self, x):
        residual = self.proj(x)

        y = self.lin1(x)
        if self.norm1 is not None:
            y = self.norm1(y)
        y = self.act(y)
        y = self.do(y)

        y = self.lin2(y)
        if self.norm2 is not None:
            y = self.norm2(y)

        return self.act(y + residual)


class MLPRegressor(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_sizes: List[int] = [128, 64],
                 dropout: float = 0.1,
                 norm: Optional[str] = None
                 ):
        super().__init__()
        
        blocks = []
        last = input_dim
        for h in hidden_sizes:
            blocks.append(ResidualBlock(last, h, dropout=dropout, norm=norm))
            last = h
        self.backbone = nn.Sequential(*blocks) if blocks else nn.Identity()

        self.head = nn.Linear(last if hidden_sizes else input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, input_dim]
        """
        x = self.backbone(x)
        return self.head(x)


def build_preprocessor(train_df: pd.DataFrame, categorical_cols: List[str], 
                      numerical_cols: List[str], encoding_method: str = "ordinal", 
                      target_col: str = None, y_train: np.ndarray = None):
    
    train_num = train_df[numerical_cols].copy() if numerical_cols else pd.DataFrame()
    train_cat = train_df[categorical_cols].copy() if categorical_cols else pd.DataFrame()
    
    if not train_num.empty:
        train_num = train_num.fillna(train_num.median(numeric_only=True))
    
    if not train_cat.empty:
        train_cat = train_cat.fillna("missing")

    scaler = None
    if not train_num.empty:
        scaler = StandardScaler()
        scaler.fit(train_num.values)

    cat_encoder = None
    target_means = None
    cat_scaler = None
    
    if not train_cat.empty:
        if encoding_method == "onehot":
            cat_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            cat_encoder.fit(train_cat.values)
        elif encoding_method == "ordinal":
            cat_encoder = LabelEncoder()
            all_cats = train_cat.values.flatten()
            cat_encoder.fit(all_cats)
        elif encoding_method == "target":
            if target_col is not None and y_train is not None:
                target_means = {}
                print(f"calculate target encoding, target variable range: {y_train.min():.2f} - {y_train.max():.2f}")
                for col in categorical_cols:
                    target_means[col] = {}
                    unique_vals = train_cat[col].unique()
                    print(f"feature {col} has {len(unique_vals)} unique values")
                    for cat_val in unique_vals:
                        if cat_val != "missing":
                            mask = (train_cat[col] == cat_val)
                            if mask.any():
                                mean_val = y_train[mask].mean()
                                target_means[col][cat_val] = mean_val
                                print(f"  {cat_val}: {mask.sum()} samples, mean = {mean_val:.2f}")
                        else:
                            target_means[col][cat_val] = y_train.mean()
                            print(f"  missing: use global mean = {y_train.mean():.2f}")
                
                X_cat_temp = np.zeros((len(train_cat), len(categorical_cols)))
                for i, col in enumerate(categorical_cols):
                    col_means = target_means.get(col, {})
                    default_mean = col_means.get("missing", 0) if col_means else 0
                    X_cat_temp[:, i] = train_cat[col].map(col_means).fillna(default_mean).values
                
                cat_scaler = StandardScaler()
                cat_scaler.fit(X_cat_temp)
                print(f"Target encoding scaler fitted, mean: {cat_scaler.mean_}, std: {cat_scaler.scale_}")
            else:
                raise ValueError("Target encoding requires target_col and y_train")
        else:
            raise ValueError(f"Unsupported encoding method: {encoding_method}")

    return scaler, cat_encoder, target_means, cat_scaler


def transform_df(df: pd.DataFrame, scaler: StandardScaler, cat_encoder, 
                categorical_cols: List[str], numerical_cols: List[str], 
                encoding_method: str = "ordinal", target_means: dict = None, 
                cat_scaler: StandardScaler = None) -> np.ndarray:
    
    df_num = df[numerical_cols].copy() if numerical_cols else pd.DataFrame()
    df_cat = df[categorical_cols].copy() if categorical_cols else pd.DataFrame()
    
    if not df_num.empty:
        df_num = df_num.fillna(df_num.median(numeric_only=True))
        X_num = scaler.transform(df_num.values) if scaler else np.array([]).reshape(len(df), 0)
    else:
        X_num = np.array([]).reshape(len(df), 0)
    
    if not df_cat.empty:
        df_cat = df_cat.fillna("missing")
        
        if encoding_method == "target" and target_means is not None:
            X_cat = np.zeros((len(df_cat), len(categorical_cols)))
            for i, col in enumerate(categorical_cols):
                col_means = target_means.get(col, {})
                default_mean = col_means.get("missing", 0) if col_means else 0
                
                X_cat[:, i] = df_cat[col].map(col_means).fillna(default_mean).values
            
            if cat_scaler is not None:
                X_cat = cat_scaler.transform(X_cat)
        elif encoding_method == "ordinal":
           
            all_cats = df_cat.values.flatten()
            X_cat = cat_encoder.transform(all_cats).reshape(df_cat.shape)
        else: 
            X_cat = cat_encoder.transform(df_cat.values)
    else:
        X_cat = np.array([]).reshape(len(df), 0)
    
    if X_num.size > 0 and X_cat.size > 0:
        X = np.hstack([X_num, X_cat])
    elif X_num.size > 0:
        X = X_num
    elif X_cat.size > 0:
        X = X_cat
    else:
        X = np.array([]).reshape(len(df), 0)
    
    return X


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    loss_fn = nn.MSELoss()
    losses = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).view(-1, 1)
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).view(-1, 1)
        pred = model(x)
        preds.append(pred.cpu().numpy())
        gts.append(y.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)
    
    rmse = np.sqrt(np.mean((gts - preds) ** 2))
    mae = np.mean(np.abs(gts - preds))

    mape = np.mean(np.abs((gts - preds) / (gts + 1e-8))) * 100
    ss_res = np.sum((gts - preds) ** 2)
    ss_tot = np.sum((gts - np.mean(gts)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "mape": float(mape)}


@torch.no_grad()
def evaluate_original_space(model, loader, device, y_scaler=None, log_loss=False):
    """evaluate model in original target value space"""
    model.eval()
    preds, gts = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).view(-1, 1)
        pred = model(x)
        preds.append(pred.cpu().numpy())
        gts.append(y.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)
    
    if log_loss:
        preds_orig = np.expm1(preds)
        gts_orig = np.expm1(gts)
    elif y_scaler is not None:
        preds_orig = y_scaler.inverse_transform(preds).ravel()
        gts_orig = y_scaler.inverse_transform(gts).ravel()
    else:
        preds_orig = preds.ravel()
        gts_orig = gts.ravel()
    
    rmse = np.sqrt(np.mean((gts_orig - preds_orig) ** 2))
    mae = np.mean(np.abs(gts_orig - preds_orig))
    mape = np.mean(np.abs((gts_orig - preds_orig) / (gts_orig + 1e-8))) * 100
    ss_res = np.sum((gts_orig - preds_orig) ** 2)
    ss_tot = np.sum((gts_orig - np.mean(gts_orig)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "mape": float(mape)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for x, _ in loader:
        x = x.to(device)
        pred = model(x)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds, axis=0).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description="MLP resale price prediction training experiment - multiple encoding methods")
    parser.add_argument("--device", default="mps", choices=["auto", "cpu", "cuda", "mps"], help="choose training device")
    parser.add_argument("--log_loss", action="store_true", help="use log1p space for loss calculation during training")
    parser.add_argument("--target_standardize", action="store_true", help="use StandardScaler to standardize target y")
    parser.add_argument("--use_features", action="store_true", help="use predefined feature list, otherwise use all features")
    parser.add_argument("--encoding_method", type=str, default="ordinal", 
                       choices=["onehot", "ordinal", "target"], 
                       help="encoding method: onehot(one-hot encoding), ordinal(ordinal encoding), target(target encoding)")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[64,64,128,128], 
                       help="hidden layer dimension list, e.g. --hidden_dims 256 128 64")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout ratio")
    parser.add_argument("--batch_size", type=int, default=1024, help="batch size")
    parser.add_argument("--max_epochs", type=int, default=50, help="maximum training epochs")
    parser.add_argument("--patience", type=int, default=20, help="early stopping patience")
    parser.add_argument("--learning_rate", type=float, default=2e-3, help="learning rate")
    parser.add_argument("--norm", type=str, default="ln", choices=[None, "bn", "ln"], help="normalization method")
    parser.add_argument("--valid_ratio", type=float, default=0.1, help="validation set ratio")
    
    args = parser.parse_args()
    
    base_dir = "../"
    train_path = os.path.join(base_dir, "merge", "train_loc_poi_lag_merged.csv")
    test_path = os.path.join(base_dir, "merge", "test_loc_poi_lag_merged.csv")
    
    ts = get_timestamp()
    feature_suffix = "features" if args.use_features else "all"
    experiment_name = f"mlp_{args.encoding_method}_{feature_suffix}_{ts}"
    out_dir = os.path.join(base_dir, "experiment", experiment_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"experiment folder: {out_dir}")

    # read data
    df = pd.read_csv(train_path)
    if "resale_price" not in df.columns:
        raise ValueError("train set missing target column 'resale_price'")

    target_col = "resale_price"
    
    # define feature columns
    if args.use_features:
        # use predefined feature list
        categorical_cols = [c for c in ["flat_type", "flat_model","floor_range"] if c in df.columns]
        numerical_cols = [c for c in ["floor_area_sqm","lease_commence_date","lag1","lag2","lag3","lag4","lag5","lat","lng","hawker_nearest_m","hawker_cnt_500m","hawker_cnt_1000m","hawker_cnt_1500m","mrt_nearest_m","mrt_cnt_500m","mrt_cnt_1000m","mrt_cnt_1500m","primary_nearest_m","primary_cnt_500m","primary_cnt_1000m","primary_cnt_1500m","secondary_nearest_m","secondary_cnt_500m","secondary_cnt_1000m","secondary_cnt_1500m","mall_nearest_m","mall_cnt_500m","mall_cnt_1000m","mall_cnt_1500m","year","flat_age"] if c in df.columns]
        print("use predefined feature list")
    else:
        # use all available features
        all_numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in all_numerical_cols if col != target_col]
        all_categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        categorical_cols = [col for col in all_categorical_cols if col != target_col]
        print("use all available features")

    print(f"numerical features: {len(numerical_cols)}")
    print(f"categorical features: {categorical_cols}")
    print(f"encoding method: {args.encoding_method}")

    train_idx, val_idx = train_test_split(
        np.arange(len(df)),
        test_size=args.valid_ratio,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    df_tr = df.iloc[train_idx].reset_index(drop=True)
    df_va = df.iloc[val_idx].reset_index(drop=True)

    y_scaler = None
    if args.target_standardize and not args.log_loss:
        y_scaler = StandardScaler()
        df_tr[target_col] = y_scaler.fit_transform(df_tr[target_col].values.reshape(-1, 1)).ravel()
        df_va[target_col] = y_scaler.transform(df_va[target_col].values.reshape(-1, 1)).ravel()
    elif args.log_loss:
        df_tr[target_col] = np.log1p(df_tr[target_col].values)
        df_va[target_col] = np.log1p(df_va[target_col].values)

    scaler, cat_encoder, target_means, cat_scaler = build_preprocessor(
        df_tr, categorical_cols, numerical_cols, args.encoding_method, target_col, df_tr[target_col].values
    )
    
    X_train = transform_df(df_tr, scaler, cat_encoder, categorical_cols, numerical_cols, 
                          args.encoding_method, target_means, cat_scaler)
    X_val = transform_df(df_va, scaler, cat_encoder, categorical_cols, numerical_cols, 
                        args.encoding_method, target_means, cat_scaler)
    
    y_train = df_tr[target_col].values.astype(np.float32)
    y_val = df_va[target_col].values.astype(np.float32)

    print(f"feature dimension: {X_train.shape[1]}")
    print(f"train set shape: {X_train.shape}")
    print(f"validation set shape: {X_val.shape}")

    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif args.device == "mps":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    
    print(f"using device: {device}")

    model = MLPRegressor(
        input_dim=X_train.shape[1],
        hidden_sizes=args.hidden_dims,
        dropout=args.dropout,
        norm=args.norm
    )
    model.to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    best_rmse = float("inf")
    best_epoch = 0
    patience_counter = 0
    
    train_rmse_history = []
    val_rmse_history = []
    train_mape_history = []
    val_mape_history = []

    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        
        train_metrics_orig = evaluate_original_space(model, train_loader, device, y_scaler, args.log_loss)
        val_metrics_orig = evaluate_original_space(model, val_loader, device, y_scaler, args.log_loss)
        
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["rmse"])
        
        train_rmse_history.append(train_metrics_orig['rmse'])
        val_rmse_history.append(val_metrics_orig['rmse'])
        train_mape_history.append(train_metrics_orig['mape'])
        val_mape_history.append(val_metrics_orig['mape'])
        
        curr_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | train_rmse={train_metrics_orig['rmse']:.2f} | train_mape={train_metrics_orig['mape']:.2f}% | train_mse={train_loss:.2f} | "
              f"val_rmse={val_metrics_orig['rmse']:.2f} | val_mape={val_metrics_orig['mape']:.2f}% | val_mae={val_metrics_orig['mae']:.2f} | "
              f"val_r2={val_metrics_orig['r2']:.4f} | lr={curr_lr:.6f}")

        if val_metrics["rmse"] < best_rmse - 1e-6:
            best_rmse = val_metrics["rmse"]
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "input_dim": X_train.shape[1],
                "hidden_dims": args.hidden_dims,
                "dropout": args.dropout,
                "norm": args.norm,
                "y_scaler_mean": y_scaler.mean_.tolist() if y_scaler is not None else None,
                "y_scaler_scale": y_scaler.scale_.tolist() if y_scaler is not None else None,
                "target_standardize": args.target_standardize,
                "log_loss": args.log_loss,
                "encoding_method": args.encoding_method,
                "categorical_cols": categorical_cols,
                "numerical_cols": numerical_cols,
                "scaler": scaler,
                "cat_encoder": cat_encoder,
                "target_means": target_means,
                "cat_scaler": cat_scaler,
            }, os.path.join(out_dir, "best_model.pt"))
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"best validation RMSE: {best_rmse:.4f} (epoch {best_epoch})")
    
    plot_path = os.path.join(out_dir, f"training_curves.pdf")
    plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history,
                        plot_path, args.encoding_method, args.use_features)

    if os.path.exists(test_path):
        df_test = pd.read_csv(test_path)
        
        for col in numerical_cols:
            if col not in df_test.columns:
                df_test[col] = np.nan
        for col in categorical_cols:
            if col not in df_test.columns:
                df_test[col] = "missing"
        
        X_test = transform_df(df_test, scaler, cat_encoder, categorical_cols, numerical_cols, 
                             args.encoding_method, target_means, cat_scaler)
        
        test_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.zeros(len(X_test))
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        ckpt = torch.load(os.path.join(out_dir, "best_model.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        
        test_predictions = predict(model, test_loader, device)
        
        if args.target_standardize and y_scaler is not None:
            test_predictions = y_scaler.inverse_transform(test_predictions.reshape(-1, 1)).ravel()
        elif args.log_loss:
            test_predictions = np.expm1(test_predictions)
        
        results_path = os.path.join(out_dir, "test_predictions.csv")
        submission_df = pd.DataFrame({
            'Id': range(len(test_predictions)),
            'Predicted': test_predictions
        })
        submission_df.to_csv(results_path, index=False)
        print(f"prediction results saved to: {results_path}")

    final_experiment_name = f"mlp_{args.encoding_method}_{feature_suffix}_{best_rmse:.2f}_{ts}"
    
    metadata = {
        'experiment_info': {
            'experiment_name': final_experiment_name,
            'model_type': 'MLP_Encoding',
            'timestamp': ts,
            'encoding_method': args.encoding_method,
            'feature_selection': 'predefined' if args.use_features else 'all',
        },
        'hyperparameters': {
            'hidden_dims': args.hidden_dims,
            'dropout': args.dropout,
            'batch_size': args.batch_size,
            'max_epochs': args.max_epochs,
            'patience': args.patience,
            'learning_rate': args.learning_rate,
            'norm': args.norm,
            'valid_ratio': args.valid_ratio,
            'target_standardize': args.target_standardize,
            'log_loss': args.log_loss,
        },
        'data_info': {
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test) if os.path.exists(test_path) else 0,
            'input_dim': X_train.shape[1],
            'categorical_cols': categorical_cols,
            'numerical_cols': numerical_cols,
            'categorical_cols_count': len(categorical_cols),
            'numerical_cols_count': len(numerical_cols),
        },
        'results': {
            'best_val_rmse': float(best_rmse),
            'best_epoch': int(best_epoch),
            'final_train_rmse': float(train_rmse_history[-1]) if train_rmse_history else None,
            'final_val_rmse': float(val_rmse_history[-1]) if val_rmse_history else None,
            'final_train_mape': float(train_mape_history[-1]) if train_mape_history else None,
            'final_val_mape': float(val_mape_history[-1]) if val_mape_history else None,
            'total_epochs': len(train_rmse_history),
        },
        'training_history': {
            'train_rmse': train_rmse_history,
            'val_rmse': val_rmse_history,
            'train_mape': train_mape_history,
            'val_mape': val_mape_history,
        },
        'files': {
            'model_file': 'best_model.pt',
            'training_curves': 'training_curves.pdf',
            'test_predictions': 'test_predictions.csv' if os.path.exists(test_path) else None,
            'metadata': 'metadata.json',
        }
    }
    
    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"metadata saved to: {metadata_path}")
    
    final_experiment_name = f"mlp_{args.encoding_method}_{feature_suffix}_{best_rmse:.2f}_{ts}"
    final_out_dir = os.path.join(base_dir, "experiment", final_experiment_name)
    if final_out_dir != out_dir:
        os.rename(out_dir, final_out_dir)
        out_dir = final_out_dir
        print(f"rename experiment folder to: {out_dir}")
    
    print(f"experiment completed! folder: {out_dir}")


if __name__ == "__main__":
    main()
