import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tab_transformer_pytorch import TabTransformer

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history,
                        output_path, encoding_method, use_features):
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    epochs = range(1, len(train_rmse_history) + 1)
    ax1.plot(epochs, train_rmse_history, 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, val_rmse_history, 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('RMSE'); ax1.set_title('RMSE Curve'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, train_mape_history, 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, val_mape_history, 'r-', label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('MAPE (%)'); ax2.set_title('MAPE Curve'); ax2.legend(); ax2.grid(True, alpha=0.3)
    feature_type = "Selected Features" if use_features else "All Features"
    fig.suptitle(f'TabTransformer Training - {encoding_method} - {feature_type}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"training curves saved to: {output_path}")


class TabularDataset(Dataset):
    def __init__(self, cat_data, num_data, targets=None):
        self.cat_data = torch.tensor(cat_data, dtype=torch.long)
        self.num_data = torch.tensor(num_data, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32) if targets is not None else None
    def __len__(self): return len(self.cat_data)
    def __getitem__(self, idx):
        if self.targets is not None:
            return self.cat_data[idx], self.num_data[idx], self.targets[idx]
        else:
            return self.cat_data[idx], self.num_data[idx]


@torch.no_grad()
def evaluate_original_space(model, loader, device, y_scaler=None, log_loss=False):
    model.eval()
    preds, gts = [], []
    for cat, num, y in loader:
        cat, num, y = cat.to(device), num.to(device), y.to(device)
        pred = model(cat, num)
        preds.append(pred.squeeze().cpu().numpy())
        gts.append(y.cpu().numpy())
    preds = np.concatenate(preds); gts = np.concatenate(gts)
    if log_loss:
        preds_orig, gts_orig = np.expm1(preds), np.expm1(gts)
    elif y_scaler is not None:
        preds_orig = y_scaler.inverse_transform(preds.reshape(-1, 1)).ravel()
        gts_orig = y_scaler.inverse_transform(gts.reshape(-1, 1)).ravel()
    else:
        preds_orig, gts_orig = preds, gts
    rmse = np.sqrt(np.mean((gts_orig - preds_orig) ** 2))
    mae = np.mean(np.abs(gts_orig - preds_orig))
    mape = np.mean(np.abs((gts_orig - preds_orig) / (gts_orig + 1e-8))) * 100
    ss_res = np.sum((gts_orig - preds_orig) ** 2)
    ss_tot = np.sum((gts_orig - np.mean(gts_orig)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "mape": float(mape)}


def main():
    parser = argparse.ArgumentParser(description="TabTransformer resale price prediction experiment")
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--use_features", action="store_true", help="use predefined feature list")
    parser.add_argument("--valid_ratio", type=float, default=0.1)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--attn_dropout", type=float, default=0.1)
    parser.add_argument("--ff_dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--target_standardize", action="store_true")
    parser.add_argument("--log_loss", action="store_true")
    args = parser.parse_args()
    
    base_dir = ""
    train_path = os.path.join(base_dir, "merge", "train_loc_poi_lag_merged.csv")
    test_path = os.path.join(base_dir, "merge", "test_loc_poi_lag_merged.csv")

    ts = get_timestamp()
    feature_suffix = "features" if args.use_features else "all"
    experiment_name = f"tabtransformer_{feature_suffix}_{ts}"
    out_dir = os.path.join(base_dir, "experiment", experiment_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"experiment folder: {out_dir}")

    df = pd.read_csv(train_path)
    target_col = "resale_price"
    if target_col not in df.columns:
        raise ValueError("Missing target column resale_price")

    if args.use_features:
        categorical_cols = [c for c in ["flat_type", "flat_model","floor_range"] if c in df.columns]
        numerical_cols = [c for c in ["floor_area_sqm","lease_commence_date","lag1","lag2","lag3","lag4","lag5",
            "lat","lng","hawker_nearest_m","hawker_cnt_500m","hawker_cnt_1000m","hawker_cnt_1500m",
            "mrt_nearest_m","mrt_cnt_500m","mrt_cnt_1000m","mrt_cnt_1500m","primary_nearest_m",
            "primary_cnt_500m","primary_cnt_1000m","primary_cnt_1500m","secondary_nearest_m",
            "secondary_cnt_500m","secondary_cnt_1000m","secondary_cnt_1500m","mall_nearest_m",
            "mall_cnt_500m","mall_cnt_1000m","mall_cnt_1500m","year","flat_age"] if c in df.columns]
        print("use predefined feature list")
    else:
        all_num = df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [c for c in all_num if c != target_col]
        all_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
        categorical_cols = [c for c in all_cat if c != target_col]
        print("use all available features")

    print(f"numerical features: {len(numerical_cols)}")
    print(f"categorical features: {categorical_cols}")

    train_idx, val_idx = train_test_split(np.arange(len(df)), test_size=args.valid_ratio,
                                          random_state=RANDOM_SEED, shuffle=True)
    df_tr, df_va = df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)

    y_scaler = None
    if args.target_standardize and not args.log_loss:
        y_scaler = StandardScaler()
        df_tr[target_col] = y_scaler.fit_transform(df_tr[[target_col]]).ravel()
        df_va[target_col] = y_scaler.transform(df_va[[target_col]]).ravel()
    elif args.log_loss:
        df_tr[target_col] = np.log1p(df_tr[target_col])
        df_va[target_col] = np.log1p(df_va[target_col])

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        all_vals = pd.concat([df_tr[col].fillna("missing").astype(str), df_va[col].fillna("missing").astype(str)])
        le.fit(all_vals)
        df_tr[col] = le.transform(df_tr[col].fillna("missing").astype(str))
        df_va[col] = le.transform(df_va[col].fillna("missing").astype(str))
        label_encoders[col] = le
    categories = [len(le.classes_) for le in label_encoders.values()]

    scaler = StandardScaler()
    df_tr[numerical_cols] = scaler.fit_transform(df_tr[numerical_cols].fillna(df_tr[numerical_cols].median()))
    df_va[numerical_cols] = scaler.transform(df_va[numerical_cols].fillna(df_tr[numerical_cols].median()))

    X_train_cat = df_tr[categorical_cols].values if categorical_cols else np.zeros((len(df_tr), 0))
    X_val_cat = df_va[categorical_cols].values if categorical_cols else np.zeros((len(df_va), 0))
    X_train_num = df_tr[numerical_cols].values if numerical_cols else np.zeros((len(df_tr), 0))
    X_val_num = df_va[numerical_cols].values if numerical_cols else np.zeros((len(df_va), 0))
    y_train, y_val = df_tr[target_col].values.astype(np.float32), df_va[target_col].values.astype(np.float32)

    train_dataset = TabularDataset(X_train_cat, X_train_num, y_train)
    val_dataset = TabularDataset(X_val_cat, X_val_num, y_val)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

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

    model = TabTransformer(
        categories=categories if len(categories) > 0 else [1],
        num_continuous=len(numerical_cols),
        dim=args.dim,
        dim_out=1,
        depth=args.depth,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
        ff_dropout=args.ff_dropout
    ).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    best_rmse, best_epoch, patience_counter = float("inf"), 0, 0
    best_mae, best_mape = None, None
    train_rmse_history, val_rmse_history, train_mape_history, val_mape_history = [], [], [], []

    for epoch in range(1, args.max_epochs + 1):
        model.train(); losses = []
        for cat, num, y in train_loader:
            cat, num, y = cat.to(device), num.to(device), y.to(device)
            pred = model(cat, num)
            loss = loss_fn(pred.squeeze(), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        train_metrics = evaluate_original_space(model, train_loader, device, y_scaler, args.log_loss)
        val_metrics = evaluate_original_space(model, val_loader, device, y_scaler, args.log_loss)
        scheduler.step(val_metrics["rmse"])
        train_rmse_history.append(train_metrics["rmse"])
        val_rmse_history.append(val_metrics["rmse"])
        train_mape_history.append(train_metrics["mape"])
        val_mape_history.append(val_metrics["mape"])
        curr_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | train_rmse={train_metrics['rmse']:.2f} | train_mape={train_metrics['mape']:.2f}% | "
              f"val_rmse={val_metrics['rmse']:.2f} | val_mape={val_metrics['mape']:.2f}% | val_mae={val_metrics['mae']:.2f} | "
              f"val_r2={val_metrics['r2']:.4f} | lr={curr_lr:.6f}")
        if val_metrics["rmse"] < best_rmse - 1e-6:
            best_rmse, best_mae, best_mape, best_epoch = val_metrics["rmse"], val_metrics["mae"], val_metrics["mape"], epoch
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
        else:
            patience_counter += 1
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"best validation RMSE: {best_rmse:.4f} (epoch {best_epoch})")

    plot_path = os.path.join(out_dir, f"training_curves.pdf")
    plot_training_curves(train_rmse_history, val_rmse_history, train_mape_history, val_mape_history,
                         plot_path, "TabTransformer", args.use_features)

    metadata = {
        'experiment_info': {
            'experiment_name': experiment_name,
            'model_type': 'TabTransformer',
            'timestamp': ts,
            'feature_selection': 'predefined' if args.use_features else 'all',
        },
        'hyperparameters': vars(args),
        'results': {
            'best_val_rmse': float(best_rmse),
            'best_val_mae': float(best_mae),
            'best_val_mape': float(best_mape),
            'best_epoch': int(best_epoch)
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
            'metadata': 'metadata.json',
        }
    }

    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"metadata saved to: {metadata_path}")

    final_experiment_name = f"tabtransformer_{feature_suffix}_{best_rmse:.2f}_{ts}"
    final_out_dir = os.path.join(base_dir, "experiment", final_experiment_name)
    if final_out_dir != out_dir:
        os.rename(out_dir, final_out_dir)
        out_dir = final_out_dir
        print(f"rename experiment folder to: {out_dir}")
    print(f"experiment completed! folder: {out_dir}")


if __name__ == "__main__":
    main()
