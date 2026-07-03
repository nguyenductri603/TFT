
# %% [markdown]
# # TFT Proxy — CO₂-WAG Reservoir Forecasting
# **Pipeline:** Data → Optuna HPO → Train → Evaluate → Export
#
# This notebook is structured into 6 independent, runnable cells.
# Variables created in each cell persist in the global scope for use by later cells.

# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████
### CELL 1: Environment Setup & Imports ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

import os
import gc
import time
import pickle
import warnings
import collections
from datetime import timedelta

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# PyTorch & Lightning
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger

# PyTorch Forecasting
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import MultiLoss, MAE, RMSE
from pytorch_forecasting.data.encoders import NaNLabelEncoder, MultiNormalizer, TorchNormalizer

# Optuna
import optuna
from optuna.integration import PyTorchLightningPruningCallback

# Sklearn Metrics
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error


# ── PyTorch 2.6+ Checkpoint Loading Compatibility Fix ──
_original_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _torch_load_compat

# ── Suppress warnings for clean notebook output ──
warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision('medium')

# ── Reproducibility Seeds ──
SEED = 42
pl.seed_everything(SEED, workers=True)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ══════════════════════════════════════════════════════════════
# GLOBAL CONFIGURATION
# ══════════════════════════════════════════════════════════════

CFG = {
    # Paths — update these for your environment
    "trainval_path": "/kaggle/input/datasets/tringuyenduchaha/time-series-dataset/EOR_CO2_train_monthly.csv",
    "test_path":     "/kaggle/input/datasets/tringuyenduchaha/time-series-dataset/EOR_CO2_test_monthly.csv",
    "log_dir":       "/kaggle/working",
    "export_dir":    "/kaggle/working/artifacts",   # export directory for Cell 6

    # Features
    "target_cols":  ["FOPR (bbl/day)", "FGPR (ft3/day)"],
    "known_reals":  ["FWIR (bbl/day)", "FGIR (ft3/day)"],
    "static_reals": ["HC_CO2", "HC_Water"],
    "lag_steps":    [1, 7, 14],

    # Data splitting
    "split_ratio":  0.8,      # 80% train / 20% val (applied to trainval and HPO subsets)
    "n_hpo_cases":  20,       # Number of cases sampled from trainval for fast HPO

    # Fixed model / data settings (not searched by Optuna)
    "max_prediction_length": 24,
    "batch_size":            128,
    "num_workers":           0,   # MUST be 0 on Kaggle to prevent deadlocks

    # reduce_on_plateau_reduction: 2.0 produced R²=0.985/0.999.
    # Changing it to 0.5 degraded performance — keep at 2.0 for this dataset.
    "reduce_on_plateau_reduction": 2.0,
}

# Dynamically build unknown reals from lag features
CFG["unknown_reals"] = list(CFG["target_cols"]) + [
    f"{col.split(' ')[0]}_lag_{lag}"
    for col in CFG["target_cols"]
    for lag in CFG["lag_steps"]
]

HPO = {
    "n_trials":          20,
    "epochs_per_trial":  20,
    "final_epochs":      50,     # Full training with best params
    "pruning_warmup":    12,     # Don't prune before epoch 12
    "hpo_subsample":     500,    # Use last N steps/case for HPO (speed!)
    "final_patience":    25,     # EarlyStopping patience for final training
}

print("╔═══════════════════════════════════════════════════════╗")
print("║  TFT Proxy — CO₂-WAG Reservoir Forecasting          ║")
print("║  Pipeline: Data → Optuna HPO → Train → Evaluate     ║")
print("╚═══════════════════════════════════════════════════════╝")
print(f"\n  Device:  {'CUDA — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"  Seed:    {SEED}")
print(f"  Targets: {CFG['target_cols']}")
print(f"  Lag steps: {CFG['lag_steps']}")
print(f"\n✅ Cell 1 Complete — Environment ready.\n")


# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████
### CELL 2: Data Preprocessing & DataLoaders ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

def prep_data(path, scalers=None):
    """Loads, cleans, creates lags, and Min-Max scales the data."""
    print(f"Loading {os.path.basename(path)}...")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values(["Case", "Date"]).reset_index(drop=True)
    df["Case"] = df["Case"].astype(str)
    df["time_idx"] = df.groupby("Case").cumcount()

    # Create Lags
    for lag in CFG["lag_steps"]:
        for col in CFG["target_cols"]:
            lag_col = f"{col.split(' ')[0]}_lag_{lag}"
            df[lag_col] = df.groupby("Case")[col].shift(lag).fillna(df[col])

    # Min-Max Scaling
    is_train = scalers is None
    if is_train:
        scalers = {}
        for col in CFG["target_cols"]:
            scalers[col] = {"min": df[col].min(), "range": df[col].max() - df[col].min()}

    for col in CFG["target_cols"]:
        s = scalers[col]
        df[col] = (df[col] - s["min"]) / s["range"]
        for lag in CFG["lag_steps"]:
            lag_col = f"{col.split(' ')[0]}_lag_{lag}"
            df[lag_col] = (df[lag_col] - s["min"]) / s["range"]

    print(f"  {len(df)} rows, {df['Case'].nunique()} cases")
    return df, scalers


def subsample_data(df, max_steps_per_case):
    """Take only the LAST N steps per case for faster HPO."""
    dfs = []
    for cid in df["Case"].unique():
        dfs.append(df[df["Case"] == cid].tail(max_steps_per_case))
    result = pd.concat(dfs, ignore_index=True)
    result["time_idx"] = result.groupby("Case").cumcount()
    return result


def build_dataset(df, max_encoder_length):
    """Build a TimeSeriesDataSet with given encoder length."""
    return TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target=CFG["target_cols"],
        group_ids=["Case"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=CFG["max_prediction_length"],
        static_categoricals=["Case"],
        static_reals=CFG["static_reals"],
        time_varying_known_reals=CFG["known_reals"],
        time_varying_unknown_reals=CFG["unknown_reals"],
        categorical_encoders={"Case": NaNLabelEncoder(add_nan=True)},
        target_normalizer=MultiNormalizer([
            TorchNormalizer(method="identity", center=False),
            TorchNormalizer(method="identity", center=False),
        ]),
        add_relative_time_idx=True,
        add_encoder_length=True,
    )


def build_model(training_ds, params):
    """Build TFT model from a dataset + hyperparameter dict."""
    return TemporalFusionTransformer.from_dataset(
        training_ds,
        learning_rate=params["learning_rate"],
        hidden_size=params["hidden_size"],
        attention_head_size=params["attention_head_size"],
        dropout=params["dropout"],
        hidden_continuous_size=params["hidden_size"] // 2,
        lstm_layers=params["lstm_layers"],
        loss=MultiLoss([RMSE(), RMSE()], weights=[5.0, 1.0]),
        reduce_on_plateau_reduction=CFG["reduce_on_plateau_reduction"],
    )


# ── Load train/val dataset (scalers fit here) ──
trainval_df, scalers = prep_data(CFG["trainval_path"])

# ── Split trainval into train (80%) and val (20%) by Case ──
all_cases = trainval_df["Case"].unique()
np.random.seed(SEED)
np.random.shuffle(all_cases)
split_idx = int(len(all_cases) * CFG["split_ratio"])
train_cases = all_cases[:split_idx]
val_cases   = all_cases[split_idx:]

train_df = trainval_df[trainval_df["Case"].isin(train_cases)].copy()
train_df["time_idx"] = train_df.groupby("Case").cumcount()

val_df = trainval_df[trainval_df["Case"].isin(val_cases)].copy()
val_df["time_idx"] = val_df.groupby("Case").cumcount()

# ── Load test dataset (BLIND — untouched until Cell 5) ──
test_df, _ = prep_data(CFG["test_path"], scalers)

print(f"\n  Scalers (fit on trainval dataset before split):")
for col, s in scalers.items():
    print(f"    {col}: min={s['min']:.4f}, range={s['range']:.4f}")

print(f"\n  Train/Val Split ({int(CFG['split_ratio']*100)}:{int((1-CFG['split_ratio'])*100)}):")
print(f"    TrainVal: {trainval_df.shape}  ({trainval_df['Case'].nunique()} total cases)")
print(f"    Train   : {train_df.shape}  ({train_df['Case'].nunique()} cases)  ← final model training")
print(f"    Val     : {val_df.shape}  ({val_df['Case'].nunique()} cases)  ← final validation")
print(f"    Test    : {test_df.shape}  ({test_df['Case'].nunique()} cases)  ← BLIND (Cell 5 only)")
print(f"\n✅ Cell 2 Complete — train/val/test ready. Test set is fully blind.\n")


# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████
### CELL 3: Hyperparameter Optimization (Optuna HPO) ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

print("\n" + "=" * 55)
print("🔍 OPTUNA HYPERPARAMETER OPTIMIZATION")
print("=" * 55)

bs  = CFG["batch_size"]
nw  = CFG["num_workers"]
sub = HPO["hpo_subsample"]

# ── Extract 20 random cases from trainval_df, then split 80:20 for HPO ──
np.random.seed(SEED + 1)  # different seed from the main split to avoid overlap bias
hpo_pool = np.random.choice(
    trainval_df["Case"].unique(), size=CFG["n_hpo_cases"], replace=False
)

# Split the 20 HPO cases into 80% train / 20% val
hpo_split_idx   = int(len(hpo_pool) * CFG["split_ratio"])
hpo_train_cases = hpo_pool[:hpo_split_idx]   # 16 cases
hpo_val_cases   = hpo_pool[hpo_split_idx:]   #  4 cases

hpo_train_full = trainval_df[trainval_df["Case"].isin(hpo_train_cases)].copy()
hpo_train_full["time_idx"] = hpo_train_full.groupby("Case").cumcount()
hpo_val_full = trainval_df[trainval_df["Case"].isin(hpo_val_cases)].copy()
hpo_val_full["time_idx"] = hpo_val_full.groupby("Case").cumcount()

# Subsample time steps for extra speed
hpo_train = subsample_data(hpo_train_full, sub)
hpo_val   = subsample_data(hpo_val_full, sub)

print(f"  HPO pool: {CFG['n_hpo_cases']} cases from {trainval_df['Case'].nunique()} trainval cases")
print(f"    HPO train: {len(hpo_train_cases)} cases → {len(hpo_train)} rows (last {sub} steps/case)")
print(f"    HPO val:   {len(hpo_val_cases)} cases → {len(hpo_val)} rows (last {sub} steps/case)")
print(f"  Trials: {HPO['n_trials']}, Epochs/trial: {HPO['epochs_per_trial']}")
print(f"  ⚠ test_df ({test_df['Case'].nunique()} cases) is NOT used — remains blind.")

del hpo_train_full, hpo_val_full  # free intermediate copies


def objective(trial):
    """Optuna objective: train a TFT on subsampled data and return val_loss."""
    params = {
        "hidden_size":        trial.suggest_categorical("hidden_size", [64, 128]),
        "attention_head_size": 4,            # Fixed
        "dropout":            trial.suggest_float("dropout", 0.12, 0.20),
        "lstm_layers":        2,             # Fixed
        "learning_rate":      trial.suggest_float("learning_rate", 3e-3, 8e-3, log=True),
        "gradient_clip_val":  trial.suggest_float("gradient_clip_val", 0.3, 1.0),
        "max_encoder_length": trial.suggest_int("max_encoder_length", 115, 140),
    }

    try:
        ds_train = build_dataset(hpo_train, params["max_encoder_length"])
        ds_val = TimeSeriesDataSet.from_dataset(
            ds_train, hpo_val, predict=True, stop_randomization=True
        )
    except Exception as e:
        print(f"  Trial {trial.number}: Dataset failed — {e}")
        raise optuna.TrialPruned()

    train_dl = ds_train.to_dataloader(train=True,  batch_size=bs, num_workers=nw)
    val_dl   = ds_val.to_dataloader(train=False, batch_size=bs, num_workers=nw)

    try:
        tft = build_model(ds_train, params)
    except Exception as e:
        print(f"  Trial {trial.number}: Model failed — {e}")
        raise optuna.TrialPruned()

    # Train — NO EarlyStopping! Trials that plateau at 0.8 need all
    # epochs to break through. Only Optuna's MedianPruner kills bad trials.
    trainer = pl.Trainer(
        max_epochs=HPO["epochs_per_trial"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        gradient_clip_val=params["gradient_clip_val"],
        num_sanity_val_steps=0,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        callbacks=[
            PyTorchLightningPruningCallback(trial, monitor="val_loss"),
        ],
    )

    try:
        trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    except optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        print(f"  Trial {trial.number}: Training failed — {e}")
        raise optuna.TrialPruned()

    val_loss = trainer.callback_metrics.get("val_loss")

    # Free GPU memory
    del trainer, tft, train_dl, val_dl, ds_train, ds_val
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if val_loss is None:
        return float("inf")
    return val_loss.item()


# ── Run Optuna Study ──
study = optuna.create_study(
    study_name="tft_co2wag",
    direction="minimize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=HPO["pruning_warmup"],
    ),
)

t0 = time.time()
study.optimize(objective, n_trials=HPO["n_trials"], show_progress_bar=True)
hpo_elapsed = time.time() - t0

# ── Print Results ──
n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
n_pruned   = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])

print(f"\n  {'━' * 50}")
print(f"  HPO COMPLETE — {str(timedelta(seconds=int(hpo_elapsed)))}")
print(f"  {'━' * 50}")
print(f"  Trials: {n_complete} complete, {n_pruned} pruned")
print(f"  Best trial: #{study.best_trial.number} (val_loss={study.best_trial.value:.6f})")

# Extract best_params into global scope for Cell 4
best_params = study.best_trial.params
# Inject the fixed hyperparameters that Optuna doesn't search
best_params["attention_head_size"] = 4
best_params["lstm_layers"] = 2

print(f"\n  Best Hyperparameters:")
print(f"  ┌{'─'*32}┬{'─'*14}┐")
for k, v in sorted(best_params.items()):
    v_str = f"{v:.6f}" if isinstance(v, float) else str(v)
    print(f"  │ {k:<30} │ {v_str:>12} │")
print(f"  └{'─'*32}┴{'─'*14}┘")

# ── Plot optimization history ──
try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Optuna Optimization Results", fontsize=14, fontweight="bold")

    vals = [t.value for t in study.trials
            if t.value is not None and t.value < float("inf")]
    if vals:
        axes[0].plot(vals, "o-", markersize=4, alpha=0.7)
        axes[0].plot(np.minimum.accumulate(vals), "r-", lw=2, label="Best so far")
        axes[0].legend()
    axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Val Loss")
    axes[0].set_title("Optimization History"); axes[0].grid(True, alpha=0.3)

    try:
        imp = optuna.importance.get_param_importances(study)
        names = list(imp.keys())[:7]
        axes[1].barh(range(len(names)), [imp[n] for n in names], color="steelblue")
        axes[1].set_yticks(range(len(names))); axes[1].set_yticklabels(names)
        axes[1].set_xlabel("Importance"); axes[1].set_title("Parameter Importance")
        axes[1].grid(True, alpha=0.3, axis="x")
    except Exception:
        axes[1].text(0.5, 0.5, "Importance\nnot available", ha="center", va="center")
    plt.tight_layout(); plt.show()
except Exception as e:
    print(f"  ⚠ Plot failed: {e}")

# Clean up HPO-specific data
del hpo_train, hpo_val
gc.collect()

print(f"\n✅ Cell 3 Complete — best_params and study available in global scope.\n")


# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████
### CELL 4: Final High-Fidelity Training ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

print("\n" + "=" * 55)
print("🔥 FINAL TRAINING — Full Data + Best Hyperparameters")
print("=" * 55)

enc_len = best_params["max_encoder_length"]

print(f"  Encoder: {enc_len}, Prediction: {CFG['max_prediction_length']}")
print(f"  Epochs: {HPO['final_epochs']}, Batch: {CFG['batch_size']}")
for k, v in sorted(best_params.items()):
    print(f"    {k}: {v}")

# ── Build datasets: train + val (val_df for monitoring, NOT test_df) ──
training_ds = build_dataset(train_df, enc_len)
val_ds = TimeSeriesDataSet.from_dataset(
    training_ds, val_df, predict=True, stop_randomization=True
)

train_dataloader = training_ds.to_dataloader(
    train=True, batch_size=CFG["batch_size"], num_workers=CFG["num_workers"]
)
val_dataloader = val_ds.to_dataloader(
    train=False, batch_size=CFG["batch_size"], num_workers=CFG["num_workers"]
)

# ── Build BLIND test dataloader (test_df — never seen during training) ──
test_ds_eval = TimeSeriesDataSet.from_dataset(
    training_ds, test_df, predict=False, stop_randomization=True
)
test_dataloader = test_ds_eval.to_dataloader(
    train=False, batch_size=CFG["batch_size"] * 2, num_workers=CFG["num_workers"]
)

print(f"  Dataloaders — train: {len(train_dataloader)}, val: {len(val_dataloader)} (from val_df)")
print(f"  Blind test:    test: {len(test_dataloader)} (from test_df — NOT used in training)")

# ── Build and inspect model ──
tft = build_model(training_ds, best_params)
n_params = sum(p.numel() for p in tft.parameters() if p.requires_grad)
print(f"  Trainable parameters: {n_params:,}")

# ── Setup Trainer ──
csv_logger = CSVLogger(save_dir=CFG["log_dir"], name="tft_logs")

trainer = pl.Trainer(
    max_epochs=HPO["final_epochs"],
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1,
    strategy="auto",
    precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
    gradient_clip_val=best_params["gradient_clip_val"],
    num_sanity_val_steps=0,
    logger=csv_logger,
    callbacks=[
        # patience=25: the LR scheduler needs time to adjust after plateaus.
        # With reduce_on_plateau_reduction=2.0, LR spikes cause temporary
        # val_loss increases. patience must be large enough to survive these.
        EarlyStopping(monitor="val_loss", patience=HPO["final_patience"], mode="min", verbose=True),
        LearningRateMonitor(),
    ],
)

# ── Execute Training (validates against val_df, test_df remains blind) ──
t0 = time.time()
trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
train_elapsed = time.time() - t0

print(f"\n✅ Cell 4 Complete — Training finished in {str(timedelta(seconds=int(train_elapsed)))}.")
print(f"   Model (tft), test_dataloader, training_ds available in global scope.")
print(f"   test_df remains BLIND — ready for Cell 5 evaluation.\n")


# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████════════════════════
### CELL 5: Diagnostics & Explainable AI (XAI) ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

# ────────────────────────────────────────────────────────────
# 5A. TRAINING vs VALIDATION LOSS CURVE
# ────────────────────────────────────────────────────────────

print("=" * 55)
print("📉 TRAINING vs VALIDATION LOSS CURVE")
print("=" * 55)

try:
    # Read the CSV logger metrics file
    log_version_dir = csv_logger.log_dir  # e.g. /kaggle/working/tft_logs/version_0
    metrics_path = os.path.join(log_version_dir, "metrics.csv")
    metrics_df = pd.read_csv(metrics_path)

    # CSVLogger writes train_loss and val_loss on separate rows; pivot to align by epoch
    epoch_train = metrics_df.dropna(subset=["train_loss_epoch"]).groupby("epoch")["train_loss_epoch"].mean()
    epoch_val   = metrics_df.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(epoch_train.index, epoch_train.values, label="Train Loss", linewidth=2, color="#1f77b4")
    ax.plot(epoch_val.index,   epoch_val.values,   label="Val Loss",   linewidth=2, color="#ff7f0e")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training vs Validation Loss", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    print("  Loss curve plotted successfully.")
except Exception as e:
    print(f"  ⚠ Loss curve unavailable (CSVLogger metrics not found): {e}")
    print("    This can happen if training was too short or logger path changed.")


# ────────────────────────────────────────────────────────────
# 5B. GLOBAL METRICS (R², MAPE) ON BLIND TEST SET
# ────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("📊 OVERALL METRICS & PARITY PLOTS (BLIND TEST SET)")
print("=" * 55)
print(f"  Evaluating on {test_df['Case'].nunique()} unseen test cases...")

output = tft.predict(test_dataloader, mode="prediction", return_x=True)

for i, col in enumerate(CFG["target_cols"]):
    s = scalers[col]

    preds_raw   = output.output[i] if isinstance(output.output, (list, tuple)) else output.output[..., i]
    actuals_raw = output.x["decoder_target"][i] if isinstance(output.x["decoder_target"], (list, tuple)) else output.x["decoder_target"][..., i]

    preds   = preds_raw.cpu().numpy().flatten()
    actuals = actuals_raw.cpu().numpy().flatten()

    # Inverse scale
    preds   = (preds   * s["range"]) + s["min"]
    actuals = (actuals * s["range"]) + s["min"]

    # Metrics
    mask = np.abs(actuals) > 1e-6
    r2   = r2_score(actuals, preds)
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    mape = mean_absolute_percentage_error(actuals[mask], preds[mask]) * 100 if mask.sum() > 0 else 0
    print(f"  {col:<20} | R²: {r2:6.4f} | RMSE: {rmse:10.2f} | MAPE: {mape:6.2f}%")

    # Parity + Residual Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Global Diagnostics: {col} (R² = {r2:.3f})", fontsize=14, fontweight="bold")

    min_val = min(actuals.min(), preds.min())
    max_val = max(actuals.max(), preds.max())
    axes[0].scatter(actuals, preds, alpha=0.3, color="#1f77b4", s=10)
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Fit")
    axes[0].set_title("Parity Plot (Actual vs Predicted)")
    axes[0].set_xlabel("Actual Values"); axes[0].set_ylabel("Predicted Values")
    axes[0].grid(True, alpha=0.3); axes[0].legend()

    residuals = actuals - preds
    axes[1].scatter(preds, residuals, alpha=0.3, color="#2ca02c", s=10)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=2)
    axes[1].set_title("Residual Plot (Heteroscedasticity Check)")
    axes[1].set_xlabel("Predicted Values"); axes[1].set_ylabel("Residual")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout(); plt.show()


# ────────────────────────────────────────────────────────────
# 5C. ERROR DISTRIBUTION
# ────────────────────────────────────────────────────────────

print("\n📊 Error Distribution:")
for i, col in enumerate(CFG["target_cols"]):
    s = scalers[col]
    preds_raw   = output.output[i] if isinstance(output.output, (list, tuple)) else output.output[..., i]
    actuals_raw = output.x["decoder_target"][i] if isinstance(output.x["decoder_target"], (list, tuple)) else output.x["decoder_target"][..., i]

    preds   = preds_raw.cpu().numpy().flatten()
    actuals = actuals_raw.cpu().numpy().flatten()
    errors  = (actuals * s["range"] + s["min"]) - (preds * s["range"] + s["min"])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors, bins=50, color="steelblue", edgecolor="navy", alpha=0.7, density=True)
    ax.axvline(0, color="red", linestyle="--", linewidth=2)
    ax.set_title(f"Error Distribution — {col}\nμ={np.mean(errors):.1f}, σ={np.std(errors):.1f}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Error (Actual - Predicted)"); ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()


# ────────────────────────────────────────────────────────────
# 5D. TFT INTERPRETABILITY — Variable Importance & Attention
# ────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("🧠 TFT INTERPRETABILITY (XAI)")
print("=" * 55)

try:
    interpretation = tft.interpret_output(
        tft.predict(test_dataloader, mode="raw", return_x=True),
        reduction="mean",
    )

    # Variable Importance — Encoder
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("TFT Variable Importance (Blind Test)", fontsize=15, fontweight="bold")

    # Encoder importance
    if "encoder_variables" in interpretation:
        enc_imp = interpretation["encoder_variables"]
        enc_names = training_ds.encoder_variables if hasattr(training_ds, "encoder_variables") else [f"Var {i}" for i in range(len(enc_imp))]
        sorted_idx = np.argsort(enc_imp.cpu().numpy())
        axes[0].barh(range(len(sorted_idx)), enc_imp.cpu().numpy()[sorted_idx], color="#2196F3")
        axes[0].set_yticks(range(len(sorted_idx)))
        axes[0].set_yticklabels([enc_names[j] for j in sorted_idx], fontsize=9)
        axes[0].set_title("Encoder Variable Importance")
        axes[0].set_xlabel("Importance")
        axes[0].grid(True, alpha=0.3, axis="x")
    else:
        axes[0].text(0.5, 0.5, "Encoder importance\nnot available", ha="center", va="center")

    # Decoder importance
    if "decoder_variables" in interpretation:
        dec_imp = interpretation["decoder_variables"]
        dec_names = training_ds.decoder_variables if hasattr(training_ds, "decoder_variables") else [f"Var {i}" for i in range(len(dec_imp))]
        sorted_idx = np.argsort(dec_imp.cpu().numpy())
        axes[1].barh(range(len(sorted_idx)), dec_imp.cpu().numpy()[sorted_idx], color="#FF9800")
        axes[1].set_yticks(range(len(sorted_idx)))
        axes[1].set_yticklabels([dec_names[j] for j in sorted_idx], fontsize=9)
        axes[1].set_title("Decoder Variable Importance")
        axes[1].set_xlabel("Importance")
        axes[1].grid(True, alpha=0.3, axis="x")
    else:
        axes[1].text(0.5, 0.5, "Decoder importance\nnot available", ha="center", va="center")

    plt.tight_layout(); plt.show()

    # Attention Weights heatmap
    if "attention" in interpretation:
        attn = interpretation["attention"].cpu().numpy()
        fig, ax = plt.subplots(figsize=(12, 4))
        im = ax.imshow(attn.T if attn.ndim == 2 else attn.reshape(1, -1),
                       aspect="auto", cmap="YlOrRd", interpolation="nearest")
        ax.set_title("TFT Attention Weights (Averaged)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Encoder Time Steps")
        ax.set_ylabel("Attention Head" if attn.ndim == 2 else "")
        plt.colorbar(im, ax=ax, label="Attention Weight")
        plt.tight_layout(); plt.show()
        print("  Attention weights plotted.")
    else:
        print("  ⚠ Attention weights not available in interpretation output.")

except Exception as e:
    print(f"  ⚠ Interpretability plotting failed: {e}")
    print("    This can happen with certain PyTorch Forecasting versions.")
    import traceback; traceback.print_exc()


# ────────────────────────────────────────────────────────────
# 5E. TOTAL CASE TRAJECTORIES (Full time-series reconstruction)
# ────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("📈 TOTAL CASE TIME SERIES RECONSTRUCTION")
print("=" * 55)

enc_len = training_ds.max_encoder_length
pred_len = CFG["max_prediction_length"]

for case_id in test_df["Case"].unique():
    case_df = test_df[test_df["Case"] == str(case_id)].copy()
    if len(case_df) < (enc_len + pred_len):
        continue

    case_ds = TimeSeriesDataSet.from_dataset(
        training_ds, case_df, predict=False, stop_randomization=True
    )
    case_dl = case_ds.to_dataloader(train=False, batch_size=128, num_workers=0)
    raw_preds = tft.predict(case_dl, mode="prediction", return_x=True, return_index=True)

    for i, col in enumerate(CFG["target_cols"]):
        s = scalers[col]
        pred_dict = collections.defaultdict(list)
        preds_target = raw_preds.output[i].cpu().numpy() if isinstance(raw_preds.output, (list, tuple)) else raw_preds.output[..., i].cpu().numpy()
        time_indices = raw_preds.index["time_idx"].values

        for batch_idx, start_time_idx in enumerate(time_indices):
            for step in range(preds_target.shape[1]):
                current_time = start_time_idx + step
                val_unscaled = (preds_target[batch_idx, step] * s["range"]) + s["min"]
                pred_dict[current_time].append(val_unscaled)

        sorted_times = sorted(pred_dict.keys())
        avg_preds = [np.mean(pred_dict[t]) for t in sorted_times]

        actuals = case_df.set_index("time_idx")[col].loc[sorted_times].values
        actuals_unscaled = (actuals * s["range"]) + s["min"]

        plt.figure(figsize=(14, 5))
        plt.plot(sorted_times, actuals_unscaled, label=f"Actual Simulated {col}",
                 color="blue", linewidth=2.5)
        plt.plot(sorted_times, avg_preds, label="TFT Proxy Prediction",
                 color="orange", linestyle="--", linewidth=2.5)
        plt.title(f"Full Production History — Case: {case_id} — {col}",
                  fontsize=13, fontweight="bold")
        plt.xlabel("Simulation Time Steps", fontsize=11)
        plt.ylabel(col, fontsize=11)
        plt.legend(); plt.grid(True, alpha=0.3); plt.show()

print(f"\n✅ Cell 5 Complete — All diagnostics and XAI plots generated.\n")


# ══════════════════════════════════════════════════════════════
# ██████████████████████████████████████████████████████████████
### CELL 6: Export Artifacts ###
# ██████████████████████████████████████████████████████████████
# ══════════════════════════════════════════════════════════════
# %%

print("=" * 55)
print("💾 EXPORTING ARTIFACTS")
print("=" * 55)

export_dir = CFG["export_dir"]
os.makedirs(export_dir, exist_ok=True)

# ── 6A. Save Model Weights ──
model_path = os.path.join(export_dir, "tft_best_model.ckpt")
trainer.save_checkpoint(model_path)
print(f"  ✅ Model checkpoint saved: {model_path}")
print(f"     Size: {os.path.getsize(model_path) / 1e6:.1f} MB")

# Also save raw state_dict for portability
state_dict_path = os.path.join(export_dir, "tft_state_dict.pth")
torch.save(tft.state_dict(), state_dict_path)
print(f"  ✅ State dict saved:       {state_dict_path}")

# ── 6B. Save Scalers ──
scalers_path = os.path.join(export_dir, "scalers.pkl")
with open(scalers_path, "wb") as f:
    pickle.dump(scalers, f)
print(f"  ✅ Scalers saved:          {scalers_path}")

# ── 6C. Save Optuna Study ──
study_path = os.path.join(export_dir, "optuna_study.pkl")
with open(study_path, "wb") as f:
    pickle.dump(study, f)
print(f"  ✅ Optuna study saved:     {study_path}")

# ── 6D. Save Best Hyperparameters as JSON for quick reference ──
import json
best_params_path = os.path.join(export_dir, "best_params.json")
# Convert any numpy types to native Python for JSON serialization
serializable_params = {k: (int(v) if isinstance(v, (np.integer,)) else
                           float(v) if isinstance(v, (np.floating,)) else v)
                       for k, v in best_params.items()}
with open(best_params_path, "w") as f:
    json.dump(serializable_params, f, indent=2)
print(f"  ✅ Best params (JSON):     {best_params_path}")

# ── Summary ──
print(f"\n  {'━' * 50}")
print(f"  All artifacts exported to: {export_dir}/")
print(f"  {'━' * 50}")
print(f"    tft_best_model.ckpt  — Full Lightning checkpoint")
print(f"    tft_state_dict.pth   — Portable PyTorch weights")
print(f"    scalers.pkl          — Min-Max scaler parameters")
print(f"    optuna_study.pkl     — Complete Optuna study object")
print(f"    best_params.json     — Best hyperparameters (readable)")

print(f"\n✅ Cell 6 Complete — All artifacts exported successfully.")
print(f"\n{'═' * 55}")
print(f"🏁 PIPELINE COMPLETE")
print(f"{'═' * 55}")
