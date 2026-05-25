"""Project-wide constants and paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data"
MODEL_DIR    = DATA_DIR / "models"
PROC_DIR     = DATA_DIR / "processed"
PLOT_DIR     = DATA_DIR / "plots"

SEQ_LEN     = 20
BATCH_SIZE  = 64
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.2

TRAIN_END = "2023-01-01"
VALID_END = "2024-01-01"
TEST_END  = "2025-03-01"

RESULTS_JSON   = PROC_DIR / "lstm_results.json"
BASELINE_CSV   = PROC_DIR / "baseline_results.csv"
HISTORY_CSV    = PROC_DIR / "training_history.csv"
MULTISTEP_JSON = PROC_DIR / "multistep_results.json"
FORECAST_JSON  = PROC_DIR / "forecast_predictions.json"
