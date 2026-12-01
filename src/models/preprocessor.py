"""
Data preprocessing for model training.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core import logger, settings

LABEL_COLUMN = "Class"
# Dropped from the model's inputs, but kept on the frame until the split so
# the temporal comparison (scripts/run_temporal_split_comparison.py) can
# sort by it.
TIME_COLUMN = "Time"


def drop_duplicate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows that repeat another row's model inputs and label.

    The source dataset contains 9,144 such rows (19 of them fraud). They
    differ at most in Time, which the model never sees, so to the model
    they are the same example. Left in, a random split puts copies on both
    sides: the test set then contains rows the model was trained on, which
    inflates test metrics (leakage). The first occurrence is kept, which is
    the earliest one because the source file is sorted by Time. No feature
    vector in the dataset appears with both labels, so this never has to
    pick between conflicting labels.
    """
    feature_cols = [c for c in df.columns if c not in (LABEL_COLUMN, TIME_COLUMN)]
    deduped = df.drop_duplicates(subset=[*feature_cols, LABEL_COLUMN]).reset_index(drop=True)
    removed = len(df) - len(deduped)
    if removed:
        logger.info(f"Dropped {removed} duplicate transactions ({len(deduped)} remain)")
    return deduped


def load_and_split_data(
    data_path: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = settings.RANDOM_STATE,
):
    """
    Load dataset, drop duplicate transactions, and create stratified
    train/validation/test splits.

    The validation split is carved out of the training portion (never
    from the raw pre-split data) so the test set stays fully held out
    for the final evaluation.

    Args:
        data_path: Path to CSV file
        test_size: Proportion of the full dataset reserved for testing
        val_size: Proportion of the full dataset reserved for validation
        random_state: Random seed

    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    df = drop_duplicate_transactions(pd.read_csv(data_path))

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Fraud rate: {df['Class'].mean():.2%}")

    # 'Time' (seconds since the first transaction in the source dump) is an
    # artifact of this specific dataset, not a generalizable fraud signal,
    # and isn't part of the V1-V28 + Amount contract the rest of the system
    # (API schema, frontend, synthetic generator) is built around.
    X = df.drop(columns=[LABEL_COLUMN, TIME_COLUMN], errors="ignore")
    y = df[LABEL_COLUMN]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    relative_val_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=relative_val_size, random_state=random_state, stratify=y_train_full,
    )

    logger.info(f"Train: {X_train.shape}, Fraud: {y_train.mean():.2%}")
    logger.info(f"Val:   {X_val.shape}, Fraud: {y_val.mean():.2%}")
    logger.info(f"Test:  {X_test.shape}, Fraud: {y_test.mean():.2%}")

    return X_train, X_val, X_test, y_train, y_val, y_test
