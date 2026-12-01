"""NSL-KDD99 dataset loading and schema validation."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Official 41 NSL-KDD99 feature names in exact column order
NSL_KDD_FEATURES: list[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

ALL_COLUMNS_WITH_DIFFICULTY: list[str] = NSL_KDD_FEATURES + ["class", "difficulty_level"]
ALL_COLUMNS_WITHOUT_DIFFICULTY: list[str] = NSL_KDD_FEATURES + ["class"]


def _has_header(file_path: Path) -> bool:
    """Detect whether a CSV/TXT file starts with a header row."""
    with file_path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    if not first_line:
        return False
    first_tokens = [tok.strip() for tok in first_line.split(",")]
    return first_tokens[0] == "duration" and "protocol_type" in first_tokens


def load_nsl_kdd_file(file_path: str | Path) -> pd.DataFrame:
    """Load an NSL-KDD99 dataset file (with or without headers).

    Args:
        file_path: Path to ``KDDTrain+.txt``, ``KDDTest+.txt``, or similar CSV file.

    Returns:
        DataFrame with standardized column names.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"NSL-KDD dataset file not found: {path}")

    has_hdr = _has_header(path)
    if has_hdr:
        df = pd.read_csv(path)
    else:
        # Peek column count from first row
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        num_cols = len(first_line.split(","))
        if num_cols == len(ALL_COLUMNS_WITH_DIFFICULTY):
            names = ALL_COLUMNS_WITH_DIFFICULTY
        elif num_cols == len(ALL_COLUMNS_WITHOUT_DIFFICULTY):
            names = ALL_COLUMNS_WITHOUT_DIFFICULTY
        else:
            raise ValueError(
                f"Unexpected column count {num_cols} in {path}. "
                f"Expected {len(ALL_COLUMNS_WITHOUT_DIFFICULTY)} or {len(ALL_COLUMNS_WITH_DIFFICULTY)}."
            )
        df = pd.read_csv(path, header=None, names=names)

    # Validate required 41 features + class
    missing_cols = [c for c in ALL_COLUMNS_WITHOUT_DIFFICULTY if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset {path} is missing expected columns: {missing_cols}")

    # Normalize string columns
    for col in ("protocol_type", "service", "flag", "class"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    logger.info("Loaded %s: shape=%s", path.name, df.shape)
    return df


def load_train_test_datasets(
    raw_dir: str | Path = "NSL-KDD99",
    train_filename: str = "KDDTrain+.txt",
    test_filename: str = "KDDTest+.txt",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official NSL-KDD99 training and testing splits and verify schema parity.

    Args:
        raw_dir: Directory containing the raw NSL-KDD99 files.
        train_filename: Training file name.
        test_filename: Testing file name.

    Returns:
        Tuple of ``(train_df, test_df)``.
    """
    raw_path = Path(raw_dir)
    train_df = load_nsl_kdd_file(raw_path / train_filename)
    test_df = load_nsl_kdd_file(raw_path / test_filename)

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            f"Train/test schema mismatch: train={list(train_df.columns)} vs test={list(test_df.columns)}"
        )

    return train_df, test_df


def extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract attack labels and optional difficulty_level into a metadata DataFrame.

    Args:
        df: Raw NSL-KDD DataFrame.

    Returns:
        DataFrame with ``class``, ``attack_binary`` (0=normal, 1=attack),
        and ``difficulty_level`` (if present).
    """
    meta = pd.DataFrame(index=df.index)
    meta["class"] = df["class"].astype(str)
    meta["attack_binary"] = (meta["class"] != "normal").astype(int)
    if "difficulty_level" in df.columns:
        meta["difficulty_level"] = df["difficulty_level"].astype(int)
    return meta


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics and data quality summary for a DataFrame."""
    return {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_columns": int(df.columns.duplicated().sum()),
        "class_distribution": df["class"].value_counts().to_dict() if "class" in df.columns else {},
    }
