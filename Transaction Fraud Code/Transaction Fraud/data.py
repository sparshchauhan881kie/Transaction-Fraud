import pandas as pd
from pathlib import Path
import time

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path(__file__).resolve().parent / "data"

OUTPUT_PKL = INPUT_DIR / "fraud_transactions_all.pkl"
OUTPUT_PARQUET = INPUT_DIR / "fraud_transactions_all.parquet"

# ============================================================
# START
# ============================================================

start_time = time.time()

files = sorted(INPUT_DIR.glob("2018-*.pkl"))

print("=" * 80)
print("FRAUD TRANSACTION DATASET COMBINER")
print("=" * 80)

print(f"\nInput directory : {INPUT_DIR}")
print(f"Files found     : {len(files)}")

if not files:
    raise FileNotFoundError("No 2018-*.pkl files found.")

# ============================================================
# READ FILES
# ============================================================

dataframes = []
expected_columns = None

for i, file in enumerate(files, 1):

    print(f"[{i:3}/{len(files)}] Reading {file.name} ...", end=" ")

    df = pd.read_pickle(file)

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    if expected_columns is None:
        expected_columns = list(df.columns)
    else:
        if list(df.columns) != expected_columns:
            raise ValueError(
                f"\nColumn mismatch detected in {file.name}\n"
                f"Expected: {expected_columns}\n"
                f"Found:    {list(df.columns)}"
            )

    dataframes.append(df)

    print(f"{len(df):,} rows")

# ============================================================
# COMBINE
# ============================================================

print("\n" + "=" * 80)
print("COMBINING FILES")
print("=" * 80)

combined = pd.concat(
    dataframes,
    axis=0,
    ignore_index=True
)

print(f"\nCombined rows    : {len(combined):,}")
print(f"Combined columns : {len(combined.columns)}")

# ============================================================
# DATETIME
# ============================================================

print("\nConverting TX_DATETIME...")

combined["TX_DATETIME"] = pd.to_datetime(
    combined["TX_DATETIME"],
    errors="coerce"
)

# ============================================================
# CHECK DUPLICATES
# ============================================================

duplicates = combined["TRANSACTION_ID"].duplicated().sum()

print(f"\nDuplicate transaction IDs: {duplicates:,}")

if duplicates > 0:
    print("Removing duplicate transactions...")

    combined = combined.drop_duplicates(
        subset=["TRANSACTION_ID"],
        keep="first"
    )

# ============================================================
# SORT
# ============================================================

print("\nSorting by transaction time...")

combined = combined.sort_values(
    by=["TX_DATETIME", "TRANSACTION_ID"]
).reset_index(drop=True)

# ============================================================
# DATASET SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATASET SUMMARY")
print("=" * 80)

print(f"\nRows              : {len(combined):,}")
print(f"Columns           : {len(combined.columns)}")

print(f"Date range        : "
      f"{combined['TX_DATETIME'].min()} → "
      f"{combined['TX_DATETIME'].max()}")

print(f"Unique customers  : {combined['CUSTOMER_ID'].nunique():,}")
print(f"Unique terminals  : {combined['TERMINAL_ID'].nunique():,}")

# ============================================================
# FRAUD DISTRIBUTION
# ============================================================

print("\n" + "-" * 80)
print("FRAUD DISTRIBUTION")
print("-" * 80)

fraud_counts = combined["TX_FRAUD"].value_counts()

print(fraud_counts)

fraud_rate = combined["TX_FRAUD"].mean() * 100

print(f"\nFraud rate: {fraud_rate:.4f}%")

# ============================================================
# FRAUD SCENARIOS
# ============================================================

print("\n" + "-" * 80)
print("FRAUD SCENARIOS")
print("-" * 80)

print(
    combined["TX_FRAUD_SCENARIO"]
    .value_counts()
    .sort_index()
)

# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "-" * 80)
print("MISSING VALUES")
print("-" * 80)

missing = combined.isnull().sum()

if missing.sum() == 0:
    print("No missing values.")
else:
    print(missing[missing > 0])

# ============================================================
# SAVE PKL
# ============================================================

print("\n" + "=" * 80)
print("SAVING DATASET")
print("=" * 80)

print(f"\nSaving PKL:")
print(OUTPUT_PKL)

combined.to_pickle(
    OUTPUT_PKL,
    protocol=4
)

print("PKL saved successfully.")

# ============================================================
# SAVE PARQUET
# ============================================================

print("\nSaving Parquet:")
print(OUTPUT_PARQUET)

try:
    combined.to_parquet(
        OUTPUT_PARQUET,
        index=False
    )

    print("Parquet saved successfully.")

except ImportError:
    print(
        "\nWARNING: Parquet requires pyarrow or fastparquet."
    )
    print(
        "Install with: pip install pyarrow"
    )

# ============================================================
# FINAL
# ============================================================

elapsed = time.time() - start_time

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)

print(f"\nFinal rows       : {len(combined):,}")
print(f"Final columns    : {len(combined.columns)}")
print(f"Fraud rate       : {fraud_rate:.4f}%")
print(f"Execution time   : {elapsed:.2f} seconds")

print("\nFiles created:")

print(f"  PKL     : {OUTPUT_PKL}")
print(f"  Parquet : {OUTPUT_PARQUET}")

print("\nFinal columns:")
print(combined.columns.tolist())

print("\nTop 5 rows:")
print(combined.head().to_string(index=False))

print("\nBottom 5 rows:")
print(combined.tail().to_string(index=False))