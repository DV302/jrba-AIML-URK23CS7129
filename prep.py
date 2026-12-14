"""Task 1: Load, clean, and explore Malligai Fibernet customer data."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    """Read raw CSV with all values preserved as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Return a cleaned copy of the customer DataFrame using rules R1-R8."""
    df = raw.copy()

    # R1: Strip leading and trailing spaces from every column.
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Title-case plan and area_type.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee text (e.g., "Rs 1,099") to integer.
    # AI-assisted (Gemini), checked by me
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Map churned Yes/No (any case) to 1/0 and drop unknown rows.
    churn_map = {"yes": 1, "no": 0}
    df["churned"] = df["churned"].str.lower().map(churn_map)
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    # R5: Drop duplicate customer_id rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # R6: Keep only whole-number tenure_months >= 1 and convert to int.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    df = df[valid_tenure].copy()
    df["tenure_months"] = tenure[valid_tenure].astype(int)

    # R7: Convert avg_speed_mbps to numeric while leaving missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert count columns to int, restore original column order, reset index.
    for col in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        df[col] = df[col].astype(int)

    return df[list(raw.columns)].reset_index(drop=True)


def churn_rate_by(df, column):
    """Return churn rate (%) per unique value of column, sorted A-Z / ascending."""
    rates = (df.groupby(column)["churned"].mean() * 100).round(1)
    return rates.sort_index()


def _save_eda_chart(clean, output_path):
    """Save side-by-side bar charts of churn rate by payment mode and support calls."""
    by_payment = churn_rate_by(clean, "payment_mode")
    by_calls = churn_rate_by(clean, "support_calls_last_3m")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    bars1 = axes[0].bar(by_payment.index.astype(str), by_payment.values, color="#2b6cb0")
    axes[0].set_title("Churn Rate (%) by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, max(by_payment.values) * 1.2 if len(by_payment) else 100)
    axes[0].bar_label(bars1, fmt="%.1f%%", padding=3)

    bars2 = axes[1].bar(by_calls.index.astype(str), by_calls.values, color="#c05621")
    axes[1].set_title("Churn Rate (%) by Support Calls (Last 3 Months)")
    axes[1].set_xlabel("Support Calls (Last 3 Months)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, max(by_calls.values) * 1.2 if len(by_calls) else 100)
    axes[1].bar_label(bars2, fmt="%.1f%%", padding=3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Run cleaning, save clean CSV and EDA chart, and print summary metrics."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "customers_clean.csv", index=False)
    _save_eda_chart(clean, out_dir / "eda.png")

    churn_pct = clean["churned"].mean() * 100 if len(clean) else 0.0
    missing_speed = int(clean["avg_speed_mbps"].isna().sum())
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_pct:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
