import os
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # or 'Agg' if no GUI required


# --- File Paths ---
dataset_dir = r"C:\my_library\homework1\task1dataset"
train_path = os.path.join(dataset_dir, "train.parquet")
validation_path = os.path.join(dataset_dir, "validation.parquet")


def load_data(path, name="Dataset"):
    try:
        df = pd.read_parquet(path)
        print(f"{name} loaded: {df.shape[0]} records, {df.shape[1]} columns")
        return df
    except Exception as e:
        print(f"Failed to load {name}: {e}")
        return pd.DataFrame()


def basic_info(df, name="Dataset"):
    print(f"\n{name} Columns & Types:")
    print(df.dtypes)

    print(f"\nMissing values per column ({name}):")
    print(df.isnull().sum())

    print(f"\nDuplicate records in {name}: {df.duplicated().sum()}")


def text_length_stats(df, columns, name="Dataset"):
    for col in columns:
        if col in df.columns:
            lengths = df[col].astype(str).map(len)
            print(f"\nText length stats for '{col}' in {name}:")
            print(lengths.describe())



def sample_records(df, columns, n=5, name="Dataset"):
    print(f"\nSample {n} records from {name}:")
    print(df[columns].head(n))


# --- Load datasets ---
train_df = load_data(train_path, "Train set")
validation_df = load_data(validation_path, "Validation set")

# --- Dataset summary ---
print(f"\nTotal records (Train + Validation): {len(train_df) + len(validation_df)}")

# --- Basic EDA on Train ---
if not train_df.empty:
    basic_info(train_df, "Train set")
    text_length_stats(train_df, ['Symptoms', 'Treatments'], "Train set")
    sample_records(train_df, ['Code', 'Name', 'Symptoms', 'Treatments'], 5, "Train set")
else:
    print("Train set is empty, skipping EDA.")

# --- Basic EDA on Validation ---
if not validation_df.empty:
    basic_info(validation_df, "Validation set")
    text_length_stats(validation_df, ['Symptoms', 'Treatments'], "Validation set")
    sample_records(validation_df, ['Code', 'Name', 'Symptoms', 'Treatments'], 5, "Validation set")
else:
    print("Validation set is empty, skipping EDA.")
