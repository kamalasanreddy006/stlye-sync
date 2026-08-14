import os
import pandas as pd

# ==========================================
# Dataset Paths
# ==========================================

IMAGE_FOLDER = "dataset/img"

CATEGORY_FILE = "dataset/list_category_img.txt"

PARTITION_FILE = "dataset/list_eval_partition.txt"

OUTPUT_FOLDER = "dataset"

# ==========================================
# Read Category File
# ==========================================

print("Reading Category File...")

category_df = pd.read_csv(
    CATEGORY_FILE,
    sep=r"\s+",
    skiprows=2,
    names=["image_path", "category"]
)

print(category_df.head())

# ==========================================
# Read Partition File
# ==========================================

print("\nReading Partition File...")

partition_df = pd.read_csv(
    PARTITION_FILE,
    sep=r"\s+",
    skiprows=2,
    names=["image_path", "partition"]
)

print(partition_df.head())

# ==========================================
# Merge
# ==========================================

df = pd.merge(
    category_df,
    partition_df,
    on="image_path"
)

print("\nMerged Dataset")

print(df.head())

print("\nTotal Images :", len(df))

# ==========================================
# Verify Image Exists
# ==========================================

print("\nChecking Images...")

exists = []

for img in df["image_path"]:

    full_path = os.path.join(
        IMAGE_FOLDER,
        img
    )

    exists.append(os.path.exists(full_path))

df["exists"] = exists

df = df[df["exists"]]

print("Images Found :", len(df))

# ==========================================
# Category Count
# ==========================================

print("\nCategory Distribution")

print(
    df["category"].value_counts()
)

# ==========================================
# Remove Small Categories
# ==========================================

counts = df["category"].value_counts()

valid = counts[counts >= 500].index

df = df[df["category"].isin(valid)]

print("\nRemaining Images :", len(df))

print("Remaining Categories :", df["category"].nunique())

# ==========================================
# Split
# ==========================================

train_df = df[
    df["partition"] == "train"
]

val_df = df[
    df["partition"] == "val"
]

test_df = df[
    df["partition"] == "test"
]

print("\nTraining :", len(train_df))

print("Validation :", len(val_df))

print("Testing :", len(test_df))

# ==========================================
# Save CSV
# ==========================================

train_df.to_csv(
    "dataset/train.csv",
    index=False
)

val_df.to_csv(
    "dataset/validation.csv",
    index=False
)

test_df.to_csv(
    "dataset/test.csv",
    index=False
)

print("\nFiles Saved")

print("dataset/train.csv")

print("dataset/validation.csv")

print("dataset/test.csv")