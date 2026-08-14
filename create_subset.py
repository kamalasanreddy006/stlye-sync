import pandas as pd
import os

# ==========================================
# SETTINGS
# ==========================================

TRAIN_FILE = "dataset/train.csv"
VAL_FILE = "dataset/validation.csv"
TEST_FILE = "dataset/test.csv"

OUTPUT_FOLDER = "dataset"

# Number of categories to keep
TOP_CATEGORIES = 20

# Maximum images per category
TRAIN_IMAGES = 800
VAL_IMAGES = 150
TEST_IMAGES = 150

# ==========================================
# Load CSV Files
# ==========================================

print("Loading CSV Files...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Train Images :", len(train_df))
print("Validation Images :", len(val_df))
print("Test Images :", len(test_df))

# ==========================================
# Find Top Categories
# ==========================================

category_counts = train_df["category"].value_counts()

top_categories = category_counts.head(TOP_CATEGORIES).index

print("\nSelected Categories:")
print(top_categories.tolist())

# ==========================================
# Filter Categories
# ==========================================

train_df = train_df[train_df["category"].isin(top_categories)]
val_df = val_df[val_df["category"].isin(top_categories)]
test_df = test_df[test_df["category"].isin(top_categories)]

# ==========================================
# Create Balanced Subset
# ==========================================

def create_subset(df, max_images):

    subset = []

    for cat in sorted(df["category"].unique()):

        temp = df[df["category"] == cat]

        if len(temp) > max_images:
            temp = temp.sample(
                n=max_images,
                random_state=42
            )

        subset.append(temp)

    return pd.concat(subset).reset_index(drop=True)

train_subset = create_subset(train_df, TRAIN_IMAGES)
val_subset = create_subset(val_df, VAL_IMAGES)
test_subset = create_subset(test_df, TEST_IMAGES)

# ==========================================
# Shuffle
# ==========================================

train_subset = train_subset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

val_subset = val_subset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

test_subset = test_subset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ==========================================
# Save
# ==========================================

train_subset.to_csv(
    os.path.join(OUTPUT_FOLDER, "train_subset.csv"),
    index=False
)

val_subset.to_csv(
    os.path.join(OUTPUT_FOLDER, "validation_subset.csv"),
    index=False
)

test_subset.to_csv(
    os.path.join(OUTPUT_FOLDER, "test_subset.csv"),
    index=False
)

print("\n====================================")
print("Balanced Dataset Created")
print("====================================")

print("Training Images :", len(train_subset))
print("Validation Images :", len(val_subset))
print("Testing Images :", len(test_subset))

print("\nCategory Distribution (Train):")
print(train_subset["category"].value_counts())

print("\nFiles Saved:")
print("dataset/train_subset.csv")
print("dataset/validation_subset.csv")
print("dataset/test_subset.csv")