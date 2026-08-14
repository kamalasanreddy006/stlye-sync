import os
import pandas as pd

# ==========================================
# Load CSV
# ==========================================

df = pd.read_csv("dataset/train_subset.csv")

image_path = df.iloc[0]["image_path"]

filename = os.path.basename(image_path)

folder_name = image_path.split("/")[1]

print("=" * 60)
print("CSV INFORMATION")
print("=" * 60)

print("CSV path   :", image_path)
print("Folder     :", folder_name)
print("Filename   :", filename)

# ==========================================
# Search entire dataset/img folder
# ==========================================

SEARCH_FOLDER = r"dataset\img"

print("\nSearching for:")
print(filename)

found = []

for root, dirs, files in os.walk(SEARCH_FOLDER):

    if filename in files:

        full_path = os.path.join(
            root,
            filename
        )

        found.append(full_path)

# ==========================================
# Result
# ==========================================

print("\n" + "=" * 60)
print("SEARCH RESULT")
print("=" * 60)

if found:

    print("FOUND!")

    for path in found:
        print(path)

else:

    print("IMAGE NOT FOUND")
    print("\nThe CSV references an image that is not present.")