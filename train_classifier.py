import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications import EfficientNetB0

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D
)

from tensorflow.keras.models import Model

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


# ============================================================
# RANDOM SEED
# ============================================================

tf.keras.utils.set_random_seed(42)


# ============================================================
# SETTINGS
# ============================================================

DATASET_FOLDER = "dataset"

TRAIN_FILE = "dataset/train_subset_large.csv"
VAL_FILE = "dataset/validation_subset_large.csv"
TEST_FILE = "dataset/test_subset_large.csv"

MODEL_FOLDER = "models"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

STAGE1_EPOCHS = 12

STAGE2_EPOCHS = 25


# ============================================================
# CREATE MODEL FOLDER
# ============================================================

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("EFFICIENTNETB0 FASHION CLASSIFIER")
print("=" * 70)

print("\nDataset:")
print(
    os.path.abspath(DATASET_FOLDER)
)

print("\nExpected image structure:")
print(
    "dataset/img/img/<clothing_folder>/<image>.jpg"
)


# ============================================================
# LOAD CSV FILES
# ============================================================

print("\n")
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

train_df = pd.read_csv(
    TRAIN_FILE
)

val_df = pd.read_csv(
    VAL_FILE
)

test_df = pd.read_csv(
    TEST_FILE
)

print(
    "Training Images   :",
    len(train_df)
)

print(
    "Validation Images :",
    len(val_df)
)

print(
    "Testing Images    :",
    len(test_df)
)


# ============================================================
# CREATE IMAGE PATH
# ============================================================

def create_full_path(relative_path):

    relative_path = str(
        relative_path
    ).replace(
        "\\",
        "/"
    )

    # CSV:
    #
    # img/Shirt/img_00000001.jpg
    #
    # Actual:
    #
    # dataset/img/img/Shirt/img_00000001.jpg

    if relative_path.startswith("img/"):

        relative_path = relative_path[4:]

    full_path = os.path.join(

        DATASET_FOLDER,

        "img",

        "img",

        relative_path

    )

    return os.path.normpath(
        full_path
    )


# ============================================================
# CREATE FULL PATHS
# ============================================================

train_df["filepath"] = (
    train_df["image_path"]
    .apply(create_full_path)
)

val_df["filepath"] = (
    val_df["image_path"]
    .apply(create_full_path)
)

test_df["filepath"] = (
    test_df["image_path"]
    .apply(create_full_path)
)


# ============================================================
# VERIFY IMAGES
# ============================================================

print("\n")
print("=" * 70)
print("VERIFYING IMAGE FILES")
print("=" * 70)

train_df["file_exists"] = (
    train_df["filepath"]
    .apply(os.path.isfile)
)

val_df["file_exists"] = (
    val_df["filepath"]
    .apply(os.path.isfile)
)

test_df["file_exists"] = (
    test_df["filepath"]
    .apply(os.path.isfile)
)

print(
    "Training files found   :",
    train_df["file_exists"].sum(),
    "/",
    len(train_df)
)

print(
    "Validation files found :",
    val_df["file_exists"].sum(),
    "/",
    len(val_df)
)

print(
    "Testing files found    :",
    test_df["file_exists"].sum(),
    "/",
    len(test_df)
)


# ============================================================
# REMOVE MISSING FILES
# ============================================================

train_df = train_df[
    train_df["file_exists"]
].copy()

val_df = val_df[
    val_df["file_exists"]
].copy()

test_df = test_df[
    test_df["file_exists"]
].copy()

train_df.reset_index(
    drop=True,
    inplace=True
)

val_df.reset_index(
    drop=True,
    inplace=True
)

test_df.reset_index(
    drop=True,
    inplace=True
)


# ============================================================
# SAFETY CHECK
# ============================================================

if len(train_df) == 0:

    raise RuntimeError(
        "No training images found."
    )

if len(val_df) == 0:

    raise RuntimeError(
        "No validation images found."
    )

if len(test_df) == 0:

    raise RuntimeError(
        "No testing images found."
    )


# ============================================================
# LABELS
# ============================================================

train_df["category"] = (
    train_df["category"]
    .astype(str)
)

val_df["category"] = (
    val_df["category"]
    .astype(str)
)

test_df["category"] = (
    test_df["category"]
    .astype(str)
)


# ============================================================
# CLASSES
# ============================================================

classes = sorted(
    train_df["category"].unique()
)

num_classes = len(
    classes
)

print("\n")
print("=" * 70)
print("CLASS MAPPING")
print("=" * 70)

for i, category in enumerate(
    classes
):

    print(
        i,
        "->",
        category
    )

print(
    "\nTotal Classes :",
    num_classes
)


# ============================================================
# DATA AUGMENTATION
# ============================================================

print("\n")
print("=" * 70)
print("CREATING DATA GENERATORS")
print("=" * 70)


# EfficientNet in modern tf.keras includes its
# own preprocessing internally, so we don't use
# MobileNetV2 preprocess_input here.

train_generator = ImageDataGenerator(

    rotation_range=15,

    width_shift_range=0.10,

    height_shift_range=0.10,

    zoom_range=0.15,

    shear_range=0.10,

    horizontal_flip=True,

    brightness_range=[0.85, 1.15],

    fill_mode="nearest"
)


validation_generator = ImageDataGenerator()


# ============================================================
# TRAIN GENERATOR
# ============================================================

train_data = (
    train_generator
    .flow_from_dataframe(

        dataframe=train_df,

        x_col="filepath",

        y_col="category",

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        classes=classes,

        shuffle=True,

        validate_filenames=True,

        seed=42
    )
)


# ============================================================
# VALIDATION GENERATOR
# ============================================================

validation_data = (
    validation_generator
    .flow_from_dataframe(

        dataframe=val_df,

        x_col="filepath",

        y_col="category",

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        classes=classes,

        shuffle=False,

        validate_filenames=True
    )
)


# ============================================================
# TEST GENERATOR
# ============================================================

test_data = (
    validation_generator
    .flow_from_dataframe(

        dataframe=test_df,

        x_col="filepath",

        y_col="category",

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        classes=classes,

        shuffle=False,

        validate_filenames=True
    )
)


print("\n")
print("=" * 70)
print("DATA GENERATORS READY")
print("=" * 70)

print(
    "Training batches   :",
    len(train_data)
)

print(
    "Validation batches :",
    len(validation_data)
)

print(
    "Testing batches    :",
    len(test_data)
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

class_weights_array = compute_class_weight(

    class_weight="balanced",

    classes=np.array(classes),

    y=train_df[
        "category"
    ].values

)

class_weights = {

    i: float(
        class_weights_array[i]
    )

    for i in range(
        len(classes)
    )
}


# ============================================================
# BUILD EFFICIENTNETB0
# ============================================================

print("\n")
print("=" * 70)
print("BUILDING EFFICIENTNETB0")
print("=" * 70)


base_model = EfficientNetB0(

    weights="imagenet",

    include_top=False,

    input_shape=(
        224,
        224,
        3
    )
)


# ============================================================
# STAGE 1
# FREEZE BACKBONE
# ============================================================

base_model.trainable = False


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

inputs = Input(
    shape=(
        224,
        224,
        3
    )
)


x = base_model(
    inputs,
    training=False
)


x = GlobalAveragePooling2D()(x)


x = BatchNormalization()(x)


x = Dense(
    512,
    activation="relu"
)(x)


x = Dropout(
    0.5
)(x)


x = Dense(
    256,
    activation="relu"
)(x)


x = Dropout(
    0.3
)(x)


outputs = Dense(
    num_classes,
    activation="softmax"
)(x)


model = Model(
    inputs,
    outputs
)


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# STAGE 1 COMPILE
# ============================================================

model.compile(

    optimizer=Adam(
        learning_rate=1e-4
    ),

    loss=
    "categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


print(
    "\nStage 1 Model Compiled."
)


# ============================================================
# STAGE 1 CALLBACKS
# ============================================================

checkpoint_stage1 = (
    ModelCheckpoint(

        "models/efficientnet_stage1.keras",

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1

    )
)


early_stop_stage1 = (
    EarlyStopping(

        monitor="val_accuracy",

        mode="max",

        patience=5,

        restore_best_weights=True,

        verbose=1

    )
)


reduce_lr_stage1 = (
    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.3,

        patience=2,

        min_lr=1e-6,

        verbose=1

    )
)


# ============================================================
# STAGE 1 TRAINING
# ============================================================

print("\n")
print("=" * 70)
print("STAGE 1 TRAINING")
print("EfficientNetB0 Frozen")
print("=" * 70)


history_stage1 = model.fit(

    train_data,

    validation_data=
    validation_data,

    epochs=
    STAGE1_EPOCHS,

    class_weight=
    class_weights,

    callbacks=[

        checkpoint_stage1,

        early_stop_stage1,

        reduce_lr_stage1

    ],

    verbose=1
)


# ============================================================
# LOAD BEST STAGE 1
# ============================================================

print("\nLoading best Stage 1 model...")


model = tf.keras.models.load_model(

    "models/efficientnet_stage1.keras"

)


# ============================================================
# FIND EFFICIENTNET BACKBONE
# ============================================================

base_model = None


for layer in model.layers:

    if (

        isinstance(
            layer,
            tf.keras.Model
        )

        and

        "efficientnet"
        in
        layer.name.lower()

    ):

        base_model = layer

        break


if base_model is None:

    raise RuntimeError(
        "EfficientNetB0 backbone not found."
    )


# ============================================================
# STAGE 2
# FINE TUNING
# ============================================================

print("\n")
print("=" * 70)
print("STAGE 2 FINE TUNING")
print("=" * 70)


base_model.trainable = True


# EfficientNetB0 has fewer layers than MobileNetV2.
# Fine-tune the last ~50 layers.

for layer in (
    base_model.layers[:-50]
):

    layer.trainable = False


# ============================================================
# FREEZE BATCH NORMALIZATION
# ============================================================

for layer in base_model.layers:

    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):

        layer.trainable = False


# ============================================================
# TRAINABLE LAYER COUNT
# ============================================================

trainable_count = sum(

    1

    for layer in
    base_model.layers

    if layer.trainable

)


print(
    "Trainable EfficientNetB0 layers :",
    trainable_count
)


# ============================================================
# STAGE 2 COMPILE
# ============================================================

model.compile(

    optimizer=Adam(

        learning_rate=5e-6

    ),

    loss=
    "categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


print(
    "\nStage 2 Model Compiled."
)


# ============================================================
# STAGE 2 CALLBACKS
# ============================================================

checkpoint_stage2 = (
    ModelCheckpoint(

        "models/efficientnet_finetuned.keras",

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1

    )
)


early_stop_stage2 = (
    EarlyStopping(

        monitor="val_accuracy",

        mode="max",

        patience=6,

        restore_best_weights=True,

        verbose=1

    )
)


reduce_lr_stage2 = (
    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.3,

        patience=2,

        min_lr=1e-7,

        verbose=1

    )
)


# ============================================================
# STAGE 2 TRAINING
# ============================================================

print("\n")
print("=" * 70)
print("STAGE 2 TRAINING")
print("EfficientNetB0 Fine-Tuning")
print("=" * 70)


history_stage2 = model.fit(

    train_data,

    validation_data=
    validation_data,

    epochs=
    STAGE2_EPOCHS,

    class_weight=
    class_weights,

    callbacks=[

        checkpoint_stage2,

        early_stop_stage2,

        reduce_lr_stage2

    ],

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best fine-tuned model...")


best_model = tf.keras.models.load_model(

    "models/efficientnet_finetuned.keras"

)


# ============================================================
# FINAL TEST
# ============================================================

print("\n")
print("=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


test_loss, test_accuracy = (
    best_model.evaluate(

        test_data,

        verbose=1

    )
)


print("\n")
print("=" * 70)


print(
    "Final Test Accuracy : {:.2f}%".format(

        test_accuracy * 100

    )
)


print(
    "Final Test Loss     : {:.4f}".format(

        test_loss

    )
)


print("=" * 70)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

FINAL_MODEL = (
    "models/efficientnet_fashion.keras"
)


best_model.save(
    FINAL_MODEL
)


print(
    "\nModel Saved Successfully!"
)


print(
    "Location :",
    FINAL_MODEL
)


# ============================================================
# SAVE CLASS MAPPING
# ============================================================

class_mapping = {

    int(i): str(
        classes[i]
    )

    for i in range(
        len(classes)
    )

}


np.save(

    "models/efficientnet_class_mapping.npy",

    class_mapping,

    allow_pickle=True

)


print(
    "\nClass Mapping Saved:"
)


print(
    "models/efficientnet_class_mapping.npy"
)


# ============================================================
# COMBINE HISTORY
# ============================================================

train_accuracy = (

    history_stage1.history[
        "accuracy"
    ]

    +

    history_stage2.history[
        "accuracy"
    ]

)


validation_accuracy = (

    history_stage1.history[
        "val_accuracy"
    ]

    +

    history_stage2.history[
        "val_accuracy"
    ]

)


train_loss = (

    history_stage1.history[
        "loss"
    ]

    +

    history_stage2.history[
        "loss"
    ]

)


validation_loss = (

    history_stage1.history[
        "val_loss"
    ]

    +

    history_stage2.history[
        "val_loss"
    ]

)


# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(

    train_accuracy,

    label="Training Accuracy"

)


plt.plot(

    validation_accuracy,

    label="Validation Accuracy"

)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Accuracy"
)


plt.title(
    "EfficientNetB0 Training Accuracy"
)


plt.legend()


plt.grid(True)


plt.savefig(

    "models/efficientnet_accuracy.png"

)


plt.show()


# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(

    train_loss,

    label="Training Loss"

)


plt.plot(

    validation_loss,

    label="Validation Loss"

)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "EfficientNetB0 Training Loss"
)


plt.legend()


plt.grid(True)


plt.savefig(

    "models/efficientnet_loss.png"

)


plt.show()


# ============================================================
# PREDICTIONS
# ============================================================

print("\n")
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


test_data.reset()


predictions = (
    best_model.predict(

        test_data,

        verbose=1

    )
)


predicted_classes = np.argmax(

    predictions,

    axis=1

)


true_classes = (
    test_data.classes
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    true_classes,

    predicted_classes

)


plt.figure(
    figsize=(12, 10)
)


plt.imshow(

    cm,

    interpolation="nearest"

)


plt.title(
    "EfficientNetB0 Confusion Matrix"
)


plt.colorbar()


plt.xlabel(
    "Predicted Class"
)


plt.ylabel(
    "True Class"
)


plt.tight_layout()


plt.savefig(

    "models/efficientnet_confusion_matrix.png"

)


plt.show()


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


print(

    classification_report(

        true_classes,

        predicted_classes,

        target_names=classes,

        zero_division=0

    )

)


# ============================================================
# VERIFY MODEL
# ============================================================

print("\n")
print("=" * 70)
print("VERIFYING SAVED MODEL")
print("=" * 70)


loaded_model = tf.keras.models.load_model(

    FINAL_MODEL

)


print(
    "\nModel Loaded Successfully!"
)


print(
    "Input Shape :",
    loaded_model.input_shape
)


print(
    "Output Shape:",
    loaded_model.output_shape
)


print("\n")
print("=" * 70)
print("EFFICIENTNETB0 TRAINING COMPLETED!")
print("=" * 70)