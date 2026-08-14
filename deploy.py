import os
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
from scipy.ndimage import zoom
from tensorflow.keras.models import load_model


# ============================================================
# SETTINGS
# ============================================================

# Folder containing the four MRI modalities for ONE patient
PATIENT_FOLDER = r"C:\Desktop\BT Segmentation\BraTS-Africa\51_OtherNeoplasms\BraTS-SSA-00009-000"

# Trained model
MODEL_PATH = r"C:\Desktop\BT Segmentation\saved_model\3D_unet_100_epochs_2_batch_patch_training.keras"

# Where the predicted segmentation will be saved
OUTPUT_FOLDER = r"C:\Desktop\BT Segmentation\segmentation_results"

# Model input size confirmed from your saved model
PATCH_SIZE = (96, 96, 96)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading trained model...")

model = load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")
print("Expected input shape:", model.input_shape)
print("Expected output shape:", model.output_shape)


# ============================================================
# FIND THE FOUR MRI MODALITIES
# ============================================================

def find_modality_files(folder):

    files = os.listdir(folder)

    modality_files = {
        "t1n": None,
        "t1c": None,
        "t2f": None,
        "t2w": None
    }

    for file_name in files:

        lower_name = file_name.lower()

        if "t1n" in lower_name and lower_name.endswith(".nii.gz"):
            modality_files["t1n"] = os.path.join(folder, file_name)

        elif "t1c" in lower_name and lower_name.endswith(".nii.gz"):
            modality_files["t1c"] = os.path.join(folder, file_name)

        elif "t2f" in lower_name and lower_name.endswith(".nii.gz"):
            modality_files["t2f"] = os.path.join(folder, file_name)

        elif "t2w" in lower_name and lower_name.endswith(".nii.gz"):
            modality_files["t2w"] = os.path.join(folder, file_name)

    return modality_files


# ============================================================
# LOAD AND NORMALIZE ONE MRI MODALITY
# ============================================================

def load_and_normalize_nifti(file_path):

    print(f"Loading: {os.path.basename(file_path)}")

    image = nib.load(file_path)

    image_data = image.get_fdata().astype(np.float32)

    # Normalize using the same MinMaxScaler approach
    # used in the deployment code from your uploaded material.
    scaler = MinMaxScaler()

    image_data = scaler.fit_transform(
        image_data.reshape(-1, image_data.shape[-1])
    ).reshape(image_data.shape)

    return image_data, image.affine


# ============================================================
# EXTRACT CENTER PATCH
# ============================================================

def extract_center_patch(volume, patch_size):

    start_x = max((volume.shape[0] - patch_size[0]) // 2, 0)
    start_y = max((volume.shape[1] - patch_size[1]) // 2, 0)
    start_z = max((volume.shape[2] - patch_size[2]) // 2, 0)

    end_x = start_x + patch_size[0]
    end_y = start_y + patch_size[1]
    end_z = start_z + patch_size[2]

    patch = volume[
        start_x:end_x,
        start_y:end_y,
        start_z:end_z
    ]

    return patch


# ============================================================
# PREPARE FOUR-CHANNEL MODEL INPUT
# ============================================================

def prepare_input(modality_files):

    required_modalities = ["t1n", "t1c", "t2f", "t2w"]

    for modality in required_modalities:

        if modality_files[modality] is None:

            raise FileNotFoundError(
                f"Could not find the {modality} NIfTI file."
            )

    print("\nLoading MRI modalities...")

    t1n, affine = load_and_normalize_nifti(
        modality_files["t1n"]
    )

    t1c, _ = load_and_normalize_nifti(
        modality_files["t1c"]
    )

    t2f, _ = load_and_normalize_nifti(
        modality_files["t2f"]
    )

    t2w, _ = load_and_normalize_nifti(
        modality_files["t2w"]
    )

    # Check that all modalities have the same dimensions
    if not (
        t1n.shape == t1c.shape == t2f.shape == t2w.shape
    ):

        raise ValueError(
            "The four MRI modalities do not have matching shapes.\n"
            f"T1n: {t1n.shape}\n"
            f"T1c: {t1c.shape}\n"
            f"T2f: {t2f.shape}\n"
            f"T2w: {t2w.shape}"
        )

    print("Original MRI shape:", t1n.shape)

    # --------------------------------------------------------
    # Combine modalities in the same order used in your
    # uploaded deployment code:
    #
    # Channel 0 = T1n
    # Channel 1 = T1c
    # Channel 2 = T2f
    # Channel 3 = T2w
    # --------------------------------------------------------

    combined = np.stack(
        [
            t1n,
            t1c,
            t2f,
            t2w
        ],
        axis=-1
    )

    print("Combined shape:", combined.shape)

    # --------------------------------------------------------
    # Extract a center 96 x 96 x 96 patch.
    # This matches the confirmed input size of your saved model.
    # --------------------------------------------------------

    image_patch = extract_center_patch(
        combined,
        PATCH_SIZE
    )

    print("Patch shape:", image_patch.shape)

    # Check that the patch is exactly what the model requires
    expected_shape = (96, 96, 96, 4)

    if image_patch.shape != expected_shape:

        raise ValueError(
            f"Prepared image has shape {image_patch.shape}, "
            f"but the model requires {expected_shape}."
        )

    # Add batch dimension
    input_image = np.expand_dims(
        image_patch,
        axis=0
    )

    print("Final model input shape:", input_image.shape)

    return input_image, affine


# ============================================================
# RUN SEGMENTATION
# ============================================================

def run_segmentation():

    print("\nSearching for MRI modalities...")

    modality_files = find_modality_files(
        PATIENT_FOLDER
    )

    print("\nFiles found:")

    for modality, file_path in modality_files.items():

        if file_path is not None:
            print(
                f"{modality.upper()}: "
                f"{os.path.basename(file_path)}"
            )
        else:
            print(
                f"{modality.upper()}: NOT FOUND"
            )

    # Prepare model input
    input_image, affine = prepare_input(
        modality_files
    )

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    print("\nRunning model prediction...")
    print("This may take some time because TensorFlow is running on CPU.")

    prediction = model.predict(
        input_image,
        verbose=1
    )

    print("Raw prediction shape:", prediction.shape)

    # Convert four-class probability output to class labels
    prediction_argmax = np.argmax(
        prediction,
        axis=-1
    )[0]

    print(
        "Predicted segmentation shape:",
        prediction_argmax.shape
    )

    print(
        "Predicted classes:",
        np.unique(prediction_argmax)
    )

    # Convert to integer type
    prediction_argmax = prediction_argmax.astype(
        np.int32
    )

    # --------------------------------------------------------
    # SAVE SEGMENTATION
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_FOLDER,
        exist_ok=True
    )

    output_file = os.path.join(
        OUTPUT_FOLDER,
        "BraTS-SSA-00009-000-segmentation.nii.gz"
    )

    # Save using the affine matrix from the T1n image
    segmentation_image = nib.Nifti1Image(
        prediction_argmax,
        affine
    )

    nib.save(
        segmentation_image,
        output_file
    )

    print("\n========================================")
    print("SEGMENTATION COMPLETED SUCCESSFULLY")
    print("========================================")
    print(f"Saved to:")
    print(output_file)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_segmentation()