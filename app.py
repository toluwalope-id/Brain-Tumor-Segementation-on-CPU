import os

# ============================================================
# CPU ONLY
# ============================================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import streamlit as st
import nibabel as nib
import numpy as np
import tempfile
import time
import gdown
import tensorflow as tf

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from scipy.ndimage import zoom
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="3D Glioma Segmentation with U-Net",
    layout="wide"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

# YOUR NEW GOOGLE DRIVE MODEL
MODEL_ID = "17StfJrpI3p5zyJsRHJqspFSh5ZspvjhH"

MODEL_URL = (
    f"https://drive.google.com/uc?id={MODEL_ID}"
)

MODEL_DIR = "saved_model"

MODEL_FILENAME = (
    "3D_unet_100_epochs_2_batch_patch_training.keras"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    MODEL_FILENAME
)

# Model input used during your training
TARGET_SHAPE = (96, 96, 96, 4)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title(
    "3D Glioma Segmentation with U-Net"
)

st.write(
    "Upload MRI scans in NIfTI format "
    "for glioma segmentation."
)


# ============================================================
# MODEL DOWNLOAD AND LOADING
# ============================================================

@st.cache_resource
def download_and_load_model():

    # --------------------------------------------------------
    # Check whether model already exists
    # --------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        st.info(
            "Downloading trained model from Google Drive. "
            "This may take a few minutes..."
        )

        try:

            downloaded_file = gdown.download(
                MODEL_URL,
                MODEL_PATH,
                quiet=False
            )

            if (
                downloaded_file is None
                or not os.path.exists(MODEL_PATH)
            ):

                raise FileNotFoundError(
                    "The model could not be downloaded."
                )

        except Exception as e:

            st.error(
                "Failed to download the trained model."
            )

            st.code(
                str(e)
            )

            st.warning(
                "Please confirm that the Google Drive "
                "file is shared as 'Anyone with the link' "
                "with Viewer permission."
            )

            return None

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    try:

        tf.get_logger().setLevel("ERROR")

        model = load_model(
            MODEL_PATH,
            compile=False
        )

        return model

    except Exception as e:

        st.error(
            "The model file was downloaded but could "
            "not be loaded."
        )

        st.code(
            str(e)
        )

        return None


# ============================================================
# NORMALIZE MRI VOLUME
# ============================================================

def normalize_volume(img_data):

    original_shape = img_data.shape

    scaler = MinMaxScaler()

    normalized = scaler.fit_transform(
        img_data.reshape(-1, 1)
    )

    normalized = normalized.reshape(
        original_shape
    )

    return normalized.astype(
        np.float32
    )


# ============================================================
# PROCESS UPLOADED FILES
# ============================================================

def process_uploaded_files(
    uploaded_files
):

    modalities = {}

    for uploaded_file in uploaded_files:

        file_name = uploaded_file.name.lower()

        # ----------------------------------------------------
        # Save uploaded file temporarily
        # ----------------------------------------------------

        tmp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".nii.gz"
            ) as tmp_file:

                tmp_file.write(
                    uploaded_file.getbuffer()
                )

                tmp_path = tmp_file.name

            # ------------------------------------------------
            # Load NIfTI
            # ------------------------------------------------

            img = nib.load(
                tmp_path
            )

            img_data = img.get_fdata()

            st.write(
                f"Loaded {uploaded_file.name}: "
                f"{img_data.shape}"
            )

            # ------------------------------------------------
            # Normalize
            # ------------------------------------------------

            img_data = normalize_volume(
                img_data
            )

            # ------------------------------------------------
            # Identify modality
            # ------------------------------------------------

            if "t1n" in file_name:

                modalities["t1n"] = img_data

            elif "t1c" in file_name:

                modalities["t1c"] = img_data

            elif "t2f" in file_name:

                modalities["t2f"] = img_data

            elif "t2w" in file_name:

                modalities["t2w"] = img_data

            elif "seg" in file_name:

                modalities["mask"] = (
                    img_data.astype(
                        np.uint8
                    )
                )

        except Exception as e:

            st.error(
                f"Error processing "
                f"{uploaded_file.name}: {str(e)}"
            )

        finally:

            # ------------------------------------------------
            # Safely delete temporary file
            # ------------------------------------------------

            if (
                tmp_path is not None
                and os.path.exists(tmp_path)
            ):

                try:

                    os.unlink(
                        tmp_path
                    )

                except PermissionError:

                    pass

    return modalities


# ============================================================
# RESIZE VOLUME
# ============================================================

def resize_volume(
    volume,
    target_shape
):

    zoom_factors = (
        target_shape[0] / volume.shape[0],
        target_shape[1] / volume.shape[1],
        target_shape[2] / volume.shape[2]
    )

    resized = zoom(
        volume,
        zoom_factors,
        order=1
    )

    return resized.astype(
        np.float32
    )


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_input(
    modalities
):

    required = [
        "t1n",
        "t1c",
        "t2f",
        "t2w"
    ]

    # --------------------------------------------------------
    # Check missing modalities
    # --------------------------------------------------------

    missing = [
        modality
        for modality in required
        if modality not in modalities
    ]

    if missing:

        st.error(
            "Missing MRI modality: "
            + ", ".join(missing)
        )

        return None, None

    # --------------------------------------------------------
    # Check shapes
    # --------------------------------------------------------

    shapes = [
        modalities[m].shape
        for m in required
    ]

    if len(set(shapes)) != 1:

        st.error(
            "The four MRI modalities do not have "
            "the same dimensions."
        )

        return None, None

    original_shape = shapes[0]

    # --------------------------------------------------------
    # Combine four MRI modalities
    # --------------------------------------------------------

    combined = np.stack(
        [
            modalities["t1n"],
            modalities["t1c"],
            modalities["t2f"],
            modalities["t2w"]
        ],
        axis=-1
    )

    st.write(
        f"Original MRI shape: "
        f"{original_shape}"
    )

    st.write(
        f"Combined shape: "
        f"{combined.shape}"
    )

    # --------------------------------------------------------
    # Resize to model input size
    # --------------------------------------------------------

    resized_channels = []

    for channel in range(4):

        resized_channel = resize_volume(
            combined[:, :, :, channel],
            TARGET_SHAPE[:3]
        )

        resized_channels.append(
            resized_channel
        )

    model_input = np.stack(
        resized_channels,
        axis=-1
    )

    st.write(
        f"Patch shape: "
        f"{model_input.shape}"
    )

    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    model_input = np.expand_dims(
        model_input,
        axis=0
    )

    st.write(
        f"Final model input shape: "
        f"{model_input.shape}"
    )

    return (
        model_input,
        combined
    )


# ============================================================
# MAKE PREDICTION
# ============================================================

def make_prediction(
    model,
    input_data
):

    prediction = model.predict(
        input_data,
        verbose=0
    )

    st.write(
        f"Raw prediction shape: "
        f"{prediction.shape}"
    )

    prediction_argmax = np.argmax(
        prediction,
        axis=4
    )[0]

    st.write(
        f"Predicted segmentation shape: "
        f"{prediction_argmax.shape}"
    )

    st.write(
        "Predicted classes:",
        np.unique(
            prediction_argmax
        )
    )

    return prediction_argmax


# ============================================================
# UPSAMPLE PREDICTION
# ============================================================

def upsample_prediction(
    prediction,
    target_shape
):

    zoom_factors = (
        target_shape[0] / prediction.shape[0],
        target_shape[1] / prediction.shape[1],
        target_shape[2] / prediction.shape[2]
    )

    return zoom(
        prediction,
        zoom_factors,
        order=0
    )


# ============================================================
# VISUALIZE RESULTS
# ============================================================

def visualize_results(
    original_data,
    prediction,
    ground_truth=None
):

    # --------------------------------------------------------
    # T1c is channel 1
    # --------------------------------------------------------

    image_data = (
        original_data[:, :, :, 1]
    )

    max_slice = (
        image_data.shape[2] - 1
    )

    slice_indices = [
        min(50, max_slice),
        min(75, max_slice),
        min(90, max_slice)
    ]

    number_of_columns = (
        3
        if ground_truth is not None
        else 2
    )

    fig, axes = plt.subplots(
        3,
        number_of_columns,
        figsize=(12, 9)
    )

    # Handle case where axes isn't 2D
    axes = np.asarray(axes)

    if axes.ndim == 1:

        axes = axes.reshape(
            3,
            number_of_columns
        )

    for i, slice_idx in enumerate(
        slice_indices
    ):

        # ----------------------------------------------------
        # MRI
        # ----------------------------------------------------

        img_slice = np.rot90(
            image_data[
                :, :,
                slice_idx
            ]
        )

        axes[i, 0].imshow(
            img_slice,
            cmap="gray"
        )

        axes[i, 0].set_title(
            f"Original T1c - Slice {slice_idx}"
        )

        axes[i, 0].axis("off")

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        pred_slice = np.rot90(
            prediction[
                :, :,
                slice_idx
            ]
        )

        axes[i, 1].imshow(
            img_slice,
            cmap="gray"
        )

        axes[i, 1].imshow(
            pred_slice,
            cmap="jet",
            alpha=0.55,
            vmin=0,
            vmax=3
        )

        axes[i, 1].set_title(
            f"Predicted Segmentation - Slice {slice_idx}"
        )

        axes[i, 1].axis("off")

        # ----------------------------------------------------
        # Ground truth
        # ----------------------------------------------------

        if ground_truth is not None:

            gt_slice = np.rot90(
                ground_truth[
                    :, :,
                    slice_idx
                ]
            )

            axes[i, 2].imshow(
                img_slice,
                cmap="gray"
            )

            axes[i, 2].imshow(
                gt_slice,
                cmap="jet",
                alpha=0.55,
                vmin=0,
                vmax=3
            )

            axes[i, 2].set_title(
                f"Ground Truth - Slice {slice_idx}"
            )

            axes[i, 2].axis("off")

    plt.tight_layout()

    return fig


# ============================================================
# DOWNLOAD PREDICTION
# ============================================================

def create_nifti_download(
    prediction
):

    tmp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".nii.gz",
            delete=False
        ) as tmp_file:

            tmp_path = tmp_file.name

        pred_img = nib.Nifti1Image(
            prediction.astype(
                np.int32
            ),
            affine=np.eye(4)
        )

        nib.save(
            pred_img,
            tmp_path
        )

        # Read file into memory
        with open(
            tmp_path,
            "rb"
        ) as f:

            pred_data = f.read()

        return pred_data

    finally:

        if (
            tmp_path is not None
            and os.path.exists(tmp_path)
        ):

            try:

                os.unlink(
                    tmp_path
                )

            except PermissionError:

                pass


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    # --------------------------------------------------------
    # Instructions
    # --------------------------------------------------------

    with st.expander(
        "How to use this app"
    ):

        st.markdown(
            """
            ### How to use this app

            **1. Upload all four MRI modalities:**

            - T1n
            - T1c
            - T2f
            - T2w

            **2. Files must be in NIfTI format:**

            - `.nii`
            - `.nii.gz`

            **3. Optionally upload a segmentation mask**

            A segmentation file should contain `seg`
            in its filename.

            **4. Click "Process and Predict".**

            **5. View the predicted segmentation.**

            **6. Download the predicted segmentation
            as a NIfTI file.**

            ---
            
            **Model:** 3D U-Net

            **Input:** 96 × 96 × 96 × 4

            **MRI modalities:** T1n, T1c, T2f, T2w

            **Execution:** CPU
            """
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = download_and_load_model()

    if model is None:

        st.error(
            "The trained model could not be loaded."
        )

        return

    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    with st.expander(
        "Model information"
    ):

        st.write(
            "Model input shape:",
            model.input_shape
        )

        st.write(
            "Model output shape:",
            model.output_shape
        )

        st.write(
            "Model file:",
            MODEL_FILENAME
        )

        st.write(
            "Execution device: CPU"
        )

    # --------------------------------------------------------
    # Upload MRI files
    # --------------------------------------------------------

    st.subheader(
        "Upload MRI scans"
    )

    uploaded_files = st.file_uploader(
        "Upload MRI scans in NIfTI format",
        type=[
            "nii",
            "nii.gz"
        ],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.write(
            f"**{len(uploaded_files)} file(s) uploaded.**"
        )

        for file in uploaded_files:

            st.write(
                f"• {file.name} "
                f"({file.size / (1024 * 1024):.2f} MB)"
            )

    # --------------------------------------------------------
    # Process
    # --------------------------------------------------------

    if (
        uploaded_files
        and len(uploaded_files) >= 4
    ):

        if st.button(
            "Process and Predict",
            type="primary"
        ):

            # ------------------------------------------------
            # Process files
            # ------------------------------------------------

            with st.spinner(
                "Processing MRI scans..."
            ):

                modalities = (
                    process_uploaded_files(
                        uploaded_files
                    )
                )

            required = [
                "t1n",
                "t1c",
                "t2f",
                "t2w"
            ]

            missing = [
                m
                for m in required
                if m not in modalities
            ]

            if missing:

                st.error(
                    "Missing MRI modality: "
                    + ", ".join(missing)
                )

                return

            # ------------------------------------------------
            # Prepare input
            # ------------------------------------------------

            input_data, original_data = (
                prepare_input(
                    modalities
                )
            )

            if input_data is None:

                return

            # ------------------------------------------------
            # Ground truth if supplied
            # ------------------------------------------------

            ground_truth = (
                modalities.get(
                    "mask",
                    None
                )
            )

            if ground_truth is not None:

                if ground_truth.shape != (
                    original_data.shape[:3]
                ):

                    ground_truth = zoom(
                        ground_truth,
                        (
                            original_data.shape[0]
                            / ground_truth.shape[0],

                            original_data.shape[1]
                            / ground_truth.shape[1],

                            original_data.shape[2]
                            / ground_truth.shape[2]
                        ),
                        order=0
                    )

                # BraTS label conversion
                ground_truth[
                    ground_truth == 4
                ] = 3

                ground_truth = (
                    ground_truth.astype(
                        np.int32
                    )
                )

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            with st.spinner(
                "Running model prediction. "
                "This may take some time on CPU..."
            ):

                start_time = time.time()

                prediction = make_prediction(
                    model,
                    input_data
                )

                # Resize prediction back to
                # original MRI dimensions

                prediction = (
                    upsample_prediction(
                        prediction,
                        original_data.shape[:3]
                    )
                )

                prediction = (
                    prediction.astype(
                        np.int32
                    )
                )

                elapsed_time = (
                    time.time()
                    - start_time
                )

            # ------------------------------------------------
            # Success
            # ------------------------------------------------

            st.success(
                f"Segmentation completed in "
                f"{elapsed_time:.2f} seconds."
            )

            st.write(
                "**Predicted classes:**",
                np.unique(prediction)
            )

            # ------------------------------------------------
            # Visualization
            # ------------------------------------------------

            st.subheader(
                "Segmentation Results"
            )

            fig = visualize_results(
                original_data,
                prediction,
                ground_truth
            )

            st.pyplot(
                fig
            )

            plt.close(
                fig
            )

            # ------------------------------------------------
            # Download
            # ------------------------------------------------

            st.subheader(
                "Download Prediction"
            )

            pred_data = (
                create_nifti_download(
                    prediction
                )
            )

            st.download_button(
                label=(
                    "Download Segmentation "
                    "(NIfTI)"
                ),
                data=pred_data,
                file_name=(
                    "glioma_segmentation.nii.gz"
                ),
                mime=(
                    "application/octet-stream"
                )
            )

    elif (
        uploaded_files
        and len(uploaded_files) < 4
    ):

        st.warning(
            "Please upload all four MRI "
            "modalities: T1n, T1c, T2f and T2w."
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    main()
