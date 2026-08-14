import streamlit as st
import nibabel as nib
import numpy as np
import os
import tempfile
import time
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import load_model
from matplotlib.colors import ListedColormap


# ============================================================
# CPU-ONLY OPERATION
# ============================================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="3D Glioma Segmentation with U-Net",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

# Model is stored directly in the same folder as app.py
APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    APP_DIR,
    "3D_unet_100_epochs_2_batch_patch_training.keras"
)


# ============================================================
# MODEL PARAMETERS
# ============================================================

PATCH_SIZE = (96, 96, 96)
NUM_CHANNELS = 4
NUM_CLASSES = 4

MODALITIES = ["t1n", "t1c", "t2f", "t2w"]


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_trained_model():

    if not os.path.exists(MODEL_PATH):

        st.error(
            "The trained model could not be found."
        )

        st.write("Expected model location:")

        st.code(MODEL_PATH)

        return None

    try:

        tf.get_logger().setLevel("ERROR")

        model = load_model(
            MODEL_PATH,
            compile=False
        )

        return model

    except Exception as e:

        st.error(
            f"Error loading the trained model: {e}"
        )

        return None


# ============================================================
# NORMALIZE MRI VOLUME
# ============================================================

def normalize_volume(volume):

    volume = volume.astype(np.float32)

    min_value = np.min(volume)
    max_value = np.max(volume)

    if max_value > min_value:

        volume = (
            volume - min_value
        ) / (
            max_value - min_value
        )

    else:

        volume = np.zeros_like(volume)

    return volume.astype(np.float32)


# ============================================================
# SAVE UPLOADED FILE TEMPORARILY
# ============================================================

def save_uploaded_file(uploaded_file):

    suffix = ".nii.gz"

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as tmp:

        tmp.write(
            uploaded_file.getbuffer()
        )

        return tmp.name


# ============================================================
# LOAD UPLOADED NIFTI FILE
# ============================================================

def load_nifti_uploaded_file(uploaded_file):

    tmp_path = save_uploaded_file(
        uploaded_file
    )

    try:

        image = nib.load(tmp_path)

        data = image.get_fdata()

        affine = image.affine.copy()

        header = image.header.copy()

        return (
            data,
            affine,
            header
        )

    finally:

        # Delete temporary file after nibabel
        # has finished loading the data.
        try:

            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        except PermissionError:

            # Windows can occasionally hold the file
            # briefly. The temporary file is not needed
            # for the rest of the application.
            pass


# ============================================================
# PROCESS UPLOADED MRI FILES
# ============================================================

def process_uploaded_files(uploaded_files):

    modalities = {}

    affine = None
    header = None

    for uploaded_file in uploaded_files:

        file_name = uploaded_file.name.lower()

        try:

            data, file_affine, file_header = (
                load_nifti_uploaded_file(
                    uploaded_file
                )
            )

            st.write(
                f"Loaded **{uploaded_file.name}**: "
                f"{data.shape}"
            )

            # Save reference affine/header
            if affine is None:
                affine = file_affine

            if header is None:
                header = file_header

            # Normalize MRI modalities
            if (
                "t1n" in file_name
                or "t1c" in file_name
                or "t2f" in file_name
                or "t2w" in file_name
            ):

                data = normalize_volume(data)

            # Identify modality
            if "t1n" in file_name:

                modalities["t1n"] = data

            elif "t1c" in file_name:

                modalities["t1c"] = data

            elif "t2f" in file_name:

                modalities["t2f"] = data

            elif "t2w" in file_name:

                modalities["t2w"] = data

            elif "seg" in file_name:

                modalities["mask"] = (
                    data.astype(np.int32)
                )

        except Exception as e:

            st.error(
                f"Error processing "
                f"{uploaded_file.name}: {e}"
            )

    return modalities, affine, header


# ============================================================
# CHECK MRI DIMENSIONS
# ============================================================

def check_dimensions(modalities):

    shapes = []

    for modality in MODALITIES:

        if modality in modalities:

            shapes.append(
                modalities[modality].shape
            )

    if len(shapes) == 0:

        return False

    if len(set(shapes)) != 1:

        st.error(
            "The four MRI modalities do not have "
            "the same dimensions."
        )

        for modality in MODALITIES:

            if modality in modalities:

                st.write(
                    f"{modality.upper()}: "
                    f"{modalities[modality].shape}"
                )

        return False

    return True


# ============================================================
# EXTRACT CENTER PATCH
# ============================================================

def extract_center_patch(
    volume,
    patch_size=PATCH_SIZE
):

    start_x = (
        volume.shape[0] - patch_size[0]
    ) // 2

    start_y = (
        volume.shape[1] - patch_size[1]
    ) // 2

    start_z = (
        volume.shape[2] - patch_size[2]
    ) // 2

    patch = volume[
        start_x:start_x + patch_size[0],
        start_y:start_y + patch_size[1],
        start_z:start_z + patch_size[2]
    ]

    return (
        patch,
        start_x,
        start_y,
        start_z
    )


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_input(modalities):

    required = MODALITIES

    missing = [
        modality
        for modality in required
        if modality not in modalities
    ]

    if missing:

        st.error(
            "Missing MRI modality/modalityies: "
            + ", ".join(missing)
        )

        return None

    if not check_dimensions(modalities):

        return None

    original_shape = (
        modalities["t1n"].shape
    )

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
        f"Original MRI shape: {original_shape}"
    )

    st.write(
        f"Combined shape: {combined.shape}"
    )

    # --------------------------------------------------------
    # Extract center patch
    # --------------------------------------------------------

    patch, start_x, start_y, start_z = (
        extract_center_patch(combined)
    )

    st.write(
        f"Patch shape: {patch.shape}"
    )

    # Check patch size
    if patch.shape != (
        PATCH_SIZE[0],
        PATCH_SIZE[1],
        PATCH_SIZE[2],
        NUM_CHANNELS
    ):

        st.error(
            f"Could not extract the required "
            f"{PATCH_SIZE} patch."
        )

        return None

    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    model_input = np.expand_dims(
        patch,
        axis=0
    ).astype(np.float32)

    st.write(
        f"Final model input shape: "
        f"{model_input.shape}"
    )

    return {
        "model_input": model_input,
        "combined": combined,
        "original_shape": original_shape,
        "start_x": start_x,
        "start_y": start_y,
        "start_z": start_z
    }


# ============================================================
# MAKE MODEL PREDICTION
# ============================================================

def make_prediction(
    model,
    model_input
):

    prediction = model.predict(
        model_input,
        verbose=0
    )

    st.write(
        f"Raw prediction shape: "
        f"{prediction.shape}"
    )

    # Convert probabilities to class labels
    predicted_mask = np.argmax(
        prediction,
        axis=-1
    )[0]

    st.write(
        f"Predicted segmentation shape: "
        f"{predicted_mask.shape}"
    )

    predicted_classes = np.unique(
        predicted_mask
    )

    st.write(
        f"Predicted classes: "
        f"{predicted_classes}"
    )

    return predicted_mask


# ============================================================
# PLACE PATCH BACK INTO FULL BRAIN
# ============================================================

def reconstruct_full_prediction(
    predicted_patch,
    original_shape,
    start_x,
    start_y,
    start_z
):

    full_prediction = np.zeros(
        original_shape,
        dtype=np.int32
    )

    full_prediction[
        start_x:start_x + PATCH_SIZE[0],
        start_y:start_y + PATCH_SIZE[1],
        start_z:start_z + PATCH_SIZE[2]
    ] = predicted_patch

    return full_prediction


# ============================================================
# PREPARE GROUND TRUTH
# ============================================================

def prepare_ground_truth(
    ground_truth,
    original_shape
):

    if ground_truth is None:

        return None

    ground_truth = (
        ground_truth.astype(np.int32)
    )

    # BraTS convention:
    # label 4 represents ET.
    # Model uses label 3 for ET.

    ground_truth[
        ground_truth == 4
    ] = 3

    return ground_truth


# ============================================================
# CREATE SEGMENTATION COLORMAP
# ============================================================

def create_segmentation_colormap():

    colors = [
        "black",
        "red",
        "green",
        "blue"
    ]

    return ListedColormap(colors)


# ============================================================
# VISUALIZE RESULTS
# ============================================================

def visualize_results(
    original_data,
    prediction,
    ground_truth=None,
    sample_name=""
):

    # T1c = second channel
    image_data = (
        original_data[:, :, :, 1]
    )

    max_slice = (
        image_data.shape[2] - 1
    )

    slice_numbers = [
        min(50, max_slice),
        min(75, max_slice),
        min(90, max_slice)
    ]

    # Remove duplicate slices
    slice_numbers = list(
        dict.fromkeys(slice_numbers)
    )

    cmap = create_segmentation_colormap()

    has_ground_truth = (
        ground_truth is not None
    )

    number_of_columns = (
        4 if has_ground_truth else 2
    )

    fig, axes = plt.subplots(
        len(slice_numbers),
        number_of_columns,
        figsize=(
            16 if has_ground_truth else 10,
            12
        ),
        squeeze=False
    )

    # --------------------------------------------------------
    # Titles
    # --------------------------------------------------------

    if has_ground_truth:

        titles = [
            "Original Image",
            "Ground Truth",
            "Predicted Mask",
            "Difference Map"
        ]

    else:

        titles = [
            "Original Image",
            "Predicted Mask"
        ]

    for column, title in enumerate(titles):

        axes[0, column].set_title(
            title,
            fontsize=14,
            fontweight="bold"
        )

    # --------------------------------------------------------
    # Plot slices
    # --------------------------------------------------------

    for row, slice_num in enumerate(
        slice_numbers
    ):

        img_slice = (
            image_data[:, :, slice_num]
        )

        pred_slice = (
            prediction[:, :, slice_num]
        )

        img_slice = np.rot90(
            img_slice
        )

        pred_slice = np.rot90(
            pred_slice
        )

        # Normalize contrast
        img_min = img_slice.min()
        img_max = img_slice.max()

        if img_max > img_min:

            img_display = (
                img_slice - img_min
            ) / (
                img_max - img_min
            )

        else:

            img_display = (
                np.zeros_like(img_slice)
            )

        # Gamma correction
        img_display = np.power(
            img_display,
            0.7
        )

        # ----------------------------------------------------
        # Original image
        # ----------------------------------------------------

        axes[row, 0].imshow(
            img_display,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 0].set_ylabel(
            f"Slice {slice_num}",
            fontsize=11,
            fontweight="bold"
        )

        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        # ----------------------------------------------------
        # Ground truth + prediction
        # ----------------------------------------------------

        if has_ground_truth:

            gt_slice = np.rot90(
                ground_truth[:, :, slice_num]
            )

            axes[row, 1].imshow(
                img_display,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            gt_display = axes[row, 1].imshow(
                gt_slice,
                cmap=cmap,
                vmin=0,
                vmax=3,
                alpha=0.6
            )

            axes[row, 1].set_xticks([])
            axes[row, 1].set_yticks([])

            # Prediction
            axes[row, 2].imshow(
                img_display,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            pred_display = axes[row, 2].imshow(
                pred_slice,
                cmap=cmap,
                vmin=0,
                vmax=3,
                alpha=0.6
            )

            axes[row, 2].set_xticks([])
            axes[row, 2].set_yticks([])

            # ------------------------------------------------
            # Difference map
            # ------------------------------------------------

            diff_slice = (
                gt_slice.astype(float)
                - pred_slice.astype(float)
            )

            axes[row, 3].imshow(
                img_display,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[row, 3].imshow(
                diff_slice,
                cmap="RdBu_r",
                vmin=-3,
                vmax=3,
                alpha=0.8
            )

            axes[row, 3].set_xticks([])
            axes[row, 3].set_yticks([])

        else:

            axes[row, 1].imshow(
                img_display,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[row, 1].imshow(
                pred_slice,
                cmap=cmap,
                vmin=0,
                vmax=3,
                alpha=0.6
            )

            axes[row, 1].set_xticks([])
            axes[row, 1].set_yticks([])

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    if has_ground_truth:

        cbar = fig.colorbar(
            gt_display,
            ax=axes[:, 1:3],
            orientation="horizontal",
            fraction=0.05,
            pad=0.08
        )

    else:

        cbar = fig.colorbar(
            axes[0, 1].images[-1],
            ax=axes[:, 1],
            orientation="horizontal",
            fraction=0.05,
            pad=0.08
        )

    cbar.set_ticks(
        [0, 1, 2, 3]
    )

    cbar.set_ticklabels(
        [
            "Background",
            "NETC",
            "SNFH",
            "ET"
        ]
    )

    cbar.set_label(
        "Tumor Regions",
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Figure title
    # --------------------------------------------------------

    if sample_name:

        fig.suptitle(
            "Brain Tumor Segmentation Results\n"
            f"Sample: {sample_name}",
            fontsize=16,
            fontweight="bold"
        )

    else:

        fig.suptitle(
            "Brain Tumor Segmentation Results",
            fontsize=16,
            fontweight="bold"
        )

    plt.tight_layout(
        rect=[
            0,
            0.05,
            1,
            0.93
        ]
    )

    return fig


# ============================================================
# SEGMENTATION STATISTICS
# ============================================================

def calculate_segmentation_statistics(
    prediction
):

    total_voxels = prediction.size

    background = np.sum(
        prediction == 0
    )

    netc = np.sum(
        prediction == 1
    )

    snfh = np.sum(
        prediction == 2
    )

    et = np.sum(
        prediction == 3
    )

    tumor = (
        netc
        + snfh
        + et
    )

    return {
        "Total voxels": total_voxels,
        "Background": background,
        "NETC": netc,
        "SNFH": snfh,
        "ET": et,
        "Total tumor voxels": tumor
    }


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    st.title(
        "3D Glioma Segmentation with U-Net"
    )

    st.write(
        "Upload MRI scans in NIfTI format "
        "for glioma segmentation."
    )

    # --------------------------------------------------------
    # INSTRUCTIONS
    # --------------------------------------------------------

    with st.expander(
        "How to use this app"
    ):

        st.markdown(
            """
            ### Upload your MRI scans

            Upload all four MRI modalities belonging to
            the **same patient**:

            - **T1n** — Native T1
            - **T1c** — Contrast-enhanced T1
            - **T2f** — T2-FLAIR
            - **T2w** — T2-weighted

            Files should be in **NIfTI format**:

            `.nii` or `.nii.gz`

            ### Optional ground truth

            You may also upload the patient's segmentation
            file containing **`seg`** in the filename.

            If a segmentation mask is uploaded, the app will
            display:

            - Ground truth
            - Model prediction
            - Difference map

            ### Prediction

            The trained 3D U-Net uses a:

            **96 × 96 × 96 × 4**

            input patch.

            The application extracts a center patch from the
            uploaded MRI volumes and performs segmentation.

            **Important:** This is a research/demo application
            and should not be used for clinical diagnosis.
            """
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_trained_model()

    if model is None:

        return

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    with st.expander(
        "Model information"
    ):

        st.write(
            f"Model file: "
            f"{os.path.basename(MODEL_PATH)}"
        )

        st.write(
            f"Model input shape: "
            f"{model.input_shape}"
        )

        st.write(
            f"Model output shape: "
            f"{model.output_shape}"
        )

        st.write(
            f"Patch size: "
            f"{PATCH_SIZE}"
        )

        st.write(
            f"Number of classes: "
            f"{NUM_CLASSES}"
        )

    # --------------------------------------------------------
    # FILE UPLOADER
    # --------------------------------------------------------

    st.subheader(
        "Upload MRI scans"
    )

    uploaded_files = st.file_uploader(
        "Upload MRI scans in NIfTI format",
        type=[
            "nii",
            "gz"
        ],
        accept_multiple_files=True,
        help=(
            "Upload T1n, T1c, T2f and T2w "
            "files from the same patient."
        )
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
    # PREDICTION BUTTON
    # --------------------------------------------------------

    if uploaded_files and len(uploaded_files) >= 4:

        st.divider()

        if st.button(
            "🧠 Process and Predict",
            type="primary",
            use_container_width=True
        ):

            # ------------------------------------------------
            # PROCESS FILES
            # ------------------------------------------------

            with st.spinner(
                "Loading and processing MRI scans..."
            ):

                modalities, affine, header = (
                    process_uploaded_files(
                        uploaded_files
                    )
                )

            # ------------------------------------------------
            # CHECK REQUIRED MODALITIES
            # ------------------------------------------------

            missing = [
                modality
                for modality in MODALITIES
                if modality not in modalities
            ]

            if missing:

                st.error(
                    "The following required MRI "
                    "modalities are missing:"
                )

                for modality in missing:

                    st.write(
                        f"• {modality.upper()}"
                    )

                st.info(
                    "Please make sure the filenames "
                    "contain t1n, t1c, t2f and t2w."
                )

                return

            # ------------------------------------------------
            # PREPARE MODEL INPUT
            # ------------------------------------------------

            prepared = prepare_input(
                modalities
            )

            if prepared is None:

                return

            model_input = (
                prepared["model_input"]
            )

            combined = (
                prepared["combined"]
            )

            original_shape = (
                prepared["original_shape"]
            )

            start_x = (
                prepared["start_x"]
            )

            start_y = (
                prepared["start_y"]
            )

            start_z = (
                prepared["start_z"]
            )

            # ------------------------------------------------
            # GROUND TRUTH
            # ------------------------------------------------

            ground_truth = None

            if "mask" in modalities:

                ground_truth = (
                    prepare_ground_truth(
                        modalities["mask"],
                        original_shape
                    )
                )

            # ------------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------------

            st.subheader(
                "Model Prediction"
            )

            with st.spinner(
                "Running model prediction. "
                "This may take some time on CPU..."
            ):

                start_time = time.time()

                predicted_patch = (
                    make_prediction(
                        model,
                        model_input
                    )
                )

                elapsed_time = (
                    time.time() - start_time
                )

            # ------------------------------------------------
            # RECONSTRUCT FULL VOLUME
            # ------------------------------------------------

            prediction = (
                reconstruct_full_prediction(
                    predicted_patch,
                    original_shape,
                    start_x,
                    start_y,
                    start_z
                )
            )

            # ------------------------------------------------
            # SUCCESS MESSAGE
            # ------------------------------------------------

            st.success(
                f"Segmentation completed in "
                f"{elapsed_time:.2f} seconds."
            )

            # ------------------------------------------------
            # PREDICTED CLASSES
            # ------------------------------------------------

            predicted_classes = (
                np.unique(prediction)
            )

            st.write(
                "**Predicted classes:**",
                predicted_classes
            )

            # ------------------------------------------------
            # CLASS INTERPRETATION
            # ------------------------------------------------

            class_names = {
                0: "Background",
                1: "NETC",
                2: "SNFH",
                3: "ET"
            }

            st.subheader(
                "Detected Segmentation Classes"
            )

            for class_id in predicted_classes:

                st.write(
                    f"**Class {class_id}:** "
                    f"{class_names.get(class_id, 'Unknown')}"
                )

            # ------------------------------------------------
            # STATISTICS
            # ------------------------------------------------

            st.subheader(
                "Segmentation Statistics"
            )

            statistics = (
                calculate_segmentation_statistics(
                    prediction
                )
            )

            col1, col2, col3, col4 = (
                st.columns(4)
            )

            with col1:

                st.metric(
                    "NETC voxels",
                    f"{statistics['NETC']:,}"
                )

            with col2:

                st.metric(
                    "SNFH voxels",
                    f"{statistics['SNFH']:,}"
                )

            with col3:

                st.metric(
                    "ET voxels",
                    f"{statistics['ET']:,}"
                )

            with col4:

                st.metric(
                    "Total tumor voxels",
                    f"{statistics['Total tumor voxels']:,}"
                )

            # ------------------------------------------------
            # VISUALIZATION
            # ------------------------------------------------

            st.subheader(
                "Segmentation Results"
            )

            fig = visualize_results(
                combined,
                prediction,
                ground_truth,
                sample_name=(
                    uploaded_files[0].name
                )
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

            # ------------------------------------------------
            # DOWNLOAD PREDICTION
            # ------------------------------------------------

            st.subheader(
                "Download Prediction"
            )

            # Use the original MRI affine when available.
            if affine is None:

                affine = np.eye(4)

            # Create NIfTI completely in memory.
            prediction_img = nib.Nifti1Image(
                prediction.astype(np.int32),
                affine
            )

            # Set data type explicitly.
            prediction_img.set_data_dtype(
                np.int32
            )

            # Save to a temporary file.
            download_path = os.path.join(
                tempfile.gettempdir(),
                "glioma_segmentation.nii.gz"
            )

            nib.save(
                prediction_img,
                download_path
            )

            # Read bytes before presenting
            # the download button.
            with open(
                download_path,
                "rb"
            ) as f:

                prediction_bytes = f.read()

            st.download_button(
                label=(
                    "⬇️ Download Segmentation "
                    "(NIfTI)"
                ),
                data=prediction_bytes,
                file_name=(
                    "glioma_segmentation.nii.gz"
                ),
                mime="application/gzip",
                use_container_width=True
            )

            # Do NOT delete the file immediately here.
            # This avoids the Windows WinError 32 problem.

            # ------------------------------------------------
            # OPTIONAL GROUND TRUTH NOTE
            # ------------------------------------------------

            if ground_truth is not None:

                st.success(
                    "Ground truth segmentation detected. "
                    "The visualization includes the "
                    "ground truth and difference map."
                )

            else:

                st.info(
                    "No ground truth segmentation file "
                    "was uploaded. The displayed result "
                    "is the model prediction only."
                )

    elif uploaded_files and len(uploaded_files) < 4:

        st.warning(
            "Please upload all four MRI modalities: "
            "T1n, T1c, T2f and T2w."
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    main()