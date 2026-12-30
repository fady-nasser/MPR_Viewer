# MPR Viewer with AI

A desktop **multi-planar reconstruction (MPR) viewer** for volumetric medical images, built with PyQt5. It shows a NIfTI or DICOM volume in synchronised **axial, sagittal, coronal and oblique** views, and includes a TensorFlow/Keras classifier that predicts the anatomical orientation of a file or an individual slice.

<p align="center">
  <img src="assets/IMG-20251021-WA0043.jpg" width="100%" alt="MPR Viewer main window with four views and an AI orientation classification result">
</p>
<p align="center"><em>Main window: control panel (left) and the four linked views. The dialog shows the result of "Classify NIfTI File" (predicted orientation: AXIAL).</em></p>

## Features

| Area | What it does |
|---|---|
| **Views** | Axial, sagittal, coronal and a freely tilted oblique plane. Crosshair lines in each view show the position of the other planes; the oblique plane is drawn in green and can be dragged. |
| **Oblique plane** | Tilt X (pitch) and Tilt Y (yaw) sliders; a second oblique mode shows a surface-boundary view. |
| **Input** | NIfTI (`.nii`, `.nii.gz`) directly; DICOM folders are converted to NIfTI with `dicom2nifti`. |
| **Navigation** | Per-view slice slider, step buttons and cine playback; global play/step controls and adjustable playback speed (FPS); zoom in/out/reset. |
| **Display** | Per-view brightness and contrast, reset, and a colormap selector (gray, viridis, plasma, inferno, magma, cividis, jet, hot, cool, bone, ...). |
| **Measurement** | Two-point distance measurement in a view, with clear. |
| **ROI** | Select a slice range, apply it as a region of interest, export it as a new NIfTI file, or reset to the original volume. |
| **Masks** | Load a NIfTI mask and display its outline or surface boundary; the outline colour can be changed. |
| **AI classifier** | *Classify NIfTI File* predicts the orientation of the whole volume (axial / coronal / sagittal) from its middle slice. *Predict Slice* in each view classifies the displayed slice. A different `.h5` model can be loaded with *Change AI Model*. |

## Screenshots

<p align="center">
  <img src="assets/IMG-20251021-WA0042.jpg" width="100%" alt="MPR Viewer with colormap menu, brightness and contrast controls, and measurement tool">
</p>
<p align="center"><em>Colormap selection, brightness/contrast controls, measurement tools and ROI buttons.</em></p>

<p align="center">
  <img src="assets/IMG-20251021-WA0044.jpg" width="100%" alt="MPR Viewer showing a per-slice AI prediction result">
</p>
<p align="center"><em>Per-slice AI prediction ("Predict Slice") on the axial view.</em></p>

## Architecture

```mermaid
flowchart LR
    A["NIfTI file"] --> V
    B["DICOM folder"] -->|"dicom2nifti"| A
    V["MPRViewer (PyQt5)<br/>volume + slice state"] --> C["ImageCanvas x4<br/>axial / sagittal / coronal / oblique"]
    V --> T["Tools<br/>brightness, zoom, measurement, ROI, mask outline"]
    V --> M["Keras orientation classifier (.h5)<br/>file-level and slice-level"]
```

All code is in `main.py`: `ImageCanvas` renders one view and handles mouse interaction (crosshair dragging, oblique-line dragging, measurement, wheel scrolling); `MPRViewer` is the main window that owns the volume, slice indices, oblique angles, playback timer and the AI model.

## Installation

```bash
git clone https://github.com/fady-nasser/MPR_Viewer.git
cd MPR_Viewer
pip install PyQt5 numpy nibabel dicom2nifti pydicom scikit-image scipy tensorflow matplotlib
python main.py
```

## Usage

1. Click **Load NIfTI** (or **Load DICOM (.dcm)** and choose a folder of `.dcm` files, which are converted automatically).
2. Scroll or use the sliders in each view; drag the crosshair lines to move between planes; adjust the oblique plane with the Tilt X / Tilt Y sliders.
3. Use the brightness, contrast, zoom and colormap controls as needed; enable **Measurement** to measure distances.
4. Select a slice range and use **Apply ROI** / **Export ROI** to crop and save a sub-volume; **Reset to Original** restores the full volume.
5. Use **Classify NIfTI File** or a view's **Predict Slice** button to run the orientation classifier.

## Known limitations

- **Model weights are not included.** The classifier expects a Keras `.h5` file (`nifti_orientation_classifier_full_model.h5`) which is not in this repository, so the AI features need your own model file (select it with *Change AI Model*).
- **Local paths are hard-coded.** `main.py` sets the default model path and the temporary-file folder (`self.model_path`, `self.temp_save_path`, and the DICOM output folder) to directories on the original developer's `D:` drive. Edit these to valid local paths before running the AI or DICOM features.
- Research and educational use only; not for clinical use (see also the license below).

## Authors

Developed at the Faculty of Engineering, Cairo University, by:

- Fady Nasser
- Seifeldin Amr
- Joyce Wael
- Islam Elrefaey

## License

Released under the [MIT License](LICENSE).
