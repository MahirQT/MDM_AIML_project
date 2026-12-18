# AIRWATCH — Dataset-Backed Helicopter Recognition Simulator

AIRWATCH is an educational, non-operational simulation. Radar tracks move in a 2D canvas; each track is linked to an actual image from your uploaded dataset ZIP; the Python backend runs your uploaded Keras model on that image and displays the classification.

It does not determine real-world allegiance, select targets, control weapons or perform engagement. An optional second model can show only neutral dataset-defined region labels.

## Requirements
- Python 3.10 or 3.11 recommended
- Your helicopter dataset ZIP
- `helicopter_model_classifier.keras`
- Optional `helicopter_region_classifier.keras`

## Run on Ubuntu / Linux
```bash
cd AIRWATCH
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

## Run on Windows PowerShell
```powershell
cd AIRWATCH
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --reload
```
Open http://127.0.0.1:8000, then use **SETUP & MODEL STATUS** to upload the ZIP and `.keras` files.

## Dataset ZIP layout
The format used by the earlier Colab notebook is supported:
```text
dataset.zip
├── model/
│   ├── Apache/
│   ├── Black_Hawk/
│   └── ...
└── region/                 # optional
    ├── Region_A/
    └── Region_B/
```
A root-level class-folder ZIP is also supported for the main model. Each class folder must contain image files (JPG/JPEG/PNG/BMP/WEBP).

## Model preprocessing and label order
The earlier notebook placed `mobilenet_v2.preprocess_input()` inside the Keras model. AIRWATCH reads the model input dimensions, resizes the image, converts it to RGB and supplies float pixels in the original 0–255 range. It does not apply MobileNetV2 preprocessing a second time. If your `.keras` model has a different preprocessing pipeline, update `classify()` in `app.py` to match training exactly.

The folder class order must match the order used at training time. The previous notebook used alphabetically sorted class directories from `image_dataset_from_directory`; preserve those same class names and order. The model score shown by AIRWATCH is not a calibrated probability of correctness.

## Flow
1. Upload the dataset ZIP; backend safely extracts it and indexes images.
2. Upload the helicopter Keras model; backend loads it.
3. Generate the scenario; each simulated track is assigned one real dataset image.
4. JavaScript animates radar motion and the sweep beam.
5. When the sweep reaches a track within the simulated range, FastAPI retrieves that track's associated dataset image and runs Keras inference.
6. The dashboard shows the predicted model class, class scores, latency and review status.

The radar positions and camera direction are simulated. The camera panel shows the linked dataset image, not a live camera feed. Ground-truth folder labels remain server-side and are not sent into the prediction function.

## Notes
- TensorFlow is large and may take time to install.
- A model output dimension mismatch usually means the dataset class folders/order do not match the model's training labels.
- A low score is shown as `REVIEW REQUIRED`.
- For academic demonstration only; no operational use.


## Supplied Keras model compatibility

This package includes `models/helicopter_model_classifier.keras`, adapted from
the supplied Keras 3.13.2 archive for environments running Keras 3.11.3.
Only `Dense.quantization_config: null` was removed from `config.json`;
`model.weights.h5` is byte-for-byte unchanged. The loader also attempts this
narrow config-only fallback automatically for newly uploaded `.keras` files.
Upload your dataset ZIP in the Setup panel. The class order must match the
training-time label order.
