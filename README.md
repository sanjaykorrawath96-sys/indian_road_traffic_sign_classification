# Indian Traffic Sign Classifier

A Streamlit app that identifies Indian traffic signs using a MobileNetV2 CNN (58 classes).

## Dataset
https://www.kaggle.com/datasets/dataclusterlabs/indian-signboard-image-dataset

## Features
- Upload JPG, PNG or BMP photos, or use the camera
- Shows sign names from `models/labels.csv`
- Top 3 predictions with confidence
- Low-confidence results are flagged for human review
- Prediction log, corrections and drift check

## Project structure
```
app.py
requirements.txt
README.md
models/
    best_model.keras
    class_names.json
    metadata.json
    labels.csv        (sign names for each class number)
```
The model files come from `traffic_sign_deploy.zip`, created by the training notebook. `labels.csv` comes from the original dataset.
SVG images are not supported.

## Run locally
Requires Python 3.10 to 3.13.
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload the project (including `models/`) to a GitHub repository.
2. At share.streamlit.io, create an app from the repository with `app.py` as the main file.
3. In the advanced settings, choose Python 3.12.

## Model performance
| Measure | Result |
|---|---|
| Test accuracy | 87.8% |
| Weakest class recall (class 37) | 17% |
| Accuracy on noisy images | 39.4% |

## Limitations
The model failed the weakest-class and robustness quality checks. Use it for demonstration only,
not for driving or road-safety decisions. Logs saved on Streamlit Community Cloud are not permanent.
