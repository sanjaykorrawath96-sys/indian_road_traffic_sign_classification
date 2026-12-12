"""
Indian Traffic Sign Classifier - Streamlit app
Built from Indian_Traffic_Sign_CNN_CRISP_ML_Q.ipynb (phases 5 and 6).

Folder layout:
  app.py
  requirements.txt
  models/
      best_model.keras
      class_names.json
      metadata.json
      labels.csv        (sign names: a class number column and a name column)

Run:  streamlit run app.py
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
LOG_FILE = BASE_DIR / "logs" / "predictions.csv"

st.set_page_config(page_title="Indian Traffic Sign Classifier", page_icon="🚦", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    # Rescaling is inside the saved model; augmentation is inactive at inference
    return keras.models.load_model(MODEL_DIR / "best_model.keras", compile=False)


@st.cache_data
def load_info():
    classes = json.loads((MODEL_DIR / "class_names.json").read_text())
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    labels = {}
    # Use labels.csv, or any other CSV placed in models/
    found = sorted(MODEL_DIR.glob("*.csv"), key=lambda p: p.name != "labels.csv")
    if found:
        table = pd.read_csv(found[0], dtype=str, encoding="utf-8-sig").dropna(how="all")
        cols = {c.lower().replace(" ", "").replace("_", ""): c for c in table.columns}
        id_col = next((cols[k] for k in ("classid", "id", "class", "label") if k in cols),
                      table.columns[0])
        name_col = next((cols[k] for k in ("name", "signname", "classname", "description")
                         if k in cols), table.columns[-1])
        for class_id, name in zip(table[id_col], table[name_col]):
            if pd.notna(class_id) and pd.notna(name):
                labels[class_id.strip()] = name.strip()
    return classes, meta, labels


missing = [f for f in ("best_model.keras", "class_names.json", "metadata.json")
           if not (MODEL_DIR / f).exists()]
if missing:
    st.error(f"Missing in the `models/` folder: {', '.join(missing)}. "
             "Unzip traffic_sign_deploy.zip next to app.py.")
    st.stop()

model = load_model()
class_names, meta, labels = load_info()
img_size = tuple(meta.get("img_size", [128, 128]))


def display_name(class_id):
    return labels.get(str(class_id), f"Class {class_id}")


# ---------------------------------------------------------------- prediction
def predict(image):
    # Same steps as load_image() in the notebook: RGB, bilinear resize, range 0-255
    x = tf.convert_to_tensor(np.array(image), dtype=tf.float32)
    x = tf.image.resize(x, img_size)
    return model.predict(tf.expand_dims(x, 0), verbose=0)[0]


def centre_crop(image, keep):
    w, h = image.size
    cw, ch = max(1, int(w * keep)), max(1, int(h * keep))
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


# ---------------------------------------------------------------- logging
def read_log():
    if not LOG_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(LOG_FILE, dtype={"predicted": str, "true_label": str})


def save_log(frame):
    LOG_FILE.parent.mkdir(exist_ok=True)
    frame.to_csv(LOG_FILE, index=False)


def log_prediction(key, filename, predicted, confidence, uncertain, brightness):
    log = read_log()
    if not log.empty and key in log["id"].values:
        return  # Streamlit reruns the script; log each image once
    row = pd.DataFrame([{
        "id": key,
        "time": datetime.now().isoformat(timespec="seconds"),
        "file": filename,
        "predicted": predicted,
        "confidence": round(confidence, 4),
        "uncertain": uncertain,
        "brightness": round(brightness, 1),
        "true_label": "",
    }])
    save_log(pd.concat([log, row], ignore_index=True))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    st.write(meta.get("model_name", "CNN"))
    st.metric("Test accuracy", f"{meta.get('test_accuracy', 0):.1%}")
    st.caption(f"{len(class_names)} classes, trained {meta.get('trained_at', 'unknown')}")
    threshold = st.slider("Confidence needed to accept", 0.30, 0.95,
                          float(meta.get("confidence_threshold", 0.60)), 0.05)

st.title(meta.get("display_title", "Indian Traffic Sign Classifier"))



tab_predict, tab_monitor = st.tabs(["Identify a sign", "Monitoring"])

# ---------------------------------------------------------------- predict tab
with tab_predict:
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        files = st.file_uploader("Upload sign photos", type=["jpg", "jfif", "svg", "jpeg", "png", "bmp"],
                                 accept_multiple_files=True)
    else:
        shot = st.camera_input("Take a photo of one sign")
        files = [shot] if shot else []

    keep = st.slider("Crop to the centre (lower = zoom in on the sign)", 0.3, 1.0, 1.0, 0.05)

    if not files:
        st.info("Add a photo where one sign fills most of the frame.")

    for file in files or []:
        try:
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        except Exception:
            st.error(f"Could not read {file.name}. Try a JPG or PNG file.")
            continue

        image = centre_crop(image, keep)
        probs = predict(image)
        top = np.argsort(probs)[::-1][:3]
        best, confidence = class_names[top[0]], float(probs[top[0]])
        uncertain = confidence < threshold
        key = hashlib.md5(file.getvalue() + f"{keep}".encode()).hexdigest()
        log_prediction(key, file.name, best, confidence, uncertain,
                       float(np.array(image).mean()))

        left, right = st.columns([1, 2])
        left.image(image, caption=file.name, width=260)
        with right:
            if uncertain:
                st.warning(f"Uncertain. Send to a human reviewer. "
                           f"Best guess: {display_name(best)} ({confidence:.1%})")
            else:
                st.success(f"{display_name(best)} ({confidence:.1%})")
            for i in top:
                st.progress(float(probs[i]),
                            text=f"{display_name(class_names[i])}: {probs[i]:.1%}")

            options = [""] + class_names
            choice = st.selectbox(
                "Correct label (optional)", options, key=f"fb_{key}_{file.name}",
                format_func=lambda c: "Select if you know it" if c == "" else display_name(c))
            if st.button("Save correction", key=f"btn_{key}_{file.name}", disabled=choice == ""):
                log = read_log()
                log["true_label"] = log["true_label"].astype(object)
                log.loc[log["id"] == key, "true_label"] = choice
                save_log(log)
                st.toast("Correction saved")
        st.divider()

# ---------------------------------------------------------------- monitoring tab
with tab_monitor:
    log = read_log()
    if log.empty:
        st.info("No predictions yet. Identify a sign to start the log.")
    else:
        uncertain_rate = log["uncertain"].mean()
        reviewed = log[log["true_label"].fillna("") != ""]

        a, b, c, d = st.columns(4)
        a.metric("Predictions", len(log))
        b.metric("Mean confidence", f"{log['confidence'].mean():.1%}")
        c.metric("Uncertain", f"{uncertain_rate:.1%}")
        d.metric("Accuracy on corrected",
                 f"{(reviewed['predicted'] == reviewed['true_label']).mean():.1%}"
                 if len(reviewed) else "No data")

        # Drift: predicted class mix vs training class mix (total variation distance, 0 to 1)
        train = pd.Series(meta.get("train_class_distribution", {}), dtype=float)
        train = train / train.sum()
        live = log["predicted"].value_counts(normalize=True)
        mix = pd.DataFrame({"training": train, "live": live}).fillna(0)
        drift = 0.5 * (mix["training"] - mix["live"]).abs().sum()

        st.subheader("Drift check")
        if len(log) < 100:
            st.caption(f"{len(log)} of 100 predictions collected before drift alerts start.")
        else:
            st.write(f"Class mix drift score: {drift:.2f}")
            if drift > 0.3 or uncertain_rate > 0.25:
                st.error("Review recent images and consider retraining.")
            else:
                st.success("No retraining trigger.")
        st.bar_chart(mix, stack=False)

        st.subheader("Prediction log")
        st.dataframe(log.drop(columns="id"), hide_index=True)
        st.download_button("Download log", log.to_csv(index=False),
                           "predictions.csv", "text/csv")