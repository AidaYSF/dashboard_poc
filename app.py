import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
from tensorflow.keras.models import load_model
import plotly.express as px
import json

# ---------------------------------------------------------
# CONFIGURATION DU DASHBOARD
# ---------------------------------------------------------
st.set_page_config(page_title="POC Vision – Classification d'images", layout="wide")

# ---------------------------------------------------------
# ACCESSIBILITÉ WCAG (contraste, lisibilité, taille de police)
# ---------------------------------------------------------

st.markdown("""
    <style>
        body {
            font-size: 18px;
            color: #000000;
        }
        h1, h2, h3, h4 {
            color: #000000;
        }
        .stPlotlyChart {
            background-color: #FFFFFF !important;
        }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# TITRE DU DASHBOARD 
# --------------------------------------------------------

st.title("Dashboard – Preuve de concept")
st.write("Comparaison MobileNetV2 (avec augmentation) vs EfficientNetV2‑B0 (avec augmentation)")

# ---------------------------------------------------------
# CHARGEMENT DU DATASET POUR L’EDA
# ---------------------------------------------------------
DATA_DIR = "data/"

rows = []
for cls in os.listdir(DATA_DIR):
    cls_dir = os.path.join(DATA_DIR, cls)
    if os.path.isdir(cls_dir):
        for img in os.listdir(cls_dir):
            rows.append({"class": cls, "path": os.path.join(cls_dir, img)})

df = pd.DataFrame(rows)

# ---------------------------------------------------------
# ONGLET PRINCIPAUX
# ---------------------------------------------------------
tab_eda, tab_pred, tab_compare = st.tabs([
    "Analyse exploratoire",
    "Prédictions",
    "Comparaison des modèles"
])

# =========================================================
# 🟦 ONGLET 1 : ANALYSE EXPLORATOIRE
# =========================================================
with tab_eda:
    st.subheader("Répartition des images par classe")

    class_counts = df["class"].value_counts().reset_index()
    class_counts.columns = ["class", "count"]

    fig_counts = px.bar(
        class_counts,
        x="class",
        y="count",
        labels={"class": "Classe", "count": "Nombre d'images"},
        title="Nombre d’images par classe",
        color="class",
        color_discrete_sequence=px.colors.qualitative.Safe
    )

    st.plotly_chart(fig_counts, use_container_width=True)

    # --- Exemples d’images ---
    st.subheader("Exemples d’images du dataset")
    sample = df.sample(9)
    cols = st.columns(3)

    for i, row in sample.iterrows():
        with cols[i % 3]:
            st.image(Image.open(row["path"]), caption=row["class"])

    # --- Transformation d’image ---
    st.subheader("Exemple de transformation (redimensionnement)")
    img_path = df.sample(1)["path"].iloc[0]
    img = Image.open(img_path)
    img_resized = img.resize((224, 224))

    st.image([img, img_resized], caption=["Originale", "Redimensionnée"])


# =========================================================
# 🟩 ONGLET 2 : PRÉDICTIONS
# =========================================================
with tab_pred:
    st.header("Prédiction d'image")

    # --- Choix du modèle ---
    model_choice = st.selectbox(
        "Choisissez un modèle",
        [
            "MobileNetV2 (avec augmentation)",
            "EfficientNetV2‑B0 (avec augmentation)"
        ]
    )

    # --- Chargement du modèle ---
    @st.cache_resource
    def load_selected_model(name):
        if name == "MobileNetV2 (avec augmentation)":
            return load_model("models/mobilenetv2_with_augmentation_Ep10.keras")
        else:
            return load_model("models/efficientnetv2b0_with_augmentation_Ep_10.keras")

    model = load_selected_model(model_choice)

    # --- Upload ou sélection d’image ---
    uploaded = st.file_uploader("Uploader une image", type=["jpg", "png"])

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Image uploadée")
    else:
        img_path = st.selectbox("Ou choisir une image du dataset", df["path"].tolist())
        img = Image.open(img_path)
        st.image(img, caption="Image du dataset")

    # --- Prédiction ---
    from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

    if st.button("Lancer la prédiction"):
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array)
        pred_class = df["class"].unique()[np.argmax(pred)]

        st.success(f"Classe prédite : {pred_class}")


# =========================================================
# 🟧 ONGLET 3 : COMPARAISON DES MODÈLES
# =========================================================
with tab_compare:
    st.header("Comparaison des modèles")

    # --- Charger les métriques ---
    st.subheader("Tableau récapitulatif des performances")
    results = pd.read_csv("results.csv")
    st.dataframe(results)

    # --- Charger les historiques ---
    st.subheader("Courbes d'apprentissage")

    def load_history(path):
        with open(path, "r") as f:
            return json.load(f)

    hist_mobilenet = load_history("history_mobilenet_with_aug.json")
    hist_effnet_with_aug = load_history("history_effnet_with_aug.json")

    # --- Courbes d'accuracy ---
    epochs = list(range(len(hist_mobilenet["accuracy"])))

    fig_acc = px.line(
        x=epochs,
        y=[
            hist_mobilenet["accuracy"],
            hist_effnet_with_aug["accuracy"]
        ],
        labels={"x": "Époques", "value": "Accuracy"},
        title="Courbes d'accuracy",
    )
    fig_acc.data[0].name = "MobileNetV2 (with aug)"
    fig_acc.data[1].name = "EffNetV2B0 (with aug)"

    st.plotly_chart(fig_acc, use_container_width=True)

    # --- Courbes de loss ---
    fig_loss = px.line(
        x=epochs,
        y=[
            hist_mobilenet["loss"],
            hist_effnet_with_aug["loss"]
        ],
        labels={"x": "Époques", "value": "Loss"},
        title="Courbes de loss",
    )
    fig_loss.data[0].name = "MobileNetV2 (with aug)"
    fig_loss.data[1].name = "EffNetV2B0 (with aug)"

    st.plotly_chart(fig_loss, use_container_width=True)
