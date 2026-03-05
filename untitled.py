import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
from tensorflow.keras.models import load_model
import plotly.express as px
import plotly.graph_objects as go
import json

# ---------------------------------------------------------
# CONFIGURATION DU DASHBOARD
# ---------------------------------------------------------
st.set_page_config(
    page_title="POC Vision – Dashboard IA",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# STYLE PREMIUM GLOBAL (TOUS ONGLET)
# ---------------------------------------------------------
st.markdown("""
    <style>
        body {
            background-color: #F5F6FA !important;
            color: #1A1A1A !important;
            font-size: 18px !important;
        }
        h1, h2, h3, h4 {
            color: #111111 !important;
            font-weight: 700 !important;
        }
        .stButton>button {
            background-color: #2D6CDF !important;
            color: white !important;
            border-radius: 8px !important;
            padding: 10px 22px !important;
            font-size: 18px !important;
            border: none !important;
            transition: 0.2s;
        }
        .stButton>button:hover {
            background-color: #1E4EB8 !important;
        }
        .card {
            background: white;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #E0E0E0;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
        }
        .image-card {
            padding: 10px;
            border-radius: 12px;
            background-color: white;
            border: 1px solid #E0E0E0;
            text-align: center;
            box-shadow: 0px 2px 6px rgba(0,0,0,0.05);
        }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# TITRE DU DASHBOARD 
# --------------------------------------------------------
st.markdown("""
    <div style="
        background: white;
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #E0E0E0;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
        margin-bottom: 25px;
    ">
        <h1 style="margin: 0;">📊 Dashboard Vision IA – Classification d'images</h1>
        <p style="margin: 0; font-size: 18px; opacity: 0.8;">
            Analyse du dataset, prédictions et comparaison des modèles CNN.
        </p>
    </div>
""", unsafe_allow_html=True)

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
    "🔍 Analyse exploratoire",
    "🧠 Prédictions",
    "📈 Comparaison des modèles"
])

# =========================================================
# 🟦 ONGLET 1 : ANALYSE EXPLORATOIRE (VERSION PREMIUM)
# =========================================================
with tab_eda:

    st.subheader("📌 Statistiques globales")

    total_images = len(df)
    num_classes = df["class"].nunique()

    colA, colB, colC = st.columns(3)

    colA.markdown(f"<div class='card'><h3>📁 Images</h3><p style='font-size:28px;font-weight:bold;'>{total_images}</p></div>", unsafe_allow_html=True)
    colB.markdown(f"<div class='card'><h3>🗂️ Classes</h3><p style='font-size:28px;font-weight:bold;'>{num_classes}</p></div>", unsafe_allow_html=True)
    colC.markdown(f"<div class='card'><h3>📊 Moyenne / Classe</h3><p style='font-size:28px;font-weight:bold;'>{round(total_images/num_classes,2)}</p></div>", unsafe_allow_html=True)

    st.markdown("---")

    # -----------------------------
    # DISTRIBUTION PAR CLASSE
    # -----------------------------
    st.subheader("📊 Distribution des images par classe")

    class_counts = df["class"].value_counts().reset_index()
    class_counts.columns = ["Classe", "Nombre"]

    fig_bar = px.bar(
        class_counts,
        x="Classe",
        y="Nombre",
        text="Nombre",
        color="Classe",
        color_discrete_sequence=px.colors.qualitative.Vivid,
        title="Nombre d’images par classe",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(font=dict(size=16), plot_bgcolor="white")

    st.plotly_chart(fig_bar, width="stretch")

    # -----------------------------
    # PIE CHART
    # -----------------------------
    st.subheader("📈 Répartition proportionnelle des classes")

    fig_pie = px.pie(
        class_counts,
        names="Classe",
        values="Nombre",
        color="Classe",
        color_discrete_sequence=px.colors.qualitative.Vivid,
        hole=0.45,
        title="Répartition des classes",
    )
    fig_pie.update_layout(font=dict(size=16))

    st.plotly_chart(fig_pie, width="stretch")

    st.markdown("---")

    # -----------------------------
    # ANALYSE DES TAILLES
    # -----------------------------
    st.subheader("📐 Analyse des dimensions des images")

    def get_image_size(path):
        img = Image.open(path)
        return img.size

    df["size"] = df["path"].apply(get_image_size)
    df["width"] = df["size"].apply(lambda x: x[0])
    df["height"] = df["size"].apply(lambda x: x[1])

    col1, col2 = st.columns(2)
    col1.metric("Largeur moyenne", round(df["width"].mean(), 2))
    col2.metric("Hauteur moyenne", round(df["height"].mean(), 2))

    fig_size = px.scatter(
        df,
        x="width",
        y="height",
        color="class",
        title="Dispersion des tailles d’images",
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig_size.update_layout(font=dict(size=16), plot_bgcolor="white")

    st.plotly_chart(fig_size, width="stretch")

    # -----------------------------
    # HEATMAP
    # -----------------------------
    st.subheader("🔥 Corrélation entre largeur et hauteur")

    corr = df[["width", "height"]].corr()

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Heatmap de corrélation"
    )
    fig_corr.update_layout(font=dict(size=16))

    st.plotly_chart(fig_corr, width="stretch")

    st.markdown("---")

    # -----------------------------
    # DIVERSITÉ VISUELLE
    # -----------------------------
    st.subheader("🎨 Analyse de la diversité visuelle")

    def compute_variance(path):
        img = Image.open(path).convert("L").resize((64, 64))
        arr = np.array(img)
        return arr.var()

    df["variance"] = df["path"].apply(compute_variance)

    fig_var = px.box(
        df,
        x="class",
        y="variance",
        color="class",
        color_discrete_sequence=px.colors.qualitative.Vivid,
        title="Variance des pixels par classe"
    )
    fig_var.update_layout(font=dict(size=16), plot_bgcolor="white")

    st.plotly_chart(fig_var, width="stretch")

    st.markdown("---")

    # -----------------------------
    # GALERIE D’IMAGES PREMIUM
    # -----------------------------
    st.subheader("🖼️ Exemples d’images (4 maximum)")

    sample = df.sample(4)
    cols = st.columns(4)

    for col, (_, row) in zip(cols, sample.iterrows()):
        with col:
            st.markdown("<div class='image-card'>", unsafe_allow_html=True)
            st.image(Image.open(row["path"]), caption=row["class"])
            st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# 🟩 ONGLET 2 : PRÉDICTIONS (VERSION PREMIUM)
# =========================================================
with tab_pred:

    st.subheader("🧠 Prédiction d'image")

    model_choice = st.selectbox(
        "Choisissez un modèle",
        [
            "MobileNetV2 (avec augmentation)",
            "EfficientNetV2‑B0 (avec augmentation)"
        ]
    )

    @st.cache_resource
    def load_selected_model(name):
        if name == "MobileNetV2 (avec augmentation)":
            return load_model("models/mobilenetv2_with_augmentation_Ep10.keras")
        else:
            return load_model("models/efficientnetv2b0_with_augmentation_Ep_10.keras")

    model = load_selected_model(model_choice)

    uploaded = st.file_uploader("Uploader une image", type=["jpg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Image uploadée", width=300)
    else:
        img_path = st.selectbox("Ou choisir une image du dataset", df["path"].tolist())
        img = Image.open(img_path).convert("RGB")
        st.image(img, caption="Image du dataset", width=300)

    with open("class_indices.json", "r") as f:
        class_indices = json.load(f)

    idx_to_class = {v: k for k, v in class_indices.items()}

    if model_choice == "MobileNetV2 (avec augmentation)":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    else:
        from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

    if st.button("Lancer la prédiction"):
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array)
        pred_class = idx_to_class[np.argmax(pred)]
        confidence = float(np.max(pred)) * 100

        st.success(f"🎯 Classe prédite : **{pred_class}** ({confidence:.2f}%)")

        fig_pred = px.bar(
            x=list(idx_to_class.values()),
            y=pred[0],
            labels={"x": "Classe", "y": "Probabilité"},
            title="Distribution des probabilités",
            color=list(idx_to_class.values()),
            color_discrete_sequence=px.colors.qualitative.Vivid
        )
        fig_pred.update_layout(font=dict(size=16), plot_bgcolor="white")
        st.plotly_chart(fig_pred, width="stretch")

# =========================================================
# 🟧 ONGLET 3 : COMPARAISON DES MODÈLES (VERSION PREMIUM)
# =========================================================
with tab_compare:

    st.subheader("📋 Tableau récapitulatif des performances")

    results = pd.read_csv("results.csv")
    st.dataframe(results, use_container_width=True)

    st.subheader("📉 Courbes d'apprentissage")

    def load_history(path):
        with open(path, "r") as f:
            return json.load(f)

    hist_effnet = load_history("history_effnet_with_aug.json")
    hist_mobilenet = load_history("history_mobilenet_with_aug.json")

    epochs = list(range(len(hist_effnet["accuracy"])))

    # --- Accuracy ---
    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(
        x=epochs, y=hist_mobilenet["accuracy"],
        mode="lines+markers",
        name="MobileNetV2",
        line=dict(color="#2D6CDF", width=3)
    ))
    fig_acc.add_trace(go.Scatter(
        x=epochs, y=hist_effnet["accuracy"],
        mode="lines+markers",
        name="EfficientNetV2-B0",
        line=dict(color="#111111", width=3)
    ))

    fig_acc.update_layout(
        title="Courbe d'Accuracy",
        xaxis_title="Époques",
        yaxis_title="Accuracy",
        font=dict(size=16),
        plot_bgcolor="white"
    )

    st.plotly_chart(fig_acc, width="stretch")

    # --- Loss ---
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(
        x=epochs, y=hist_mobilenet["loss"],
        mode="lines+markers",
        name="MobileNetV2",
        line=dict(color="#7A7A7A", width=3)
    ))
    fig_loss.add_trace(go.Scatter(
        x=epochs, y=hist_effnet["loss"],
        mode="lines+markers",
        name="EfficientNetV2-B0",
        line=dict(color="#D62728", width=3)
    ))

    fig_loss.update_layout(
        title="Courbe de Loss",
        xaxis_title="Époques",
        yaxis_title="Loss",
        font=dict(size=16),
        plot_bgcolor="white"
    )

    st.plotly_chart(fig_loss, width="stretch")
