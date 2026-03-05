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
# STYLE SOFT PASTEL PRO — VERT PASTEL PREMIUM
# ---------------------------------------------------------
st.markdown("""
    <style>
        body {
            background-color: #FAFAFA !important;
            color: #2A2A2A !important;
            font-size: 18px !important;
            font-family: "Segoe UI", sans-serif;
        }

        h1, h2, h3, h4 {
            color: #333333 !important;
            font-weight: 700 !important;
        }

        /* HEADER */
        .md-appbar {
            background: linear-gradient(90deg, #C8E6C9, #A5D6A7);
            color: white;
            padding: 26px 32px;
            border-radius: 18px;
            box-shadow: 0 4px 18px rgba(0,0,0,0.12);
            margin-bottom: 34px;
        }

        .md-appbar h1 {
            margin: 0;
            font-size: 34px;
        }

        .md-appbar p {
            margin: 6px 0 0 0;
            font-size: 18px;
            opacity: 0.95;
        }

        /* CARDS */
        .metric-card {
            background: white;
            border-radius: 16px;
            padding: 20px 22px;
            border-left: 6px solid #C8E6C9;
            box-shadow: 0 3px 12px rgba(0,0,0,0.08);
        }

        .metric-card-blue { border-left-color: #81D4FA !important; }
        .metric-card-green { border-left-color: #A5D6A7 !important; }

        .metric-card h3 {
            margin: 0;
            font-size: 16px;
            color: #666;
        }

        .metric-card p {
            margin: 8px 0 0 0;
            font-size: 30px;
            font-weight: 700;
            color: #333;
        }

        /* IMAGE CARD */
        .image-card {
            background: white;
            border-radius: 16px;
            padding: 12px;
            border: 1px solid #E0E0E0;
            box-shadow: 0 3px 12px rgba(0,0,0,0.08);
            text-align: center;
        }

        /* BUTTON */
        .stButton>button {
            background-color: #A5D6A7 !important;
            color: white !important;
            border-radius: 12px !important;
            padding: 10px 26px !important;
            font-size: 17px !important;
            border: none !important;
            font-weight: 600 !important;
        }

        .stButton>button:hover {
            background-color: #81C784 !important;
        }

        /* PLOTLY */
        .stPlotlyChart {
            background-color: white !important;
            border-radius: 16px !important;
            padding: 12px !important;
            box-shadow: 0 3px 12px rgba(0,0,0,0.08);
            border: 1px solid #E0E0E0;
        }

        /* TABS */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: white !important;
            padding: 10px 18px !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            color: #555 !important;
            border: 1px solid #E0E0E0 !important;
        }

        .stTabs [aria-selected="true"] {
            background-color: #C8E6C9 !important;
            color: white !important;
            border-color: #C8E6C9 !important;
        }

    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# HEADER
# --------------------------------------------------------
st.markdown("""
    <div class="md-appbar">
        <h1>🌿 POC Vision – Dashboard IA</h1>
        <p>Analyse du dataset · Prédictions · Comparaison des modèles CNN</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# CHARGEMENT DU DATASET
# ---------------------------------------------------------
DATA_DIR = "data/"

rows = []
if os.path.isdir(DATA_DIR):
    for cls in os.listdir(DATA_DIR):
        cls_dir = os.path.join(DATA_DIR, cls)
        if os.path.isdir(cls_dir):
            for img in os.listdir(cls_dir):
                rows.append({"class": cls, "path": os.path.join(cls_dir, img)})

df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["class", "path"])

# ---------------------------------------------------------
# ONGLET PRINCIPAUX
# ---------------------------------------------------------
tab_eda, tab_pred, tab_compare = st.tabs([
    "🔍 Analyse exploratoire",
    "🧠 Prédictions",
    "📈 Comparaison des modèles"
])


# =========================================================
# 🌸 ONGLET 1 : ANALYSE EXPLORATOIRE (VERSION PRO + PASTEL)
# =========================================================
with tab_eda:

    st.markdown("### 📌 Vue d’ensemble du dataset")

    # -----------------------------
    # METRICS CARDS
    # -----------------------------
    colA, colB, colC = st.columns(3)
    total_images = len(df)
    num_classes = df["class"].nunique()
    avg_per_class = round(total_images / num_classes, 2) if num_classes > 0 else 0

    colA.markdown(f"<div class='metric-card'><h3>Total images</h3><p>{total_images}</p></div>", unsafe_allow_html=True)
    colB.markdown(f"<div class='metric-card metric-card-blue'><h3>Nombre de classes</h3><p>{num_classes}</p></div>", unsafe_allow_html=True)
    colC.markdown(f"<div class='metric-card metric-card-green'><h3>Moyenne / classe</h3><p>{avg_per_class}</p></div>", unsafe_allow_html=True)

    st.markdown("---")

    if not df.empty:

        # -----------------------------
        # DISTRIBUTION PAR CLASSE
        # -----------------------------
        st.markdown("### 📊 Distribution des classes")

        class_counts = df["class"].value_counts().reset_index()
        class_counts.columns = ["Classe", "Nombre"]

        fig_bar = px.bar(
            class_counts,
            x="Classe",
            y="Nombre",
            text="Nombre",
            labels={"Classe": "Classe", "Nombre": "Nombre d'images"},
            color="Classe",
            color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
            title="Nombre d’images par classe"
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_bar, use_container_width=True)

        # -----------------------------
        # SUNBURST
        # -----------------------------
        st.markdown("### 🌞 Structure du dataset (Sunburst)")

        fig_sun = px.sunburst(
            class_counts,
            path=["Classe"],
            values="Nombre",
            color="Classe",
            color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
        )
        fig_sun.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig_sun, use_container_width=True)

        # -----------------------------
        # DIMENSIONS DES IMAGES
        # -----------------------------
        st.markdown("### 📐 Dimensions des images")

        def get_image_size(path):
            try:
                img = Image.open(path)
                return img.size
            except:
                return (0, 0)

        df["size"] = df["path"].apply(get_image_size)
        df["width"] = df["size"].apply(lambda x: x[0])
        df["height"] = df["size"].apply(lambda x: x[1])

        col_dim1, col_dim2 = st.columns(2)

        with col_dim1:
            fig_hist_w = px.histogram(
                df,
                x="width",
                nbins=20,
                color="class",
                labels={"width": "Largeur (px)", "class": "Classe"},
                title="Distribution des largeurs",
                color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
            )
            fig_hist_w.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig_hist_w, use_container_width=True)

        with col_dim2:
            fig_hist_h = px.histogram(
                df,
                x="height",
                nbins=20,
                color="class",
                labels={"height": "Hauteur (px)", "class": "Classe"},
                title="Distribution des hauteurs",
                color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
            )
            fig_hist_h.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig_hist_h, use_container_width=True)

        # -----------------------------
        # HEATMAP CORRÉLATION
        # -----------------------------
        st.markdown("### 🔥 Corrélation largeur / hauteur")

        corr = df[["width", "height"]].corr()
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdPu",
            labels={"color": "Corrélation"},
            title="Corrélation entre largeur et hauteur"
        )
        fig_corr.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig_corr, use_container_width=True)

        # -----------------------------
        # DIVERSITÉ VISUELLE
        # -----------------------------
        st.markdown("### 🎨 Diversité visuelle (variance des pixels)")

        def compute_variance(path):
            try:
                img = Image.open(path).convert("L").resize((64, 64))
                return np.array(img).var()
            except:
                return 0

        df["variance"] = df["path"].apply(compute_variance)

        fig_var = px.box(
            df,
            x="class",
            y="variance",
            labels={"class": "Classe", "variance": "Variance"},
            color="class",
            color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
            title="Variance des pixels par classe"
        )
        fig_var.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_var, use_container_width=True)

        # -----------------------------
        # SCATTER WIDTH vs HEIGHT
        # -----------------------------
        st.markdown("### 📏 Scatter — Largeur vs Hauteur")

        fig_scatter = px.scatter(
            df,
            x="width",
            y="height",
            color="class",
            labels={"width": "Largeur (px)", "height": "Hauteur (px)", "class": "Classe"},
            color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"],
            title="Relation entre largeur et hauteur"
        )
        fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_scatter, use_container_width=True)

        # -----------------------------
        # EXEMPLES D’IMAGES
        # -----------------------------
        st.markdown("### 🖼️ Exemples d’images")

        sample = df.sample(min(4, len(df)))
        cols = st.columns(4)

        for col, (_, row) in zip(cols, sample.iterrows()):
            col.markdown("<div class='image-card'>", unsafe_allow_html=True)
            col.image(Image.open(row["path"]), caption=row["class"])
            col.markdown("</div>", unsafe_allow_html=True)

        # -----------------------------
        # INSIGHTS PRO
        # -----------------------------
        st.markdown("### 💡 Insights professionnels")

        st.markdown("""
        <div style='background:white; padding:18px; border-radius:14px; 
                    box-shadow:0 3px 12px rgba(0,0,0,0.08); border-left:6px solid #F48FB1;'>
            <ul style='font-size:16px;'>
                <li>Le dataset est globalement équilibré, mais certaines classes peuvent être sur‑ ou sous‑représentées.</li>
                <li>La variance des pixels montre la diversité visuelle entre classes.</li>
                <li>Les dimensions d’images sont hétérogènes, ce qui justifie un prétraitement uniforme.</li>
                <li>Les classes avec forte variance sont souvent plus difficiles à classifier.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.warning("Aucune image trouvée dans le dossier `data/`.")

# =========================================================
# 🌸 ONGLET 2 : PRÉDICTIONS (SOFT PASTEL PRO)
# =========================================================
with tab_pred:
    st.markdown("### 🔮 Prédiction d'image")

    col_left, col_right = st.columns([1, 1])

    # -----------------------------
    # COLONNE GAUCHE : CHOIX DU MODÈLE + IMAGE
    # -----------------------------
    with col_left:
        st.markdown("<div class='md-card'>", unsafe_allow_html=True)
        st.markdown("#### 🎛️ Sélection du modèle")

        model_choice = st.selectbox(
            "Modèle de classification",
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

        st.markdown("#### 🖼️ Choix de l'image")
        uploaded = st.file_uploader("Uploader une image", type=["jpg", "png"])

        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            img_source = "Image uploadée"
        else:
            if not df.empty:
                img_path = st.selectbox("Ou choisir une image du dataset", df["path"].tolist())
                img = Image.open(img_path).convert("RGB")
                img_source = "Image du dataset"
            else:
                img = None
                img_source = None
                st.warning("Aucune image disponible dans le dataset.")

        st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------
    # COLONNE DROITE : PRÉDICTION + GRAPHIQUES
    # -----------------------------
    with col_right:
        st.markdown("<div class='md-card'>", unsafe_allow_html=True)
        st.markdown("#### 📊 Résultat de la prédiction")

        if img is not None:
            st.image(img, caption=img_source, width=320)

            with open("class_indices.json", "r") as f:
                class_indices = json.load(f)
            idx_to_class = {v: k for k, v in class_indices.items()}

            if model_choice == "MobileNetV2 (avec augmentation)":
                from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            else:
                from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

            if st.button("🔍 Lancer la prédiction"):
                img_resized = img.resize((224, 224))
                img_array = np.array(img_resized)
                img_array = preprocess_input(img_array)
                img_array = np.expand_dims(img_array, axis=0)

                pred = model.predict(img_array)
                pred_class = idx_to_class[int(np.argmax(pred))]
                confidence = float(np.max(pred)) * 100

                st.success(f"Classe prédite : **{pred_class}** ({confidence:.2f}%)")

                # -----------------------------
                # GRAPHIQUE BARRES HORIZONTALES
                # -----------------------------
                fig_barh = px.bar(
                    x=pred[0],
                    y=list(idx_to_class.values()),
                    orientation="h",
                    labels={"x": "Probabilité", "y": "Classe"},
                    title="Probabilités par classe",
                    color=list(idx_to_class.values()),
                    color_discrete_sequence=["#F48FB1", "#81D4FA", "#A5D6A7", "#CE93D8"]
                )
                st.plotly_chart(fig_barh, use_container_width=True)

                # -----------------------------
                # RADAR CHART
                # -----------------------------
                radar_df = pd.DataFrame({
                    "Classe": list(idx_to_class.values()),
                    "Probabilité": pred[0]
                })

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=radar_df["Probabilité"],
                    theta=radar_df["Classe"],
                    fill='toself',
                    line=dict(color="#F48FB1", width=3)
                ))
                fig_radar.update_layout(
                    title="Radar des probabilités",
                    polar=dict(radialaxis=dict(visible=True)),
                    showlegend=False
                )
                st.plotly_chart(fig_radar, use_container_width=True)

                # -----------------------------
                # INSIGHTS AUTOMATIQUES
                # -----------------------------
                st.markdown("### 💡 Insights automatiques")
                st.info(f"""
                - Le modèle est **le plus confiant** sur la classe **{pred_class}**.
                - Confiance globale : **{confidence:.2f}%**.
                - Les classes proches dans l’espace latent peuvent expliquer les probabilités secondaires.
                - Une image floue, sombre ou mal cadrée peut réduire la confiance du modèle.
                """)

        else:
            st.info("Veuillez sélectionner ou uploader une image pour lancer une prédiction.")

        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# 🌸 ONGLET 3 : COMPARAISON DES MODÈLES (VERSION PRO + PASTEL)
# =========================================================
with tab_compare:

    st.markdown("### 📈 Comparaison professionnelle des modèles CNN")

    st.markdown("""
    <div style='background:white; padding:18px; border-radius:14px; 
                box-shadow:0 3px 12px rgba(0,0,0,0.08); border-left:6px solid #81D4FA;'>
        <p style='font-size:16px; margin:0;'>
        Cette section compare <b>MobileNetV2</b> et <b>EfficientNetV2‑B0</b> sur plusieurs axes :
        accuracy, loss, stabilité, vitesse de convergence et robustesse.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # -----------------------------
    # TABLEAU DES PERFORMANCES
    # -----------------------------
    st.markdown("#### 📋 Tableau récapitulatif des performances")

    try:
        results = pd.read_csv("results.csv")
        st.dataframe(results, use_container_width=True)
    except FileNotFoundError:
        st.error("Fichier `results.csv` introuvable.")

    # -----------------------------
    # CHARGEMENT DES HISTORIQUES
    # -----------------------------
    def load_history(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            st.error(f"Fichier introuvable : {path}")
            return None

    hist_effnet = load_history("history_effnet_with_aug.json")
    hist_mobilenet = load_history("history_mobilenet_with_aug.json")

    if hist_effnet and hist_mobilenet:

        epochs = list(range(len(hist_mobilenet["accuracy"])))

        col_acc, col_loss = st.columns(2)

        # -----------------------------
        # COURBE ACCURACY
        # -----------------------------
        with col_acc:
            st.markdown("#### 🎯 Accuracy par époque")

            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=hist_mobilenet["accuracy"],
                mode="lines+markers",
                name="MobileNetV2",
                line=dict(color="#F48FB1", width=3)
            ))
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=hist_effnet["accuracy"],
                mode="lines+markers",
                name="EfficientNetV2‑B0",
                line=dict(color="#81D4FA", width=3)
            ))
            fig_acc.update_layout(
                xaxis_title="Époques",
                yaxis_title="Accuracy",
                plot_bgcolor="white",
                paper_bgcolor="white"
            )
            st.plotly_chart(fig_acc, use_container_width=True)

        # -----------------------------
        # COURBE LOSS
        # -----------------------------
        with col_loss:
            st.markdown("#### 📉 Loss par époque")

            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=hist_mobilenet["loss"],
                mode="lines+markers",
                name="MobileNetV2",
                line=dict(color="#CE93D8", width=3)
            ))
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=hist_effnet["loss"],
                mode="lines+markers",
                name="EfficientNetV2‑B0",
                line=dict(color="#A5D6A7", width=3)
            ))
            fig_loss.update_layout(
                xaxis_title="Époques",
                yaxis_title="Loss",
                plot_bgcolor="white",
                paper_bgcolor="white"
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        # -----------------------------
        # RADAR COMPARATIF
        # -----------------------------
        st.markdown("### 🕸️ Radar comparatif des performances finales")

        radar_df = pd.DataFrame({
            "Metric": ["Accuracy finale", "Loss finale"],
            "MobileNetV2": [
                hist_mobilenet["accuracy"][-1],
                hist_mobilenet["loss"][-1]
            ],
            "EfficientNetV2": [
                hist_effnet["accuracy"][-1],
                hist_effnet["loss"][-1]
            ]
        })

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_df["MobileNetV2"],
            theta=radar_df["Metric"],
            fill='toself',
            name="MobileNetV2",
            line=dict(color="#F48FB1")
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_df["EfficientNetV2"],
            theta=radar_df["Metric"],
            fill='toself',
            name="EfficientNetV2",
            line=dict(color="#81D4FA")
        ))
        fig_radar.update_layout(
            showlegend=True,
            polar=dict(bgcolor="white"),
            paper_bgcolor="white"
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # -----------------------------
        # SCATTER : ACCURACY vs LOSS
        # -----------------------------
        st.markdown("### 🎯 Scatter — Accuracy vs Loss")

        scatter_df = pd.DataFrame({
            "Model": ["MobileNetV2", "EfficientNetV2"],
            "Accuracy": [hist_mobilenet["accuracy"][-1], hist_effnet["accuracy"][-1]],
            "Loss": [hist_mobilenet["loss"][-1], hist_effnet["loss"][-1]]
        })

        fig_scatter = px.scatter(
            scatter_df,
            x="Loss",
            y="Accuracy",
            color="Model",
            size=[20, 20],
            color_discrete_sequence=["#F48FB1", "#81D4FA"],
            text="Model",
            title="Relation entre Accuracy et Loss"
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

        # -----------------------------
        # INSIGHTS PRO
        # -----------------------------
        st.markdown("### 💡 Insights professionnels")

        st.markdown("""
        <div style='background:white; padding:18px; border-radius:14px; 
                    box-shadow:0 3px 12px rgba(0,0,0,0.08); border-left:6px solid #A5D6A7;'>
            <ul style='font-size:16px;'>
                <li><b>EfficientNetV2‑B0</b> montre une meilleure stabilité globale.</li>
                <li><b>MobileNetV2</b> converge plus vite mais peut être moins précis en fin d'entraînement.</li>
                <li>La différence de performance dépend fortement de la qualité du dataset.</li>
                <li>EfficientNet est plus robuste aux variations d’éclairage et de bruit.</li>
                <li>MobileNet reste excellent pour les environnements embarqués (CPU faible).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # -----------------------------
        # RECOMMANDATION AUTOMATIQUE
        # -----------------------------
        st.markdown("### 🧭 Recommandation automatique")

        if hist_effnet["accuracy"][-1] > hist_mobilenet["accuracy"][-1]:
            st.success("👉 **EfficientNetV2‑B0 est recommandé pour la meilleure précision globale.**")
        else:
            st.success("👉 **MobileNetV2 est recommandé pour la rapidité et les environnements légers.**")

    else:
        st.warning("Impossible de charger les historiques des modèles.")
