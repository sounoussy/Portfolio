# -*- coding: utf-8 -*-
"""
Analyse des déséquilibres des stations Vélib' de Paris (2023) - Partie 3
Clustering des profils de stations & Génération du rapport PDF
Auteur : Sounoussy Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from fpdf import FPDF

# =============================================================================
# 1. CHARGEMENT DES DONNÉES EXPORTÉES EN PARTIE 2
# =============================================================================
df_stations = pd.read_csv("velib_stations_critiques.csv")

features = ['taux_moyen', 'pct_temps_vide', 'pct_temps_pleine']
df_cluster = df_stations.dropna(subset=features).copy()

# =============================================================================
# 2. CLUSTERING K-MEANS DES PROFILS DE STATIONS (k=3)
# =============================================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster[features])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_cluster['Cluster'] = kmeans.fit_predict(X_scaled)

# Résumé statistique par cluster pour interprétation métier
resume_clusters = df_cluster.groupby('Cluster')[features].mean().round(2)
print("--- PROFIL MOYEN PAR CLUSTER ---")
print(resume_clusters)

# Visualisation des clusters
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df_cluster,
    x='pct_temps_vide',
    y='pct_temps_pleine',
    hue='Cluster',
    palette='viridis',
    s=70,
    alpha=0.8
)
plt.title("Segmentation K-Means des stations Vélib' (Risque de pénurie vs saturation)", fontsize=11, fontweight='bold')
plt.xlabel("% du temps vide")
plt.ylabel("% du temps pleine")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("velib_clusters_stations.png", dpi=300)
plt.show()

# =============================================================================
# 3. GÉNÉRATION AUTOMATISÉE DU RAPPORT PDF
# =============================================================================
class PDFVelib(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(43, 92, 143)
        self.cell(0, 8, "RAPPORT D'ANALYSE - DESEQUILIBRES VELIB' PARIS 2023", ln=True, align='R')
        self.line(10, 18, 200, 18)
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}", align='C')

pdf = PDFVelib()
pdf.add_page()

pdf.set_font('Helvetica', 'B', 15)
pdf.set_text_color(30, 30, 30)
pdf.cell(0, 10, "Synthese : Flux & Stations Critiques Velib'", ln=True)
pdf.ln(3)

pdf.set_font('Helvetica', '', 10)
pdf.multi_cell(
    0, 5.5,
    "Cette etude analyse les desequilibres de disponibilite des stations Velib' a Paris "
    "(stations saturees vs stations vides). L'approche combine l'analyse temporelle "
    "(heatmaps horaires, profils semaine/week-end) et la segmentation non supervisee "
    "par K-Means pour orienter la regulation logistique."
)
pdf.ln(5)

# Intégration des graphiques générés dans les parties 1, 2 et 3
for img, titre in [
    ("velib_heatmap_horaire.png", "1. Heatmap horaire du taux de remplissage"),
    ("velib_profil_semaine_weekend.png", "2. Profil horaire : Semaine vs Week-end"),
    ("velib_clusters_stations.png", "3. Segmentation K-Means des stations")
]:
    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 7, titre, ln=True)
    try:
        pdf.image(img, w=175)
        pdf.ln(5)
    except Exception:
        pdf.set_font('Helvetica', 'I', 9)
        pdf.cell(0, 6, f"[Image non trouvee : {img}]", ln=True)
        pdf.ln(3)

pdf.output("Rapport_Velib.pdf")
print("\nRapport PDF genere avec succes : Rapport_Velib.pdf")
