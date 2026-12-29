# -*- coding: utf-8 -*-
"""
Analyse des déséquilibres des stations Vélib' de Paris (2023) - Partie 2
Identification des stations critiques, corrélations et profils horaires
Auteur : Sounoussy Diallo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# 1. CHARGEMENT ET PRÉPARATION (CONTINUITÉ DE LA PARTIE 1)
# =============================================================================
df = pd.read_csv("velib_paris_2023.csv")
df['horodatage'] = pd.to_datetime(df['horodatage'])
df['heure'] = df['horodatage'].dt.hour
df['jour_semaine'] = df['horodatage'].dt.day_name()
df['est_weekend'] = df['horodatage'].dt.dayofweek >= 5

# Calcul du taux de remplissage et indicateurs de saturation
df['taux_remplissage'] = (df['velos_disponibles'] / df['capacite_totale']) * 100
df['est_vide'] = (df['velos_disponibles'] == 0).astype(int)
df['est_pleine'] = (df['velos_disponibles'] == df['capacite_totale']).astype(int)

# =============================================================================
# 2. IDENTIFICATION DES STATIONS CRITIQUES (PLEINES VS VIDES)
# =============================================================================
stats_stations = df.groupby('station_id').agg(
    taux_moyen=('taux_remplissage', 'mean'),
    pct_temps_vide=('est_vide', lambda x: x.mean() * 100),
    pct_temps_pleine=('est_pleine', lambda x: x.mean() * 100),
    capacite=('capacite_totale', 'max')
).reset_index()

top_vides = stats_stations.sort_values('pct_temps_vide', ascending=False).head(10)
top_pleines = stats_stations.sort_values('pct_temps_pleine', ascending=False).head(10)

print("--- TOP 5 STATIONS LES PLUS SOUVENT VIDES ---")
print(top_vides[['station_id', 'pct_temps_vide', 'capacite']].head(5).to_string(index=False))

print("\n--- TOP 5 STATIONS LES PLUS SOUVENT PLEINES ---")
print(top_pleines[['station_id', 'pct_temps_pleine', 'capacite']].head(5).to_string(index=False))

# =============================================================================
# 3. PROFIL HORAIRE : SEMAINE VS WEEK-END
# =============================================================================
profil_horaire = df.groupby(['heure', 'est_weekend'])['taux_remplissage'].mean().reset_index()
profil_horaire['type_jour'] = profil_horaire['est_weekend'].map({False: 'Semaine (Lun-Ven)', True: 'Week-end (Sam-Dim)'})

plt.figure(figsize=(10, 4.5))
sns.lineplot(
    data=profil_horaire,
    x='heure',
    y='taux_remplissage',
    hue='type_jour',
    marker='o',
    linewidth=2.5,
    palette=['#2b5c8f', '#e74c3c']
)
plt.title("Profil horaire moyen du taux de remplissage : Semaine vs Week-end", fontsize=12, fontweight='bold')
plt.xlabel("Heure de la journée (0h - 23h)")
plt.ylabel("Taux de remplissage moyen (%)")
plt.xticks(range(0, 24))
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Période")
plt.tight_layout()
plt.savefig("velib_profil_semaine_weekend.png", dpi=300)
plt.show()

# =============================================================================
# 4. MATRICE DE CORRÉLATION DES VARIABLES NUMÉRIQUES
# =============================================================================
cols_corr = ['velos_disponibles', 'capacite_totale', 'taux_remplissage', 'heure', 'est_vide', 'est_pleine']
cols_existantes = [c for c in cols_corr if c in df.columns]

plt.figure(figsize=(7, 5))
sns.heatmap(
    df[cols_existantes].corr(),
    annot=True,
    fmt=".2f",
    cmap='RdBu_r',
    center=0,
    linewidths=0.5
)
plt.title("Matrice de corrélation des indicateurs Vélib'", fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("velib_matrice_correlation.png", dpi=300)
plt.show()

# =============================================================================
# 5. EXPORT DES RÉSULTATS POUR LE REPORTING / BI
# =============================================================================
stats_stations.to_csv("velib_stations_critiques.csv", index=False)
print("\nExport terminé : 'velib_stations_critiques.csv' généré avec succès.")
