# -*- coding: utf-8 -*-
"""
Analyse des déséquilibres des stations Vélib' de Paris (2023) - Partie 1
Auteur : Sounoussy Diallo
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. CHARGEMENT ET NETTOYAGE
df = pd.read_csv("velib_paris_2023.csv")
df['horodatage'] = pd.to_datetime(df['horodatage'])
df['heure'] = df['horodatage'].dt.hour
df['jour_semaine'] = df['horodatage'].dt.day_name()

# Calcul du taux de remplissage
df['taux_remplissage'] = (df['velos_disponibles'] / df['capacite_totale']) * 100

# 2. HEATMAP HORAIRE DES DÉSÉQUILIBRES
pivot_velib = df.pivot_table(
    index='jour_semaine',
    columns='heure',
    values='taux_remplissage',
    aggfunc='mean'
)

# Jours dans l'ordre de la semaine (et non alphabétique)
ordre_jours = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
pivot_velib = pivot_velib.reindex(ordre_jours)

plt.figure(figsize=(12, 5))
sns.heatmap(pivot_velib, cmap='coolwarm', annot=False, cbar_kws={'label': 'Taux de remplissage (%)'})
plt.title("Heatmap horaire de disponibilité des stations Vélib' (Paris 2023)")
plt.xlabel("Heure de la journée")
plt.ylabel("Jour de la semaine")
plt.tight_layout()
plt.savefig("velib_heatmap_horaire.png", dpi=300)
plt.show()
