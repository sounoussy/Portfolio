# -*- coding: utf-8 -*-
"""
Audit Financier & Performance Commerciale - Sample Superstore
Auteur : Sounoussy Diallo
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. CHARGEMENT DU FICHIER EXCEL
chemin_fichier = "Sample - Superstore graphes.xlsx"
xls = pd.ExcelFile(chemin_fichier)
print("Feuilles disponibles :", xls.sheet_names)

df = pd.read_excel(chemin_fichier, sheet_name=xls.sheet_names[0])

# 2. INDICATEURS CLÉS (KPI)
ca_total = df['Sales'].sum()
profit_total = df['Profit'].sum()
marge_nette = (profit_total / ca_total) * 100

print(f"Chiffre d'affaires total : {ca_total:,.2f} $")
print(f"Profit total             : {profit_total:,.2f} $")
print(f"Taux de marge nette      : {marge_nette:.2f} %")

# 3. ANALYSE PAR CATÉGORIE
perf_cat = df.groupby('Category')[['Sales', 'Profit']].sum().reset_index()
perf_cat['Marge_%'] = (perf_cat['Profit'] / perf_cat['Sales']) * 100
print("\nPerformance par catégorie :\n", perf_cat)

# 4. VISUALISATION : CHIFFRE D'AFFAIRES VS PROFIT
plt.figure(figsize=(8, 4.5))
perf_cat_melt = perf_cat.melt(id_vars='Category', value_vars=['Sales', 'Profit'], var_name='Indicateur', value_name='Montant')
sns.barplot(data=perf_cat_melt, x='Category', y='Montant', hue='Indicateur', palette='Blues_d')
plt.title("Chiffre d'affaires vs Profit par Catégorie")
plt.ylabel("Montant ($)")
plt.tight_layout()
plt.savefig("superstore_categorie.png", dpi=300)
plt.show()
