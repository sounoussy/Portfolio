# -*- coding: utf-8 -*-
"""
Biomécanique de l'initiation de la marche - Partie 1 : effet de l'âge (30 enfants NT)
Auteur : Sounoussy Diallo

Version publique : les données et les identifiants des enfants sont retirés.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import outils_stats as ou
from outils_stats import VARS_APA, VARS_BOS, VARS_EXE, COULEURS, nom_court

ou.style_graphiques()
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
FIG = "figures/"
os.makedirs(FIG, exist_ok=True)

td_brut = pd.read_excel("donnees/RES_all_cleaned (1).xlsx", sheet_name="TD")
td_brut.columns = td_brut.columns.str.strip()        # ' AGE_AB' -> 'AGE_AB'
print(td_brut.shape)

# ===========================================================================
# 2. Données descriptives / Q2.1 – Quelle valeur retenir pour représenter la performance d'un enfant sur 5 essais ?
# ===========================================================================

# ===========================================================================
# Q2.2 – Vérification des données (anomalies)
# ===========================================================================

# 1. Structure : types, manquants, doublons
cols_utiles = ["Sujet", "Age", "AGE_AB", "Group AGE", "CLASSE", "Sexe", "Weight", "Height"] + VARS_APA + VARS_BOS + VARS_EXE
print("Types :\n", td_brut[cols_utiles].dtypes.value_counts(), "\n")
print("Valeurs manquantes (variables utiles) :", td_brut[cols_utiles].isna().sum().sum())
print("Identifiants en double :", td_brut["Sujet"].duplicated().sum())
print("Lignes entièrement dupliquées :", td_brut.duplicated().sum())
print("Sexe :", td_brut["Sexe"].value_counts().to_dict())

# 2. Cohérence des âges
td = td_brut.copy()
td["Age_dec"] = td["AGE_AB"].apply(ou.age_decimal)
td["Age_entier"] = np.floor(td["Age_dec"]).astype(int)
td["ecart_mois_Age_vs_Agedec"] = ((td["Age"] - td["Age_dec"]) * 12).round(1)
cols = ["Sujet", "Age", "AGE_AB", "Age_dec", "ecart_mois_Age_vs_Agedec", "Group AGE", "CLASSE"]
# Le groupe d'âge déclaré est-il cohérent avec l'âge décimal ?
def groupe3(a):
    return "6-7 ans" if a < 8 else ("8-9 ans" if a < 10 else "10-11 ans")
lab = {"6-7y": "6-7 ans", "8-9y": "8-9 ans", "10-11y": "10-11 ans"}
incoh = td[td["Age_dec"].apply(groupe3) != td["Group AGE"].map(lab)]
print("Incohérences 'Group AGE' / âge décimal :", len(incoh))

# 3. Cohérence interne des durées
td["chk_TAju"] = td["TAju(ms)"] - (td["TLoad(ms)"] + td["TUnload(ms)"])
td["chk_TPas"] = td["TPas(ms)"] - (td["TAju(ms)"] + td["TExe(ms)"])
print("TAju - (TLoad + TUnload) ≠ 0 :", (td["chk_TAju"] != 0).sum())
print("TPas - (TAju + TExe) ≠ 0 :", (td["chk_TPas"] != 0).sum())
print("Durées négatives ou nulles :", (td[["TAju(ms)", "TLoad(ms)", "TUnload(ms)", "TExe(ms)", "TPas(ms)"]] <= 0).any(axis=1).sum())
print("Valeurs les plus fréquentes de TExe :", td["TExe(ms)"].value_counts().head(3).to_dict())

# Correction d'une erreur de signe : TUnload est recalculé à partir de TAju et TLoad
erreur = td["chk_TAju"] != 0
td.loc[erreur, "TUnload(ms)"] = td.loc[erreur, "TAju(ms)"] - td.loc[erreur, "TLoad(ms)"]
assert (td["TAju(ms)"] == td["TLoad(ms)"] + td["TUnload(ms)"]).all()

# 4. Plausibilité anthropométrique
td["IMC"] = td["Weight"] / (td["Height"] / 100) ** 2
print(td[["Age_dec", "Height", "Weight", "IMC"]].describe().round(2))
print("\nCorrélations âge-taille-poids :")
print(td[["Age_dec", "Height", "Weight"]].corr().round(2))
print("\nCoP_loadAP < 0 :", (td["CoP_loadAP(/Long)"] < 0).sum())
print("MOS_AP > 0 :", (td["MOS_AP_FOcr(/Long)"] > 0).sum(), "| MOS_ML > 0 :", (td["MOS_ML_FOcr(/Larg)"] > 0).sum())

# 5. Valeurs atypiques
VARS_CTRL = VARS_APA + VARS_BOS + ["Height", "Weight", "IMC"]
aty = ou.detecter_atypiques(td, VARS_CTRL)
print("Valeurs atypiques par variable :\n", aty["variable"].value_counts())

# Visualisation : z robustes de toutes les variables
z = td[VARS_CTRL].apply(lambda s: (s - s.median()) / stats.median_abs_deviation(s, scale="normal"))
fig, ax = plt.subplots(figsize=(9, 4))
for i, v in enumerate(VARS_CTRL):
    ax.scatter(np.full(len(z), i) + np.random.default_rng(1).uniform(-.15, .15, len(z)), z[v], s=12, color=COULEURS[0], alpha=.7)
ax.axhline(3.5, color="#666", ls="--", lw=1); ax.axhline(-3.5, color="#666", ls="--", lw=1)
ax.set_xticks(range(len(VARS_CTRL))); ax.set_xticklabels([nom_court(v) for v in VARS_CTRL], rotation=60, ha="right")
ax.set_ylabel("z robuste (médiane / MAD)"); ax.set_title("Repérage des valeurs atypiques (seuil |z| = 3,5)")
plt.tight_layout(); plt.savefig(FIG + "p1_atypiques.png"); plt.close()

# ===========================================================================
# Q2.3 – Tableaux et graphiques descriptifs
# ===========================================================================

print("Population : n =", len(td), "| sexe (codes 1/2) :", td["Sexe"].value_counts().to_dict(),
      "| âge :", f"{td['Age_dec'].mean():.2f} ± {td['Age_dec'].std():.2f} ans ({td['Age_dec'].min():.1f}-{td['Age_dec'].max():.1f})")
desc = ou.tableau_descriptif(td, ["Age_dec", "Height", "Weight", "IMC"] + VARS_APA + VARS_BOS + VARS_EXE)
desc.to_csv("figures/p1_tableau_descriptif.csv", sep=";", decimal=",")
print(desc.to_string())

def boites(df, variables, fichier, groupe=None, ordre=None, ncol=5, titre=None):
    nrow = int(np.ceil(len(variables) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(0)
    for ax, v in zip(axes, variables):
        if groupe is None:
            data, labels = [df[v].dropna()], [""]
        else:
            data = [df.loc[df[groupe] == g, v].dropna() for g in ordre]; labels = ordre
        bp = ax.boxplot(data, widths=.5, showfliers=False, patch_artist=True,
                        medianprops=dict(color="#191919", lw=1.5))
        for i, (b, d) in enumerate(zip(bp["boxes"], data)):
            b.set(facecolor="white", edgecolor="#666")
            ax.scatter(i + 1 + rng.uniform(-.12, .12, len(d)), d, s=14, color=COULEURS[i % len(COULEURS)], alpha=.8, zorder=3)
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(nom_court(v))
    for ax in axes[len(variables):]:
        ax.axis("off")
    if titre: fig.suptitle(titre, y=1.0)
    plt.tight_layout(); plt.savefig(FIG + fichier, bbox_inches="tight"); plt.close()

boites(td, VARS_APA + VARS_BOS, "p1_descriptif_boites.png", titre="Paramètres de l'initiation de la marche (n = 30 enfants NT)")

corr = td[VARS_APA].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".1f", annot_kws={"size": 6},
            xticklabels=[nom_court(v) for v in VARS_APA], yticklabels=[nom_court(v) for v in VARS_APA], ax=ax,
            cbar_kws={"label": "rho de Spearman"})
ax.set_title("Corrélations entre paramètres d'anticipation")
plt.tight_layout(); plt.savefig(FIG + "p1_correlations.png"); plt.close()

# ===========================================================================
# 3. Effet de l'âge / Q3.1 – Deux groupes : 6-8 ans vs 9-11 ans
# ===========================================================================

td["Groupe2"] = np.where(td["Age_entier"] <= 8, "6-8 ans", "9-11 ans")
ORD2 = ["6-8 ans", "9-11 ans"]
print(td["Groupe2"].value_counts().reindex(ORD2))
print(td.groupby("Groupe2")[["Age_dec", "Height", "Weight"]].agg(["mean", "std"]).round(2))
res2 = ou.comparer_deux_groupes(td, VARS_APA, "Groupe2", ordre=ORD2)
res2.to_csv(FIG + "p1_Q31_tests.csv", sep=";", decimal=",", index=False)
print(res2.to_string())

boites(td, VARS_APA, "p1_Q31_boites.png", groupe="Groupe2", ordre=ORD2,
       titre="Paramètres d'anticipation selon le groupe d'âge (2 groupes)")

# ===========================================================================
# Q3.2 – Trois groupes : 6-7 ans, 8-9 ans, 10-11 ans
# ===========================================================================

td["Groupe3"] = pd.cut(td["Age_entier"], bins=[5, 7, 9, 12], labels=["6-7 ans", "8-9 ans", "10-11 ans"]).astype(str)
ORD3 = ["6-7 ans", "8-9 ans", "10-11 ans"]
print(td["Groupe3"].value_counts().reindex(ORD3))
res3, post3 = ou.comparer_k_groupes(td, VARS_APA, "Groupe3", ordre=ORD3)
res3.to_csv(FIG + "p1_Q32_tests.csv", sep=";", decimal=",", index=False)
print(res3.to_string())

print("Comparaisons post-hoc (à n'interpréter que si l'effet global est significatif) :")
print(post3.pivot(index="variable", columns="comparaison", values="p ajusté").reindex(VARS_APA))

boites(td, VARS_APA, "p1_Q32_boites.png", groupe="Groupe3", ordre=ORD3,
       titre="Paramètres d'anticipation selon le groupe d'âge (3 groupes)")

# ===========================================================================
# Q3.3 – Tester l'effet de l'âge sans constituer de groupes
# ===========================================================================

cor = ou.correlations(td, VARS_APA, "Age_dec")
cor.to_csv(FIG + "p1_Q33_correlations.csv", sep=";", decimal=",", index=False)
print(cor.to_string())

def nuages(df, variables, x, fichier, ncol=5, titre=None, couleur_par=None, ordre=None):
    nrow = int(np.ceil(len(variables) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, v in zip(axes, variables):
        d = df[[x, v] + ([couleur_par] if couleur_par else [])].dropna()
        if couleur_par:
            for i, g in enumerate(ordre):
                dd = d[d[couleur_par] == g]
                ax.scatter(dd[x], dd[v], s=14, color=COULEURS[i], alpha=.8, label=g)
        else:
            ax.scatter(d[x], d[v], s=14, color=COULEURS[0], alpha=.8)
        b, a = np.polyfit(d[x], d[v], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        ax.plot(xs, a + b * xs, color="#191919", lw=1.2)
        r, p = stats.pearsonr(d[x], d[v]); rho, prho = stats.spearmanr(d[x], d[v])
        ax.set_title(f"{nom_court(v)}\nr = {r:.2f} (p = {p:.3f}) ; rho = {rho:.2f}", fontsize=7.5)
        ax.set_xlabel(x, fontsize=7)
    for ax in axes[len(variables):]:
        ax.axis("off")
    if couleur_par:
        axes[0].legend(fontsize=7)
    if titre: fig.suptitle(titre, y=1.0)
    plt.tight_layout(); plt.savefig(FIG + fichier, bbox_inches="tight"); plt.close()

nuages(td, VARS_APA, "Age_dec", "p1_Q33_nuages.png", titre="Paramètres d'anticipation en fonction de l'âge (droite des moindres carrés)")

# ===========================================================================
# Q3.4 – Effet de l'âge sur la taille et le poids ; les effets sont-ils dus à l'âge ou à la morphologie ?
# ===========================================================================

cor_anthro = ou.correlations(td, ["Height", "Weight", "IMC", "BOS_AP_Init(m)", "BOS_ML_Init(m)"], "Age_dec")
print(cor_anthro)
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, v, u in zip(axes, ["Height", "Weight", "IMC"], ["cm", "kg", "kg/m²"]):
    ax.scatter(td["Age_dec"], td[v], s=16, color=COULEURS[0])
    b, a = np.polyfit(td["Age_dec"], td[v], 1)
    xs = np.linspace(6, 12, 20); ax.plot(xs, a + b * xs, color="#191919", lw=1.2)
    ax.set_xlabel("Âge (années)"); ax.set_ylabel(f"{v} ({u})")
    r, p = stats.pearsonr(td["Age_dec"], td[v]); ax.set_title(f"r = {r:.2f}, p = {p:.3g}")
plt.tight_layout(); plt.savefig(FIG + "p1_Q34_anthropo.png"); plt.close()
print("Facteurs d'inflation de la variance (âge, taille, poids) :")
print(ou.vif(td, ["Age_dec", "Height", "Weight"]))

lignes = []
z = td.copy()
for c in VARS_APA + ["Age_dec", "Height", "Weight"]:
    z[c + "_z"] = (td[c] - td[c].mean()) / td[c].std()
for v in VARS_APA:
    r_a, p_a, _ = ou.correlation_partielle(td, "Age_dec", v, ["Height", "Weight"])
    r_h, p_h, _ = ou.correlation_partielle(td, "Height", v, ["Age_dec"])
    m = smf.ols(f"Q('{v}_z') ~ Q('Age_dec_z') + Q('Height_z') + Q('Weight_z')", data=z).fit()
    lignes.append({"variable": v,
                   "r partiel âge | taille, poids": round(r_a, 2), "p (âge partiel)": round(p_a, 4),
                   "r partiel taille | âge": round(r_h, 2), "p (taille partielle)": round(p_h, 4),
                   "β âge": round(m.params.iloc[1], 2), "p β âge": round(m.pvalues.iloc[1], 4),
                   "β taille": round(m.params.iloc[2], 2), "p β taille": round(m.pvalues.iloc[2], 4),
                   "β poids": round(m.params.iloc[3], 2), "p β poids": round(m.pvalues.iloc[3], 4),
                   "R² modèle": round(m.rsquared, 2)})
partiel = pd.DataFrame(lignes)
partiel.to_csv(FIG + "p1_Q34_partiel.csv", sep=";", decimal=",", index=False)
print(partiel.to_string())

# Normalisation adimensionnelle des vitesses (Hof 1996) : v / sqrt(g * H)
g = 9.81
VITESSES = ["Vpic_load_AP(m/s)", "Vpic_load_ML(m/s)", "Vpic_unload_ML(m/s)"]
for v in VITESSES:
    td[v.replace("(m/s)", "_adim")] = td[v] / np.sqrt(g * td["Height"] / 100)
print(ou.correlations(td, [v.replace("(m/s)", "_adim") for v in VITESSES], "Age_dec"))
