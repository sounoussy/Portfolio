# -*- coding: utf-8 -*-
"""
Biomécanique de l'initiation de la marche - Partie 2 : effet du TSA (30 TSA, 30 NT)
Auteur : Sounoussy Diallo

Version publique : les données et les identifiants des enfants sont retirés.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import warnings
warnings.filterwarnings("ignore")

import outils_stats as ou
from outils_stats import VARS_APA, VARS_BOS, COULEURS, nom_court

ou.style_graphiques()
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
FIG = "figures/"
os.makedirs(FIG, exist_ok=True)
GR = ["TD", "TSA"]

b = pd.read_excel("donnees/RES_all_cleaned2b.xlsx", sheet_name="All")
a = pd.read_excel("donnees/RES_all_cleaned (1).xlsx", sheet_name="All")
a.columns = a.columns.str.strip()
p1 = pd.read_excel("donnees/RES_all_cleaned (1).xlsx", sheet_name="TD")
p1.columns = p1.columns.str.strip()
print("2b :", b.shape, "| fichier (1) All :", a.shape)
print(b["GROUPE"].value_counts().to_dict())

# Les lignes des deux fichiers correspondent-elles ?
bio = VARS_APA + VARS_BOS
print("Paramètres biomécaniques identiques ligne à ligne :", np.allclose(a[bio].values, b[bio].values))
print("Colonnes différentes entre les deux fichiers :",
      [c for c in b.columns if c in a.columns and not a[c].equals(b[c]) and c != "Score CRR"])

# ===========================================================================
# 2. Données descriptives / Q2.2 – Vérification des données
# ===========================================================================

# 1. Identifiants
print("Identifiants en double :", b["Sujet"].duplicated().sum())

# Correspondance avec les identifiants de la partie 1 (même enfant = mêmes paramètres biomécaniques)
cle = ["TAju(ms)", "TLoad(ms)", "CoP_tot_AP(/Long)"]
p1k = p1[["Sujet"] + cle].copy(); p1k["CoP_tot_AP(/Long)"] = p1k["CoP_tot_AP(/Long)"].round(6)
bk = b[["Sujet"] + cle].copy(); bk["CoP_tot_AP(/Long)"] = bk["CoP_tot_AP(/Long)"].round(6)
corresp = bk.reset_index().merge(p1k, on=cle, how="left", suffixes=("", "_P1")).set_index("index")
print("Enfants TD retrouvés dans la partie 1 :", corresp["Sujet_P1"].notna().sum(), "/ 30")

# 2. Types : 'Score CRR' est lu comme du texte
print("Valeurs de Score CRR :", b["Score CRR"].dropna().unique())
# 3. Âge : même problème de format que dans la partie 1 -> âge décimal depuis AGE_AB du fichier (1)
age_dec = a["AGE_AB"].apply(ou.age_decimal)
print("Écart max |Age - âge décimal| (mois) :", ((b["Age"] - age_dec).abs() * 12).max().round(1))
# 4. Cohérence interne
print("TAju = TLoad + TUnload partout :", (b["TAju(ms)"] == b["TLoad(ms)"] + b["TUnload(ms)"]).all(),
      "| durées <= 0 :", (b[["TAju(ms)", "TLoad(ms)", "TUnload(ms)"]] <= 0).sum().sum())
s = b["Communication"] + b["Inter Sociale Reciproque"]
print("ADOS : Total_Affect social = Communication + ISR :", (s == b["Total_Affect social"])[b["Total_Affect social"].notna()].all(),
      "| totaux manquants mais calculables :", (b["Total_Affect social"].isna() & s.notna()).sum())
print("\nValeurs manquantes par variable (TSA / TD) :")
cols_m = ["Weight", "Height", "QTAC", "TOT", "Communication", "Inter Sociale Reciproque", "Total_Affect social", "Score CRR"]
print(b.groupby("GROUPE")[cols_m].apply(lambda d: d.isna().sum()))

comp = pd.DataFrame({"Sujet": b["Sujet"], "GROUPE": b["GROUPE"], "age": age_dec.round(2),
                     "H_2b": b["Height"], "H_ref": a["Height"], "W_2b": b["Weight"].round(2), "W_ref": a["Weight"]})
lig = []
for g in GR:
    m = comp["GROUPE"] == g
    for version, H, W in [("2b", "H_2b", "W_2b"), ("référence (1)", "H_ref", "W_ref")]:
        d = comp[m]
        lig.append({"groupe": g, "version": version,
                    "r âge-taille": round(d[["age", H]].corr().iloc[0, 1], 2),
                    "r taille-poids": round(d[[H, W]].corr().iloc[0, 1], 2),
                    "n poids mesurés": int(d[W].notna().sum())})
print(pd.DataFrame(lig))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (H, titre) in zip(axes, [("H_2b", "Taille – fichier 2b"), ("H_ref", "Taille – fichier de référence (1)")]):
    for i, g in enumerate(GR):
        d = comp[comp["GROUPE"] == g]
        ax.scatter(d["age"], d[H], s=16, color=COULEURS[i], label=g)
    ax.set_xlabel("Âge (années)"); ax.set_ylabel("Taille (cm)"); ax.set_title(titre); ax.legend()
plt.tight_layout(); plt.savefig(FIG + "p2_controle_taille.png"); plt.close()

df = b.copy()
# Identifiants uniques : on reprend ceux de la partie 1
df["Sujet_orig_2b"] = df["Sujet"]
df.loc[df["GROUPE"] == "TD", "Sujet"] = corresp.loc[df["GROUPE"] == "TD", "Sujet_P1"].values
assert df["Sujet"].is_unique
df["Score CRR"] = pd.to_numeric(df["Score CRR"].astype(str).str.replace("\xa0", "").str.strip(), errors="coerce")
df["Total_Affect social"] = df["Total_Affect social"].fillna(df["Communication"] + df["Inter Sociale Reciproque"])
df["Age_dec"] = age_dec.values
df["Height"] = a["Height"].values
# Deux tailles reprises du fichier 2b (identifiants retirés de la version publique)
TAILLES_2B = []
m = df["Sujet"].isin(TAILLES_2B)
df.loc[m, "Height"] = b.loc[m, "Height"]
df["Weight"] = a["Weight"].values
df["IMC"] = df["Weight"] / (df["Height"] / 100) ** 2
df["Weight_imput"] = df["Weight"].isna()

# Poids ré-imputés (sensibilité uniquement)
mod_w = smf.ols("Weight ~ Height + Age_dec + C(Sexe)", data=df).fit()
print(f"Modèle d'imputation du poids : R² = {mod_w.rsquared:.2f}, n = {int(mod_w.nobs)}")
df["Weight_sens"] = df["Weight"].fillna(mod_w.predict(df))
print("Âge, taille, poids disponibles :", df.groupby("GROUPE")[["Age_dec", "Height", "Weight"]].count().to_dict("index"))

# 5. Valeurs atypiques (par groupe : un enfant TSA peut être atypique par rapport aux TSA)
aty = pd.concat([ou.detecter_atypiques(d.reset_index(drop=True), VARS_APA + ["Height", "IMC"]).assign(groupe=g)
                 for g, d in df.groupby("GROUPE")])
print("Valeurs extrêmes par variable :\n", aty.loc[aty["Tukey 3 IQR (extrême)"], "variable"].value_counts())

# ===========================================================================
# Q2.1 – Appariement des enfants NT et TSA
# ===========================================================================

lig = []
for v, lab in [("Age_dec", "Âge (ans)"), ("Height", "Taille (cm)"), ("Weight", "Poids (kg) – mesurés"),
               ("Weight_sens", "Poids (kg) – avec imputation"), ("IMC", "IMC – mesurés")]:
    x = df.loc[df["GROUPE"] == "TD", v].dropna(); y = df.loc[df["GROUPE"] == "TSA", v].dropna()
    normal = stats.shapiro(x).pvalue > .05 and stats.shapiro(y).pvalue > .05
    if normal:
        p = stats.ttest_ind(x, y, equal_var=stats.levene(x, y).pvalue > .05).pvalue; t = "t"
    else:
        p = stats.mannwhitneyu(x, y).pvalue; t = "Mann-Whitney"
    lig.append({"variable": lab, "n TD": len(x), "n TSA": len(y),
                "TD moy ± ET": f"{x.mean():.1f} ± {x.std():.1f}", "TSA moy ± ET": f"{y.mean():.1f} ± {y.std():.1f}",
                "test": t, "p": round(p, 3), "SMD (TSA - TD)": round(ou.smd(y, x), 2)})
ct = pd.crosstab(df["GROUPE"], df["Sexe"])
p_sexe = stats.fisher_exact(ct.values).pvalue
prop = df.groupby("GROUPE")["Sexe"].apply(lambda s: (s == 2).mean())
lig.append({"variable": "Sexe (% codé 2)", "n TD": 30, "n TSA": 30, "TD moy ± ET": f"{100 * prop['TD']:.0f} %",
            "TSA moy ± ET": f"{100 * prop['TSA']:.0f} %", "test": "Fisher exact", "p": round(p_sexe, 3),
            "SMD (TSA - TD)": round((prop["TSA"] - prop["TD"]) / np.sqrt((prop["TSA"] * (1 - prop["TSA"]) + prop["TD"] * (1 - prop["TD"])) / 2), 2)})
appar = pd.DataFrame(lig)
appar.to_csv(FIG + "p2_Q21_appariement.csv", sep=";", decimal=",", index=False)
print(appar)
print(ct)

# Illustration : appariement optimal 1:1 sur âge + taille (variables disponibles pour tous) – algorithme hongrois
tsa = df[(df["GROUPE"] == "TSA") & df["Height"].notna()].reset_index(drop=True)
nt = df[df["GROUPE"] == "TD"].reset_index(drop=True)
vars_app = ["Age_dec", "Height"]
mu, sd = df[vars_app].mean(), df[vars_app].std()
Zt, Zn = ((tsa[vars_app] - mu) / sd).values, ((nt[vars_app] - mu) / sd).values
D = np.sqrt(((Zt[:, None, :] - Zn[None, :, :]) ** 2).sum(axis=2))     # distances euclidiennes standardisées
i_t, i_n = linear_sum_assignment(D)
paires = pd.DataFrame({"TSA": tsa.loc[i_t, "Sujet"].values, "NT": nt.loc[i_n, "Sujet"].values,
                       "écart âge (mois)": ((tsa.loc[i_t, "Age_dec"].values - nt.loc[i_n, "Age_dec"].values) * 12).round(1),
                       "écart taille (cm)": (tsa.loc[i_t, "Height"].values - nt.loc[i_n, "Height"].values).round(1),
                       "même sexe": tsa.loc[i_t, "Sexe"].values == nt.loc[i_n, "Sexe"].values,
                       "distance": D[i_t, i_n].round(2)})
print(paires[["écart âge (mois)", "écart taille (cm)"]].abs().describe().round(1).loc[["mean", "50%", "max"]])
print("Paires de même sexe :", paires["même sexe"].sum(), "/", len(paires))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, v, lab in zip(axes[:2], ["Age_dec", "Height"], ["Âge (années)", "Taille (cm)"]):
    rng = np.random.default_rng(0)
    for i, g in enumerate(GR):
        d = df.loc[df["GROUPE"] == g, v].dropna()
        ax.boxplot(d, positions=[i], widths=.5, showfliers=False, medianprops=dict(color="#191919"))
        ax.scatter(i + rng.uniform(-.12, .12, len(d)), d, s=14, color=COULEURS[i], alpha=.8, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(GR); ax.set_title(lab)
ax = axes[2]
for _, r in paires.iterrows():
    t = tsa.loc[tsa["Sujet"] == r["TSA"]].iloc[0]; n = nt.loc[nt["Sujet"] == r["NT"]].iloc[0]
    ax.plot([n["Age_dec"], t["Age_dec"]], [n["Height"], t["Height"]], color="#9c9c9c", lw=.8)
ax.scatter(nt["Age_dec"], nt["Height"], s=16, color=COULEURS[0], label="TD", zorder=3)
ax.scatter(tsa["Age_dec"], tsa["Height"], s=16, color=COULEURS[1], label="TSA", zorder=3)
ax.set_xlabel("Âge (années)"); ax.set_ylabel("Taille (cm)"); ax.set_title("Paires optimales (âge + taille)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG + "p2_Q21_appariement.png"); plt.close()

# ===========================================================================
# Q2.3 – Tableaux et graphiques descriptifs
# ===========================================================================

desc = ou.tableau_descriptif(df, ["Age_dec", "Height", "Weight", "IMC"] + VARS_APA + VARS_BOS, par="GROUPE")
desc.to_csv(FIG + "p2_tableau_descriptif.csv", sep=";", decimal=",")
print(desc.to_string())

SRS = ["AWR", "COG", "COM", "MOT", "RRB", "SCI", "TOT"]
ADOS = ["Communication", "Inter Sociale Reciproque", "Total_Affect social", "Score CRR"]
print(ou.tableau_descriptif(df[df["GROUPE"] == "TSA"], SRS + ADOS, decimales=1))

def boites(df, variables, fichier, groupe, ordre, ncol=5, titre=None):
    nrow = int(np.ceil(len(variables) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel(); rng = np.random.default_rng(0)
    for ax, v in zip(axes, variables):
        data = [df.loc[df[groupe] == g, v].dropna() for g in ordre]
        bp = ax.boxplot(data, widths=.5, showfliers=False, patch_artist=True, medianprops=dict(color="#191919", lw=1.5))
        for i, (bx, d) in enumerate(zip(bp["boxes"], data)):
            bx.set(facecolor="white", edgecolor="#666")
            ax.scatter(i + 1 + rng.uniform(-.12, .12, len(d)), d, s=14, color=COULEURS[i], alpha=.8, zorder=3)
        ax.set_xticks(range(1, len(ordre) + 1)); ax.set_xticklabels(ordre, fontsize=7); ax.set_title(nom_court(v))
    for ax in axes[len(variables):]:
        ax.axis("off")
    if titre: fig.suptitle(titre, y=1.0)
    plt.tight_layout(); plt.savefig(FIG + fichier, bbox_inches="tight"); plt.close()

boites(df, VARS_APA + VARS_BOS, "p2_descriptif_boites.png", "GROUPE", GR, titre="Paramètres de l'initiation de la marche : TD vs TSA")

# ===========================================================================
# 3. Effet du TSA / Q3.1 – Comparaison TD / TSA
# ===========================================================================

res = ou.comparer_deux_groupes(df, VARS_APA, "GROUPE", ordre=GR)
res.to_csv(FIG + "p2_Q31_tests.csv", sep=";", decimal=",", index=False)
print(res.to_string())

# Sensibilité : retrait des valeurs extrêmes (> 3 IQR, par groupe) puis Mann-Whitney pour tous
df_s = df.copy()
for g in GR:
    m = df_s["GROUPE"] == g
    for v in VARS_APA:
        q1, q3 = df_s.loc[m, v].quantile([.25, .75]); iqr = q3 - q1
        df_s.loc[m & ((df_s[v] < q1 - 3 * iqr) | (df_s[v] > q3 + 3 * iqr)), v] = np.nan
lig = []
for v in VARS_APA:
    x = df_s.loc[df_s["GROUPE"] == "TD", v].dropna(); y = df_s.loc[df_s["GROUPE"] == "TSA", v].dropna()
    u = stats.mannwhitneyu(x, y)
    m = smf.ols(f"Q('{v}') ~ C(GROUPE) + Age_dec + Height + C(Sexe)", data=df).fit()
    lig.append({"variable": v, "n retirés": 60 - len(x) - len(y), "p Mann-Whitney (sans extrêmes)": round(u.pvalue, 4),
                "effet TSA ajusté (ANCOVA)": float(f"{m.params['C(GROUPE)[T.TSA]']:.3g}"),
                "p groupe (ANCOVA âge + taille + sexe)": round(m.pvalues["C(GROUPE)[T.TSA]"], 4)})
sens = pd.DataFrame(lig)
sens["p MW ajusté (Holm)"] = multipletests(sens["p Mann-Whitney (sans extrêmes)"], method="holm")[1].round(4)
print(sens.to_string())

boites(df, VARS_APA, "p2_Q31_boites.png", "GROUPE", GR, titre="Paramètres d'anticipation : TD vs TSA")

# Synthèse : tailles d'effet standardisées (g de Hedges TSA - TD) avec IC 95 % approximatif
g_tab = []
for v in VARS_APA:
    x = df.loc[df["GROUPE"] == "TSA", v]; y = df.loc[df["GROUPE"] == "TD", v]
    g_ = ou.hedges_g(x, y); se = np.sqrt((len(x) + len(y)) / (len(x) * len(y)) + g_ ** 2 / (2 * (len(x) + len(y))))
    g_tab.append((v, g_, se))
fig, ax = plt.subplots(figsize=(6, 4.5))
for i, (v, g_, se) in enumerate(g_tab):
    ax.errorbar(g_, i, xerr=1.96 * se, fmt="o", color=COULEURS[1], ms=5, capsize=2)
ax.axvline(0, color="#666", lw=1)
ax.set_yticks(range(len(g_tab))); ax.set_yticklabels([nom_court(v) for v, _, _ in g_tab]); ax.invert_yaxis()
ax.set_xlabel("g de Hedges (TSA − TD) et IC 95 %"); ax.set_title("Taille de l'effet du TSA par paramètre")
plt.tight_layout(); plt.savefig(FIG + "p2_Q31_tailles_effet.png"); plt.close()

# ===========================================================================
# Q3.2 – Lien entre troubles de l'anticipation et scores d'autisme (SRS, ADOS)
# ===========================================================================

tsa_df = df[df["GROUPE"] == "TSA"]
SCORES = SRS + ADOS
rho = pd.DataFrame(index=VARS_APA, columns=SCORES, dtype=float); pv = rho.copy(); nn = rho.copy()
for v in VARS_APA:
    for s_ in SCORES:
        d = tsa_df[[v, s_]].dropna()
        r_, p_ = stats.spearmanr(d[v], d[s_]); rho.loc[v, s_] = r_; pv.loc[v, s_] = p_; nn.loc[v, s_] = len(d)
q = pd.DataFrame(multipletests(pv.values.ravel(), method="fdr_bh")[1].reshape(pv.shape), index=pv.index, columns=pv.columns)
print("n par corrélation :", int(nn.values.min()), "à", int(nn.values.max()))
print("Corrélations avec p < 0,05 (non corrigé) :", int((pv < .05).sum().sum()), "/", pv.size,
      f"(≈ {0.05 * pv.size:.0f} attendues par hasard) | q (FDR) < 0,05 :", int((q < .05).sum().sum()))
tab = (rho.stack().rename("rho").to_frame().join(pv.stack().rename("p")).join(q.stack().rename("q (FDR)"))
       .reset_index().rename(columns={"level_0": "paramètre", "level_1": "score"}))
tab = tab[tab["p"] < .05].sort_values("p").round(3)
tab.to_csv(FIG + "p2_Q32_correlations_significatives.csv", sep=";", decimal=",", index=False)
print(tab.to_string())

fig, ax = plt.subplots(figsize=(9, 6))
annot = rho.round(2).astype(str) + np.where(q < .05, "**", np.where(pv < .05, "*", ""))
sns.heatmap(rho.astype(float), cmap="RdBu_r", vmin=-.7, vmax=.7, center=0, annot=annot, fmt="", annot_kws={"size": 6.5},
            yticklabels=[nom_court(v) for v in VARS_APA], ax=ax, cbar_kws={"label": "rho de Spearman"})
ax.set_title("Paramètres d'anticipation × scores SRS / ADOS (TSA)\n* p < 0,05 non corrigé ; ** q FDR < 0,05")
plt.tight_layout(); plt.savefig(FIG + "p2_Q32_heatmap.png"); plt.close()

top = tab.head(6)
fig, axes = plt.subplots(2, 3, figsize=(10, 6)); axes = axes.ravel()
for ax, (_, r_) in zip(axes, top.iterrows()):
    d = tsa_df[[r_["score"], r_["paramètre"]]].dropna()
    ax.scatter(d[r_["score"]], d[r_["paramètre"]], s=18, color=COULEURS[1])
    bb, aa = np.polyfit(d[r_["score"]], d[r_["paramètre"]], 1); xs = np.linspace(d[r_["score"]].min(), d[r_["score"]].max(), 20)
    ax.plot(xs, aa + bb * xs, color="#191919", lw=1.1)
    ax.set_xlabel(r_["score"]); ax.set_ylabel(nom_court(r_["paramètre"]))
    ax.set_title(f"rho = {r_['rho']:.2f}, p = {r_['p']:.3f}, q = {r_['q (FDR)']:.2f}", fontsize=8)
for ax in axes[len(top):]:
    ax.axis("off")
plt.tight_layout(); plt.savefig(FIG + "p2_Q32_nuages.png"); plt.close()

# Contrôle de l'âge pour ces associations
for _, r_ in top.iterrows():
    r_p, p_p, n_ = ou.correlation_partielle(tsa_df, r_["score"], r_["paramètre"], ["Age_dec"], methode="spearman")
    print(f"{r_['paramètre']:22s} ~ {r_['score']:25s}: rho partiel (âge contrôlé) = {r_p:.2f}, p = {p_p:.3f}")

# ===========================================================================
# Q3.3 – Existe-t-il des groupes (« clusters ») d'enfants aux profils d'anticipation similaires ?
# ===========================================================================

VARS_CL = [v for v in VARS_APA if v != "TAju(ms)"]
X = StandardScaler().fit_transform(df[VARS_CL])
pca = PCA().fit(X)
expl = pd.Series(pca.explained_variance_ratio_, index=[f"CP{i+1}" for i in range(len(VARS_CL))])
print("Variance expliquée cumulée :", (expl.cumsum() * 100).round(1).head(5).to_dict())
charges = pd.DataFrame(pca.components_[:3].T, index=VARS_CL, columns=["CP1", "CP2", "CP3"]).round(2)
print(charges.to_string())

sil = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    sil[f"k-means k={k}"] = silhouette_score(X, km.labels_)
Zl = linkage(X, method="ward")
for k in range(2, 7):
    sil[f"Ward k={k}"] = silhouette_score(X, fcluster(Zl, k, criterion="maxclust"))
sil = pd.Series(sil).round(3)
print(sil.to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
dendrogram(Zl, ax=axes[0], labels=df["GROUPE"].values, leaf_font_size=5, color_threshold=None, above_threshold_color="#666")
axes[0].set_title("Classification hiérarchique (Ward)"); axes[0].set_ylabel("Distance (Ward)")
ks = range(2, 7)
axes[1].plot(ks, [sil[f"k-means k={k}"] for k in ks], "o-", color=COULEURS[0], label="k-means")
axes[1].plot(ks, [sil[f"Ward k={k}"] for k in ks], "s-", color=COULEURS[1], label="Ward")
axes[1].set_xlabel("Nombre de clusters k"); axes[1].set_ylabel("Silhouette moyenne"); axes[1].legend(); axes[1].set_title("Choix de k")
plt.tight_layout(); plt.savefig(FIG + "p2_Q33_dendrogramme_silhouette.png"); plt.close()

K = int(max(range(2, 7), key=lambda k: sil[f"k-means k={k}"]))   # k retenu = meilleure silhouette k-means
km = KMeans(n_clusters=K, n_init=50, random_state=0).fit(X)
df["cluster_km"] = km.labels_ + 1
df["cluster_ward"] = fcluster(Zl, K, criterion="maxclust")
print(f"k retenu = {K} | accord k-means / Ward (ARI) = {adjusted_rand_score(df['cluster_km'], df['cluster_ward']):.2f}")
ctab = pd.crosstab(df["cluster_km"], df["GROUPE"], margins=True)
print(ctab)
tab_ = pd.crosstab(df["cluster_km"], df["GROUPE"]).values
p_cl = stats.fisher_exact(tab_).pvalue if tab_.shape == (2, 2) else stats.chi2_contingency(tab_).pvalue
print(f"Association cluster × diagnostic : p = {p_cl:.3f} | ARI cluster/diagnostic = {adjusted_rand_score(df['GROUPE'], df['cluster_km']):.2f}")
profil = pd.DataFrame(X, columns=VARS_CL).groupby(df["cluster_km"].values).mean().T.round(2)
profil.columns = [f"cluster {c} (n={int((df['cluster_km'] == c).sum())})" for c in profil.columns]
print(profil.to_string())

proj = pca.transform(X)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
mk = {"TD": "o", "TSA": "^"}
for c in sorted(df["cluster_km"].unique()):
    for g in GR:
        m = (df["cluster_km"] == c).values & (df["GROUPE"] == g).values
        axes[0].scatter(proj[m, 0], proj[m, 1], marker=mk[g], s=30, color=COULEURS[(c - 1) % len(COULEURS)],
                        edgecolor="white", lw=.5, label=f"cluster {c} – {g}")
axes[0].set_xlabel(f"CP1 ({expl.iloc[0]*100:.0f} %)"); axes[0].set_ylabel(f"CP2 ({expl.iloc[1]*100:.0f} %)")
axes[0].set_title("Enfants dans le plan de l'ACP\n(couleur = cluster, forme = diagnostic)"); axes[0].legend(fontsize=7)
sns.heatmap(profil, cmap="RdBu_r", center=0, vmin=-1.5, vmax=1.5, annot=True, fmt=".2f", annot_kws={"size": 7},
            yticklabels=[nom_court(v) for v in VARS_CL], ax=axes[1], cbar_kws={"label": "moyenne des z-scores"})
axes[1].set_title("Profil moyen de chaque cluster")
plt.tight_layout(); plt.savefig(FIG + "p2_Q33_clusters.png"); plt.close()

# Les clusters diffèrent-ils sur les scores cliniques chez les TSA ?
lig = []
for s_ in ["TOT", "Total_Affect social", "Score CRR", "QTAC"]:
    groupes = [d[s_].dropna() for _, d in tsa_df.assign(cl=df.loc[tsa_df.index, "cluster_km"]).groupby("cl")]
    groupes = [g_ for g_ in groupes if len(g_) >= 2]
    if len(groupes) >= 2:
        p_ = stats.kruskal(*groupes).pvalue if len(groupes) > 2 else stats.mannwhitneyu(*groupes).pvalue
        lig.append({"score": s_, **{f"médiane cl.{i+1}": g_.median() for i, g_ in enumerate(groupes)}, "p": round(p_, 3)})
print(pd.DataFrame(lig))
