"""
Fonctions utilitaires communes aux deux parties de l'étude de cas
« Initiation de la marche chez l'enfant NT / TSA ».

Bibliothèques (toutes incluses dans Anaconda) :
    numpy, pandas, scipy.stats, statsmodels, matplotlib, seaborn, scikit-learn
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
# Paramètres d'anticipation (ajustements posturaux anticipés, APA)
VARS_APA = [
    "TAju(ms)", "TLoad(ms)", "TUnload(ms)",
    "CoP_tot_AP(/Long)", "CoP_tot_ML(/Larg)",
    "CoP_loadAP(/Long)", "CoP_load_ML(/Larg)", "CoP_unload_ML(/Larg)",
    "Vpic_load_AP(m/s)", "Vpic_load_ML(m/s)", "Vpic_unload_ML(m/s)",
    "MOS_AP_FOcr(/Long)", "MOS_ML_FOcr(/Larg)",
]
VARS_BOS = ["BOS_AP_Init(m)", "BOS_ML_Init(m)"]
VARS_EXE = ["TExe(ms)", "TPas(ms)"]

# Palette (validée daltonisme, ordre fixe) : bleu, orange, vert d'eau
COULEURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ALPHA = 0.05


def style_graphiques():
    """Style sobre et lisible pour tous les graphiques."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
    })


# ---------------------------------------------------------------------------
# Âge
# ---------------------------------------------------------------------------
def age_decimal(x):
    """Convertit un âge saisi en « années.mois » (ex. 10.11 = 10 ans 11 mois,
    6.09 = 6 ans 9 mois, 6.1 = 6.10 = 6 ans 10 mois) en années décimales.
    Les valeurs ayant plus de deux décimales (ex. 11.698836) sont considérées
    comme déjà décimales (calculées à partir des dates de naissance)."""
    if pd.isna(x):
        return np.nan
    deux_decimales = abs(x * 100 - round(x * 100)) < 1e-6
    if deux_decimales:
        annees = int(np.floor(x))
        mois = int(round((x - annees) * 100))
        if mois <= 11:
            return annees + mois / 12
    return float(x)


# ---------------------------------------------------------------------------
# Descriptif / anomalies
# ---------------------------------------------------------------------------
def tableau_descriptif(df, variables, par=None, decimales=3):
    """Moyenne ± ET, médiane [Q1 ; Q3], min-max, CV, p de Shapiro-Wilk."""
    def _desc(s):
        s = s.dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        p_sw = stats.shapiro(s).pvalue if len(s) >= 3 else np.nan
        return pd.Series({
            "n": len(s),
            "moyenne": s.mean(), "ET": s.std(ddof=1),
            "médiane": s.median(), "Q1": q1, "Q3": q3,
            "min": s.min(), "max": s.max(),
            "CV (%)": 100 * s.std(ddof=1) / abs(s.mean()) if s.mean() != 0 else np.nan,
            "p Shapiro": p_sw,
        })
    if par is None:
        out = pd.DataFrame({v: _desc(df[v]) for v in variables}).T
    else:
        out = pd.concat({g: pd.DataFrame({v: _desc(d[v]) for v in variables}).T
                         for g, d in df.groupby(par, observed=True)}, axis=0)
    return out.round(decimales)


def detecter_atypiques(df, variables, id_col="Sujet", seuil_mad=3.5):
    """Repère les valeurs atypiques avec deux règles complémentaires :
    - règle de Tukey (au-delà de Q1 - 1.5 IQR / Q3 + 1.5 IQR ; « extrême » à 3 IQR),
    - z robuste fondé sur la médiane et la MAD (|z| > 3.5, Iglewicz & Hoaglin 1993)."""
    lignes = []
    for v in variables:
        s = df[v]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        med = s.median()
        mad = stats.median_abs_deviation(s.dropna(), scale="normal")
        for i, x in s.items():
            if pd.isna(x):
                continue
            z = (x - med) / mad if mad > 0 else np.nan
            tukey = x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr
            extreme = x < q1 - 3 * iqr or x > q3 + 3 * iqr
            if tukey or abs(z) > seuil_mad:
                lignes.append({"Sujet": df.loc[i, id_col], "variable": v,
                               "valeur": round(x, 4), "z robuste": round(z, 2),
                               "Tukey 1.5 IQR": tukey, "Tukey 3 IQR (extrême)": extreme})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# Tailles d'effet
# ---------------------------------------------------------------------------
def hedges_g(x, y):
    x, y = np.asarray(x), np.asarray(y)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    d = (x.mean() - y.mean()) / sp
    return d * (1 - 3 / (4 * (nx + ny) - 9))


def rang_biserial(u, nx, ny):
    """Corrélation rang-bisériale à partir du U de Mann-Whitney (de x)."""
    return 2 * u / (nx * ny) - 1


def smd(x, y):
    """Différence moyenne standardisée (utilisée pour juger un appariement)."""
    x, y = pd.Series(x).dropna(), pd.Series(y).dropna()
    return (x.mean() - y.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)


# ---------------------------------------------------------------------------
# Comparaison de deux groupes
# ---------------------------------------------------------------------------
def comparer_deux_groupes(df, variables, groupe, ordre=None, alpha=ALPHA,
                          correction="holm"):
    """Pour chaque variable : vérification des conditions puis choix du test.
    - normalité de chaque groupe : Shapiro-Wilk,
    - égalité des variances : Levene (centrée sur la médiane = Brown-Forsythe),
    - normalité OK et variances égales -> t de Student ;
      normalité OK et variances différentes -> t de Welch ;
      normalité rejetée dans au moins un groupe -> U de Mann-Whitney.
    Les p-valeurs sont ensuite corrigées pour comparaisons multiples (Holm)."""
    ordre = ordre or sorted(df[groupe].dropna().unique())
    g1, g2 = ordre
    res = []
    for v in variables:
        x = df.loc[df[groupe] == g1, v].dropna()
        y = df.loc[df[groupe] == g2, v].dropna()
        p_sw1, p_sw2 = stats.shapiro(x).pvalue, stats.shapiro(y).pvalue
        p_lev = stats.levene(x, y, center="median").pvalue
        normal = (p_sw1 > alpha) and (p_sw2 > alpha)
        if normal and p_lev > alpha:
            t = stats.ttest_ind(x, y, equal_var=True)
            test, stat, p, es, es_nom = "t de Student", t.statistic, t.pvalue, hedges_g(x, y), "g de Hedges"
        elif normal:
            t = stats.ttest_ind(x, y, equal_var=False)
            test, stat, p, es, es_nom = "t de Welch", t.statistic, t.pvalue, hedges_g(x, y), "g de Hedges"
        else:
            u = stats.mannwhitneyu(x, y, alternative="two-sided")
            test, stat, p = "Mann-Whitney", u.statistic, u.pvalue
            es, es_nom = rang_biserial(u.statistic, len(x), len(y)), "r rang-bisérial"
        res.append({
            "variable": v,
            f"{g1} moy ± ET": f"{x.mean():.3g} ± {x.std():.2g}",
            f"{g2} moy ± ET": f"{y.mean():.3g} ± {y.std():.2g}",
            f"{g1} méd [IQR]": f"{x.median():.3g} [{x.quantile(.25):.3g} ; {x.quantile(.75):.3g}]",
            f"{g2} méd [IQR]": f"{y.median():.3g} [{y.quantile(.25):.3g} ; {y.quantile(.75):.3g}]",
            f"p SW {g1}": round(p_sw1, 3), f"p SW {g2}": round(p_sw2, 3),
            "p Levene": round(p_lev, 3), "test": test,
            "statistique": round(stat, 3), "p": p,
            "taille d'effet": round(es, 2), "type d'effet": es_nom,
        })
    out = pd.DataFrame(res)
    out[f"p ajusté ({correction})"] = multipletests(out["p"], method=correction)[1]
    out["p"] = out["p"].round(4)
    out[f"p ajusté ({correction})"] = out[f"p ajusté ({correction})"].round(4)
    return out


# ---------------------------------------------------------------------------
# Comparaison de trois groupes (ou plus)
# ---------------------------------------------------------------------------
def comparer_k_groupes(df, variables, groupe, ordre=None, alpha=ALPHA, correction="holm"):
    """Pour chaque variable :
    - normalité des résidus de l'ANOVA (Shapiro-Wilk) + Levene,
    - conditions OK -> ANOVA à un facteur (+ post-hoc de Tukey HSD),
    - résidus normaux mais variances inégales -> ANOVA de Welch (+ t de Welch par paires, Holm),
    - résidus non normaux -> Kruskal-Wallis (+ Mann-Whitney par paires, Holm).
    Tailles d'effet : eta² (ANOVA) ou epsilon² (Kruskal-Wallis)."""
    ordre = ordre or sorted(df[groupe].dropna().unique())
    res, posthoc = [], []
    for v in variables:
        d = df[[v, groupe]].dropna()
        echant = [d.loc[d[groupe] == g, v] for g in ordre]
        resid = np.concatenate([e - e.mean() for e in echant])
        p_sw = stats.shapiro(resid).pvalue
        p_lev = stats.levene(*echant, center="median").pvalue
        n = len(d)
        k = len(ordre)
        if p_sw > alpha and p_lev > alpha:
            f = stats.f_oneway(*echant)
            test, stat, p = "ANOVA", f.statistic, f.pvalue
            ss_tot = ((d[v] - d[v].mean()) ** 2).sum()
            ss_b = sum(len(e) * (e.mean() - d[v].mean()) ** 2 for e in echant)
            es, es_nom = ss_b / ss_tot, "eta²"
            tk = stats.tukey_hsd(*echant)
            for i in range(k):
                for j in range(i + 1, k):
                    posthoc.append({"variable": v, "comparaison": f"{ordre[i]} vs {ordre[j]}",
                                    "méthode": "Tukey HSD", "p ajusté": round(tk.pvalue[i, j], 4)})
        elif p_sw > alpha:
            w = anova_oneway([e.values for e in echant], use_var="unequal")
            test, stat, p = "ANOVA de Welch", w.statistic, w.pvalue
            ss_tot = ((d[v] - d[v].mean()) ** 2).sum()
            ss_b = sum(len(e) * (e.mean() - d[v].mean()) ** 2 for e in echant)
            es, es_nom = ss_b / ss_tot, "eta²"
            pv, comp = [], []
            for i in range(k):
                for j in range(i + 1, k):
                    pv.append(stats.ttest_ind(echant[i], echant[j], equal_var=False).pvalue)
                    comp.append(f"{ordre[i]} vs {ordre[j]}")
            for c, pa in zip(comp, multipletests(pv, method=correction)[1]):
                posthoc.append({"variable": v, "comparaison": c,
                                "méthode": "t de Welch + Holm", "p ajusté": round(pa, 4)})
        else:
            h = stats.kruskal(*echant)
            test, stat, p = "Kruskal-Wallis", h.statistic, h.pvalue
            es, es_nom = (h.statistic - k + 1) / (n - k), "epsilon²"
            pv, comp = [], []
            for i in range(k):
                for j in range(i + 1, k):
                    pv.append(stats.mannwhitneyu(echant[i], echant[j]).pvalue)
                    comp.append(f"{ordre[i]} vs {ordre[j]}")
            for c, pa in zip(comp, multipletests(pv, method=correction)[1]):
                posthoc.append({"variable": v, "comparaison": c,
                                "méthode": "Mann-Whitney + Holm", "p ajusté": round(pa, 4)})
        ligne = {"variable": v}
        for g, e in zip(ordre, echant):
            ligne[f"{g} moy ± ET"] = f"{e.mean():.3g} ± {e.std():.2g}"
        ligne.update({"p SW résidus": round(p_sw, 3), "p Levene": round(p_lev, 3),
                      "test": test, "statistique": round(stat, 3), "p": p,
                      "taille d'effet": round(es, 3), "type d'effet": es_nom})
        res.append(ligne)
    out = pd.DataFrame(res)
    out[f"p ajusté ({correction})"] = multipletests(out["p"], method=correction)[1].round(4)
    out["p"] = out["p"].round(4)
    return out, pd.DataFrame(posthoc)


# ---------------------------------------------------------------------------
# Corrélations / régression
# ---------------------------------------------------------------------------
def correlations(df, variables, x, alpha=ALPHA, correction="holm"):
    """Corrélation de chaque variable avec x (Pearson ET Spearman) + régression
    linéaire simple (pente, R², normalité des résidus).
    Coefficient retenu : Pearson si les résidus de la régression sont compatibles
    avec la normalité (Shapiro-Wilk) ; Spearman sinon (relation monotone, robuste
    aux valeurs extrêmes). La distribution de x elle-même (ici l'âge, fixé par le
    recrutement) n'a pas besoin d'être normale."""
    res = []
    for v in variables:
        d = df[[x, v]].dropna()
        r, p_r = stats.pearsonr(d[x], d[v])
        rho, p_rho = stats.spearmanr(d[x], d[v])
        mod = sm.OLS(d[v], sm.add_constant(d[x])).fit()
        p_sw = stats.shapiro(mod.resid).pvalue
        retenu = "Pearson" if p_sw > alpha else "Spearman"
        res.append({"variable": v, "n": len(d),
                    "r Pearson": round(r, 3), "p Pearson": round(p_r, 4),
                    "rho Spearman": round(rho, 3), "p Spearman": round(p_rho, 4),
                    "pente (par unité de x)": float(f"{mod.params[x]:.3g}"),
                    "R²": round(mod.rsquared, 3), "p SW résidus": round(p_sw, 3),
                    "retenu": retenu, "p": p_r if retenu == "Pearson" else p_rho})
    out = pd.DataFrame(res)
    out[f"p retenu ajusté ({correction})"] = multipletests(out["p"], method=correction)[1].round(4)
    return out.drop(columns="p")


def correlation_partielle(df, x, y, covariables, methode="pearson"):
    """Corrélation partielle entre x et y en contrôlant les covariables
    (méthode des résidus). Retourne r, p (ddl = n - 2 - nb covariables)."""
    d = df[[x, y] + covariables].dropna()
    Z = sm.add_constant(d[covariables])
    rx = sm.OLS(d[x], Z).fit().resid
    ry = sm.OLS(d[y], Z).fit().resid
    if methode == "spearman":
        rx, ry = stats.rankdata(rx), stats.rankdata(ry)
    r = np.corrcoef(rx, ry)[0, 1]
    ddl = len(d) - 2 - len(covariables)
    t = r * np.sqrt(ddl / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), ddl)
    return r, p, len(d)


def vif(df, colonnes):
    X = sm.add_constant(df[colonnes].dropna())
    return pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                     index=colonnes, name="VIF").round(2)


def nom_court(v):
    """Nom de variable lisible pour les graphiques."""
    return v.replace("(/Long)", " (/L)").replace("(/Larg)", " (/l)")
