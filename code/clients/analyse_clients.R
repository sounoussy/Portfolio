# Analyse d'un portefeuille de clients bancaires
# Auteur : Sounoussy Diallo
# Usage : Rscript analyse_clients.R Bancaire1.txt
# Le fichier de données n'est pas publié. Seul R de base est nécessaire.

args    <- commandArgs(trailingOnly = TRUE)
fichier <- if (length(args)) args[1] else "Bancaire1.txt"
dir.create("figures", showWarnings = FALSE)
BLEU <- "#1d5f96"; CLAIR <- "#8fc7ff"; ROUGE <- "#d9573f"

figure <- function(nom, largeur = 1600, hauteur = 900, code) {
  png(file.path("figures", nom), largeur, hauteur, res = 200)
  par(mar = c(4.2, 4.6, 2.2, 1), las = 1, bty = "l", cex.main = 1, family = "sans")
  code
  invisible(dev.off())
}
titre <- function(x) cat("\n=====", x, "=====\n")

# 1. Import et préparation ----------------------------------------------------
brut <- read.csv2(fichier, fileEncoding = "latin1", stringsAsFactors = FALSE)
names(brut) <- c("csp", "sitfam", "age", "nb_av", "mt_av", "nbcont", "dav",
                 "nb_dav", "flux", "nb_pel", "pel", "auto", "habitat")

titre("Contrôles")
cat("Clients :", nrow(brut), "| valeurs manquantes :", sum(is.na(brut)), "\n")
cat("Lettre O saisie à la place de 0 :", sum(brut$nb_av == "O"), "\n")
brut$nb_av <- as.integer(sub("O", "0", brut$nb_av))
cat("Aucun contrat mais un montant :", sum(brut$nb_av == 0 & brut$mt_av > 0),
    "| contrat sans montant :", sum(brut$nb_av > 0 & brut$mt_av == 0), "\n")

# Table INCIDENTS : clients dont NBCONT est négatif
INCIDENTS <- subset(brut, nbcont < 0)
cat("INCIDENTS :", nrow(INCIDENTS), "clients\n")

# Nouvelle base : sans les 2 agriculteurs, avec les variables regroupées
base <- subset(brut, csp != "agri")
base$SITFAM2 <- ifelse(base$sitfam %in% c("marie", "concub"), "couple",
                ifelse(base$sitfam == "celib", "célibataire",
                ifelse(base$sitfam == "veuf", "veuf", "séparé")))
base$SITFAM2 <- factor(base$SITFAM2, c("célibataire", "couple", "séparé", "veuf"))
base$SITFAM3 <- factor(ifelse(base$SITFAM2 == "couple", "couple", "seul"), c("couple", "seul"))
base$NBDAV2  <- factor(ifelse(base$nb_dav >= 4, "4+", base$nb_dav), c("1", "2", "3", "4+"))
base$NBAV <- factor(ifelse(base$nb_av >= 2, "2+", base$nb_av), c("0", "1", "2+"))
cat("Base d'analyse :", nrow(base), "clients\n")
print(table(base$SITFAM2)); print(table(base$SITFAM3)); print(table(base$NBDAV2))

# Statistiques descriptives, intervalle de confiance à 95 % et normalité
descriptif <- function(x) {
  ic <- t.test(x)$conf.int
  c(n = length(x), moyenne = mean(x), ic_bas = ic[1], ic_haut = ic[2], ecart_type = sd(x),
    min = min(x), q1 = unname(quantile(x, .25)), mediane = median(x),
    q3 = unname(quantile(x, .75)), max = max(x), p_shapiro = shapiro.test(x)$p.value)
}

# Médiane avec intervalle de confiance à 95 % (rangs, loi binomiale) : aucune
# hypothèse de normalité, et les très fortes sommes n'ont pas d'effet.
mediane_ic <- function(x) {
  x <- sort(x); n <- length(x); k <- max(qbinom(.025, n, .5), 1)
  c(n = n, mediane = median(x), bas = x[k], haut = x[n - k + 1],
    q1 = unname(quantile(x, .25)), q3 = unname(quantile(x, .75)))
}

# 1 bis. Examen des données avant tout test --------------------------------------
titre("Zéros, fortes sommes et valeurs isolées")
montants <- c(dav = "Encours DAV", flux = "Flux créditeurs", mt_av = "Assurance-vie", pel = "Encours PEL")
examen <- t(sapply(names(montants), function(v) {
  x <- base[[v]]; p <- x[x > 0]; l <- log10(p); q <- quantile(x, c(.25, .75))
  c(zeros = sum(x == 0), negatifs = sum(x < 0), moyenne = mean(x), mediane = median(x),
    mediane_positifs = median(p), max = max(x),
    hors_moustaches = sum(x > q[2] + 1.5 * diff(q) | x < q[1] - 1.5 * diff(q)),
    # Sur l'échelle logarithmique : une forte somme est-elle vraiment isolée ?
    trop_hautes_log = sum((l - median(l)) / mad(l) > 3.5),
    part_top5 = 100 * sum(head(sort(x, decreasing = TRUE), round(.05 * length(x)))) / sum(x))
}))
print(round(examen, 1))
cat("DAV les plus bas :", head(sort(base$dav), 4), "\n")

# Quasi-doublons : fiches identiques sur les quatre montants, tous positifs
cle <- with(base, paste(dav, flux, mt_av, pel))
double <- base$dav != 0 & base$flux > 0 & (duplicated(cle) | duplicated(cle, fromLast = TRUE))
print(base[double, ])

# Aucun client n'est retiré pour une somme élevée. « suspect » sert seulement à
# vérifier que les conclusions tiennent sans la fiche en double et sans le DAV isolé.
base$suspect <- (base$dav != 0 & base$flux > 0 & duplicated(cle)) | base$dav < -100000
verif <- subset(base, !suspect)
cat("Clients écartés pour la vérification :", sum(base$suspect), "\n")

figure("examen.png", 1700, 1150, {
  par(mfrow = c(2, 2), mar = c(4, 4, 2.4, 1))
  for (v in names(montants)) {
    p <- base[[v]][base[[v]] > 0]
    hist(log10(p), breaks = seq(0, 7, .25), col = CLAIR, border = "white", xaxt = "n", xlim = c(1, 7),
         xlab = "Montant positif (échelle logarithmique)", ylab = "Clients",
         main = sprintf("%s (%d zéros)", montants[v], sum(base[[v]] == 0)))
    axis(1, c(1, 3, 5, 7), c("10", "1 000", "100 000", "10 M"), cex.axis = .8)
    abline(v = log10(median(p)), col = ROUGE, lwd = 2)
  }
})

# 2. Âge selon la situation familiale ------------------------------------------
titre("Âge selon SITFAM2")
print(signif(do.call(rbind, tapply(base$age, base$SITFAM2, descriptif)), 5))
print(kruskal.test(age ~ SITFAM2, data = base))
print(do.call(rbind, tapply(base$age, base$SITFAM2, mediane_ic)))
print(pairwise.wilcox.test(base$age, base$SITFAM2, p.adjust.method = "holm", exact = FALSE))
figure("age_sitfam2.png", 1700, 1100, {
  par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
  for (g in levels(base$SITFAM2)) {
    x <- base$age[base$SITFAM2 == g]
    hist(x, breaks = seq(15, 95, 5), col = CLAIR, border = "white", xlab = "Âge", ylab = "Clients",
         main = sprintf("%s (n = %d)", g, length(x)))
    abline(v = median(x), col = ROUGE, lwd = 2)
  }
})

# 3. Montant d'assurance-vie ----------------------------------------------------
titre("Montant d'assurance-vie, tous les clients")
print(signif(descriptif(base$mt_av), 6))
cat("Clients sans montant :", sum(base$mt_av == 0), "soit", round(100 * mean(base$mt_av == 0), 1), "%\n")
titre("Montant d'assurance-vie, clients détenteurs")
print(signif(descriptif(base$mt_av[base$mt_av > 0]), 6))
print(mediane_ic(base$mt_av[base$mt_av > 0]))
cat("Part de détenteurs :\n"); print(100 * prop.test(sum(base$mt_av > 0), nrow(base))$conf.int)
titre("Montant médian des détenteurs selon SITFAM2")
det <- subset(base, mt_av > 0)
print(do.call(rbind, tapply(det$mt_av, det$SITFAM2, mediane_ic)))
print(kruskal.test(mt_av ~ SITFAM2, data = det))
trie <- sort(base$mt_av, decreasing = TRUE)
cat("Part des 5 % de clients aux montants les plus élevés :",
    round(100 * sum(head(trie, round(.05 * length(trie)))) / sum(trie), 1), "%\n")
figure("assurance_vie.png", 1700, 800, {
  par(mfrow = c(1, 2))
  hist(base$mt_av / 1000, breaks = 40, col = CLAIR, border = "white", xlab = "Montant (milliers)",
       ylab = "Clients", main = "Tous les clients")
  hist(log10(det$mt_av), breaks = 25, col = CLAIR, border = "white", xaxt = "n",
       xlab = "Montant (échelle logarithmique)", ylab = "Clients", main = "Détenteurs seulement")
  axis(1, 2:6, c("100", "1 000", "10 000", "100 000", "1 000 000"), cex.axis = .75)
  abline(v = log10(median(det$mt_av)), col = ROUGE, lwd = 2)
})

# 4. Situation familiale et nombre d'assurances-vie -------------------------------
titre("Khi-deux SITFAM2 x nombre d'assurances-vie")
tab <- table(base$SITFAM2, base$NBAV)
print(tab); print(round(100 * prop.table(tab, 1), 1))
khi <- suppressWarnings(chisq.test(tab))
print(khi); cat("Effectif théorique minimal :", round(min(khi$expected), 2),
                "| V de Cramér :", round(sqrt(khi$statistic / (sum(tab) * 2)), 3), "\n")
print(round(khi$stdres, 2))
# Une case a un effectif théorique inférieur à 5 : contrôle par simulation
set.seed(1)
cat("p par simulation :", chisq.test(tab, simulate.p.value = TRUE, B = 1e5)$p.value, "\n")

# 5. Encours DAV et encours PEL ---------------------------------------------------
titre("Corrélation DAV x PEL")
print(cor.test(base$dav, base$pel))
print(cor.test(base$dav, base$pel, method = "spearman", exact = FALSE))
rho <- function(d) { t <- cor.test(d$dav, d$pel, method = "spearman", exact = FALSE); c(n = nrow(d), rho = unname(t$estimate), p = t$p.value) }
print(rbind(tous = rho(base), detenteurs_PEL = rho(subset(base, pel > 0)), verification = rho(verif)))
cat("Pearson, vérification :", cor(verif$dav, verif$pel), "\n")
cat("Part de clients avec PEL, par quart de DAV :\n")
quart <- cut(base$dav, quantile(base$dav, 0:4 / 4), include.lowest = TRUE, labels = paste0("Q", 1:4))
print(round(100 * tapply(base$pel > 0, quart, mean), 1))

# 6. Âge et flux créditeurs --------------------------------------------------------
titre("Régression flux ~ âge")
modele <- lm(flux ~ age, data = base)
print(summary(modele)); print(cor.test(base$age, base$flux))
print(cor.test(base$age, base$flux, method = "spearman", exact = FALSE))
# Droite robuste de Theil-Sen : médiane des pentes entre toutes les paires de clients
theil_sen <- function(x, y) {
  p <- combn(length(x), 2); dx <- x[p[2, ]] - x[p[1, ]]; ok <- dx != 0
  a <- median((y[p[2, ]] - y[p[1, ]])[ok] / dx[ok]); c(constante = median(y - a * x), pente = a)
}
robuste <- theil_sen(base$age, base$flux); cat("Theil-Sen :\n"); print(robuste)
cat("Moindres carrés, vérification :", coef(lm(flux ~ age, data = verif)), "\n")
cat("Moindres carrés sans les 5 flux les plus élevés :\n")
print(summary(lm(flux ~ age, data = base[order(-base$flux)[-(1:5)], ]))$coefficients)
tranches <- cut(base$age, c(18, 29, 39, 49, 59, 69, 100),
                c("19-29", "30-39", "40-49", "50-59", "60-69", "70 et +"))
mediane <- tapply(base$flux, tranches, median)
print(rbind(clients = table(tranches), mediane = mediane))
print(kruskal.test(base$flux ~ tranches))
figure("flux_tranches.png", 1500, 750, {
  b <- barplot(mediane / 1000, col = CLAIR, border = NA, xlab = "Âge", ylim = c(0, 240),
               ylab = "Flux créditeur médian (milliers)")
  text(b, mediane / 1000, format(round(mediane / 1000), trim = TRUE), pos = 3)
})
figure("age_flux.png", 1600, 950, {
  plot(base$age, base$flux / 1000, pch = 16, cex = .7, col = adjustcolor(BLEU, .45),
       xlab = "Âge", ylab = "Flux créditeurs (milliers)", main = "")
  abline(coef(modele) / 1000, col = ROUGE, lwd = 2.5)
  abline(robuste / 1000, col = "#16181b", lwd = 2.5, lty = 2)
  legend("topright", c("Moindres carrés", "Theil-Sen (robuste)"), col = c(ROUGE, "#16181b"),
         lty = 1:2, lwd = 2.5, bty = "n")
})

# 7 et 8. Encours PEL selon les assurances habitat et auto ---------------------------
# H0 : les encours PEL moyens sont égaux. H1 : ils sont différents.
for (v in c("habitat", "auto")) {
  titre(paste("Encours PEL selon l'assurance", v))
  print(signif(do.call(rbind, tapply(base$pel, base[[v]], function(x)
    c(n = length(x), moyenne = mean(x), ecart_type = sd(x), mediane = median(x), detenteurs = mean(x > 0)))), 5))
  f <- reformulate(v, "pel")
  print(t.test(f, data = base))
  print(wilcox.test(f, data = base, exact = FALSE))
  # Lecture en deux temps, car plus de la moitié des clients n'ont pas de PEL
  t2 <- table(base[[v]], base$pel > 0)[c("O", "N"), c("TRUE", "FALSE")]
  print(t2); print(prop.test(t2, correct = FALSE))
  det_pel <- subset(base, pel > 0)
  print(do.call(rbind, tapply(det_pel$pel, det_pel[[v]], mediane_ic)))
  print(wilcox.test(f, data = det_pel, exact = FALSE, conf.int = TRUE))
  cat("Vérification : Welch p =", t.test(f, data = verif)$p.value,
      "| Mann-Whitney p =", wilcox.test(f, data = verif, exact = FALSE)$p.value, "\n")
}

# 9. Assurance-vie : clients seuls et clients en couple --------------------------------
# H0 : même proportion. H1 : proportion plus élevée chez les clients seuls.
titre("Proportion de détenteurs, seuls > couple")
x <- tapply(base$nb_av > 0, base$SITFAM3, sum)[c("seul", "couple")]
n <- table(base$SITFAM3)[c("seul", "couple")]
print(rbind(detenteurs = x, clients = n, pourcentage = round(100 * x / n, 1)))
print(prop.test(x, n, alternative = "greater", correct = FALSE))
print(prop.test(x, n, correct = FALSE)$conf.int)
cat("Contrôle avec montant > 0 : p =",
    prop.test(tapply(base$mt_av > 0, base$SITFAM3, sum)[c("seul", "couple")], n,
              alternative = "greater", correct = FALSE)$p.value, "\n")

cat("Vérification : pourcentages", round(100 * tapply(verif$nb_av > 0, verif$SITFAM3, mean), 1), "\n")

# À âge égal, la situation familiale compte-t-elle encore ?
titre("Régression logistique : détention ~ situation + âge")
logit <- glm(I(nb_av > 0) ~ SITFAM3 + age, data = base, family = binomial)
print(summary(logit)$coefficients)
print(exp(cbind(rapport_de_cotes = coef(logit), confint.default(logit))))

# Vérification générale sans les deux fiches suspectes -------------------------------------
titre("Vérification sans la fiche en double et sans le DAV isolé")
print(do.call(rbind, tapply(verif$age, verif$SITFAM2, mediane_ic)))
print(mediane_ic(verif$mt_av[verif$mt_av > 0]))
cat("Khi-deux p =", suppressWarnings(chisq.test(table(verif$SITFAM2, verif$NBAV)))$p.value, "\n")
cat("Montant des détenteurs selon SITFAM2, p =",
    kruskal.test(mt_av ~ SITFAM2, data = subset(verif, mt_av > 0))$p.value, "\n")
print(theil_sen(verif$age, verif$flux))
for (v in c("habitat", "auto")) {
  f <- reformulate(v, "pel")
  cat(v, ": part de détenteurs p =", prop.test(table(verif[[v]], verif$pel > 0), correct = FALSE)$p.value,
      "| montant des détenteurs p =", wilcox.test(f, data = subset(verif, pel > 0), exact = FALSE)$p.value, "\n")
}
print(summary(glm(I(nb_av > 0) ~ SITFAM3 + age, data = verif, family = binomial))$coefficients)
