# Portfolio de Sounoussy Diallo

Portfolio de data analyst : études statistiques, visualisation et pilotage.

| Projet | Outils | Rapport | Code |
| --- | --- | --- | --- |
| Biomécanique de la marche (TSA et neurotypiques) | Python | [PDF](rapports/Rapport_Biomecanique_Marche.pdf) | [code/biomecanique](code/biomecanique) |
| Audit financier Superstore | Excel, Python | [PDF](rapports/Rapport_Performance_Superstore.pdf) | [code/superstore](code/superstore) |
| Déséquilibres des stations Vélib' à Paris, 2023 | Python | [Note](rapports/Note_methodologique_Velib.pdf) | [code/velib](code/velib) |
| Migration de la base CARL500 (projet d'équipe, données simulées) | MySQL, MongoDB, Neo4j | [MongoDB](rapports/Migration_CARL500_MongoDB.pdf), [Neo4j](rapports/Migration_CARL500_Neo4j.pdf) | |
| Portefeuilles clients bancaires | R | [PDF](rapports/Rapport_Clients_Bancaires.pdf) | [code/clients](code/clients) |

## Organisation

- `index.html`, `style.css`, `script.js` : le site, sans étape de compilation
- `code/` : les scripts de chaque projet
- `rapports/` : les rapports PDF
- `img/` : les images du site

Les scripts attendent leurs fichiers de données dans le dossier où ils sont lancés. Les données ne sont pas publiées ici. Celles de l'étude biomécanique concernent des enfants et restent confidentielles.

## Lancer les scripts

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn statsmodels fpdf2 openpyxl
python code/velib/lancer_analyse.py dossier_des_fichiers_de_remplissage
```

Cette commande enchaîne la préparation et les trois parties de l'étude Vélib', puis crée `resultats_velib.zip`.
