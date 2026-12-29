# -*- coding: utf-8 -*-
"""
Lance toute l'analyse Vélib' sur l'ordinateur où se trouvent les données, puis
réunit les graphiques, les tableaux et le rapport dans resultats_velib.zip.
Les données brutes ne sont pas copiées dans ce fichier.
Auteur : Sounoussy Diallo

Usage : python lancer_analyse.py <dossier des fichiers de remplissage>
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ici = Path(__file__).resolve().parent
donnees = str(Path(sys.argv[1]).resolve())
travail = Path('resultats_velib')
travail.mkdir(exist_ok=True)

# Agg : les graphiques sont enregistrés sans ouvrir de fenêtre
env = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8')
journal = ''
for script, args in [('preparation_velib.py', [donnees]),
                     ('analyse_velib_partie1.py', []),
                     ('analyse_velib_partie2.py', []),
                     ('analyse_velib_partie3.py', [])]:
    print(f'{script}...')
    r = subprocess.run([sys.executable, str(ici / script), *args], cwd=travail, env=env,
                       capture_output=True, text=True, encoding='utf-8')
    journal += f'=== {script}\n{r.stdout}\n'
    if r.returncode:
        sys.exit(f'Erreur dans {script} :\n{r.stderr}')

(travail / 'journal.txt').write_text(journal, encoding='utf-8')
with zipfile.ZipFile('resultats_velib.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(travail.iterdir()):
        if f.name != 'velib_paris_2023.csv':
            z.write(f, f.name)
print('Terminé : resultats_velib.zip')
