# -*- coding: utf-8 -*-
"""
Analyse des déséquilibres des stations Vélib' de Paris (2023) - Préparation
Regroupe les fichiers journaliers de remplissage en un seul fichier horaire,
velib_paris_2023.csv, lu par les parties 1 et 2.
Auteur : Sounoussy Diallo

Usage : python preparation_velib.py <dossier des fichiers de remplissage>
"""
import sys
from pathlib import Path

import pandas as pd

VELOS = ['VM disponibles', 'VAE disponibles',
         'VM disponibles (Station +)', 'VAE disponibles (Station +)']
PLACES = ['Nombre de diapasons disponibles', 'Nombre de cables disponibles (Station +)']


def lire(fichier):
    """Lit un fichier journalier (séparateur détecté automatiquement)."""
    df = pd.read_csv(fichier, sep=None, engine='python', encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    for col in VELOS + PLACES:
        if col not in df:
            df[col] = 0
    df['horodatage'] = pd.to_datetime(df['Date mise à jour'])
    df['velos_disponibles'] = df[VELOS].fillna(0).sum(axis=1)
    # Capacité utilisable : vélos disponibles + places libres
    df['capacite_totale'] = df['velos_disponibles'] + df[PLACES].fillna(0).sum(axis=1)
    df = df.rename(columns={'Code station': 'station_id'})
    return df[['station_id', 'horodatage', 'velos_disponibles', 'capacite_totale']]


def par_heure(df):
    """Dernier état connu de chaque station au début de chaque heure.

    Les fichiers n'ont une ligne qu'à chaque changement d'état : on prolonge donc
    le dernier état connu, sans jamais passer d'une période d'étude à l'autre.
    """
    morceaux = []
    df = df.sort_values('horodatage')
    for (station, _), g in df.groupby(['station_id', df['horodatage'].dt.to_period('M')]):
        g = g.drop_duplicates('horodatage', keep='last').set_index('horodatage')
        heures = pd.date_range(g.index.min().ceil('h'), g.index.max().floor('h'), freq='h')
        if len(heures) == 0:
            continue
        g = g.reindex(heures, method='ffill').rename_axis('horodatage').reset_index()
        g['station_id'] = station
        morceaux.append(g)
    return pd.concat(morceaux, ignore_index=True)


if __name__ == '__main__':
    fichiers = sorted(Path(sys.argv[1]).rglob('*.csv'))
    if not fichiers:
        sys.exit("Aucun fichier CSV trouvé dans ce dossier.")
    df = par_heure(pd.concat([lire(f) for f in fichiers], ignore_index=True))
    df = df[df['capacite_totale'] > 0]
    df.to_csv('velib_paris_2023.csv', index=False)
    print(f"{len(fichiers)} fichiers lus, {df['station_id'].nunique()} stations, {len(df)} lignes horaires.")
