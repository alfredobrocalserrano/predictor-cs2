#!/bin/sh
# Regenera modelo y datos de la web.
# Antes: CSV de Kaggle (cs2_*_games.csv) en data/raw/ y CSV del scraper de HLTV en data/hltv/
set -e
cd "$(dirname "$0")"
python3 pipeline/build_features.py
python3 pipeline/series_model.py
python3 pipeline/markets.py
python3 pipeline/players.py
python3 pipeline/export.py
echo "Listo: docs/data.json actualizado"
