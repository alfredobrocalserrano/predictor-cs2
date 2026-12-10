# Predictor CS2

Web que predice partidos profesionales de **Counter-Strike 2**. Eliges dos equipos y el formato (Bo1, Bo3 o Bo5) y calcula:

- Probabilidad de ganar la serie y de cada marcador posible.
- Cuántos mapas se jugarán (2 o 3 en Bo3; 3, 4 o 5 en Bo5).
- Quién gana cada mapa del pool y qué mapas es más probable que se jueguen, simulando el veto.
- Kills, ADR, KAST y K/D esperados de cada jugador, con su rango habitual.
- Forma reciente de cada equipo y sus enfrentamientos de los últimos 24 meses.
- **Mercados de apuestas**: ganador, hándicap y total de mapas, marcador exacto, ganador de cada mapa, hándicap y total de rondas, prórroga, kills de un jugador y quién hará más kills. Cada selección muestra su probabilidad y su cuota justa; si escribes la cuota de tu casa, calcula el valor esperado según el modelo.
- **Picks por nivel de cuota** (≈1,5, 2, 3 y 5): para cada nivel, la apuesta simple y la combinada del mismo partido con más probabilidad de acertar. La probabilidad de la combinada sale de la misma simulación del partido, así que tiene en cuenta que las patas están relacionadas. Un recuadro resume, de las cuotas que hayas escrito, las de más valor según el modelo.

**Web:** https://alfredobrocalserrano.github.io/predictor-cs2/

La web es estática: `docs/index.html` + `docs/data.json`. No necesita servidor ni backend.

## Cómo de bien acierta

Medido con partidos de mayo a diciembre de 2026 que el modelo no vio al entrenar (1.422 series):

| Métrica | Todos los tiers | Tier 1 |
|---|---|---|
| Acierto del favorito (serie) | 62,4 % | 64,7 % |
| AUC por serie | 0,666 | 0,688 |
| AUC por mapa | 0,630 | 0,641 |

- Los mapas que se acabaron jugando recibían de media un 44 % de probabilidad (el azar daría un 29 %).
- Error medio en kills por mapa y jugador: ±3,5.

CS2 tiene mucho ruido partido a partido. En los mercados de rondas, el hándicap mejora algo a la media histórica y el total de rondas casi nada.

**Si lo usas para apostar:** las casas suelen tener más información que el modelo (alineaciones de última hora, estado de los equipos) y sus cuotas llevan margen. Trátalo como una referencia, no como una garantía. Juego responsable, solo para mayores de 18: [jugarbien.es](https://www.jugarbien.es).

## Cómo funciona

1. **`pipeline/build_features.py`** recorre todos los partidos en orden cronológico y calcula, solo con información anterior a cada partido:
   - el Elo de cada equipo, ajustado por el margen de rondas;
   - el Elo de cada jugador;
   - un ajuste de Elo por equipo y mapa;
   - la forma reciente y la experiencia en cada mapa.
2. **`pipeline/series_model.py`**:
   - entrena una regresión logística que da la probabilidad de ganar cada mapa;
   - ajusta cómo eligen y banean mapas los equipos simulando miles de vetos;
   - valida la probabilidad de la serie y la calibra con datos anteriores al periodo de prueba.
3. **`pipeline/players.py`**:
   - proyecta las estadísticas por ronda de cada jugador con una media móvil, acercada a la media general cuando tiene pocos mapas;
   - las ajusta según lo favorito que sea su equipo.
4. **`pipeline/markets.py`** ajusta, para un mapa, la probabilidad de ganar por 2 o más rondas (hasta 9) y la de superar cada total de rondas (incluida la prórroga), en función de la probabilidad de ganar el mapa.
5. **`pipeline/export.py`** genera `docs/data.json`, que usa la web.
6. **`docs/index.html`** repite en JavaScript el mismo cálculo: modelo de mapa, 6.000 vetos simulados, proyección de jugadores y mercados.

`pipeline/train_map.py` compara variantes del modelo de mapa (solo Elo, Elo + alineación, completo).

## Actualizar los datos

Requisitos: Python 3.11+ y `pip install -r requirements.txt`.

1. Descarga el dataset [CS2 Professional Esports Matches](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches) y deja los `cs2_*_games.csv` en `data/raw/`.
2. Descarga `hltv_cs2_team_map_stats.csv` y `hltv_valve_rankings.csv` de [StrandedPond/hltv_scraper](https://github.com/StrandedPond/hltv_scraper) y déjalos en `data/hltv/`.
3. Ejecuta `./actualizar.sh`. Tarda alrededor de un minuto y reescribe `docs/data.json`.

Los datos en bruto no se suben al repositorio (`data/` está en `.gitignore`).

## Ver la web en local

`fetch()` no funciona abriendo el archivo directamente, así que hay que servirlo:

```sh
cd docs && python3 -m http.server 8000
# abre http://localhost:8000
```

## Datos y créditos

- **Partidos y estadísticas de jugadores:** [CS2 Professional Esports Matches](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches), por ektarr en Kaggle, recopilado de HLTV.org. Licencia CC BY-SA 4.0. `docs/data.json` es una obra derivada y se comparte con la misma licencia.
- **Pick/ban, rondas CT/T y puntos VRS:** [StrandedPond/hltv_scraper](https://github.com/StrandedPond/hltv_scraper), a partir de HLTV.org.
- Los escudos, avatares e ilustraciones de mapas son dibujos propios. No son logos oficiales, fotos ni imágenes del juego.

Proyecto no oficial, sin relación con Valve, HLTV ni ningún equipo.
