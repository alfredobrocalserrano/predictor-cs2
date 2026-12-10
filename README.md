# Predictor CS2

Web que predice partidos profesionales de **Counter-Strike 2**. Eliges dos equipos y el formato (Bo1, Bo3 o Bo5) y la página se organiza en pestañas:

- **Cabecera**: el partido primero. Muestra los dos equipos con su probabilidad de ganar la serie. Avisa de **confianza baja** si un equipo ha jugado pocos mapas, lleva más de 30 días sin jugar o tiene la alineación incompleta. Los equipos y el formato se cambian desde la barra «Cambiar».
- **Partido**:
  - **por qué** (cuánto pesa cada factor, en puntos por mapa medio);
  - número de mapas, marcador más probable y mapas que más se jugarán;
  - veto y directo (fijas los mapas, eliges quién empieza el veto y marcas quién gana cada mapa);
  - una tabla con todos los mapas;
  - lo que usa el modelo separado del contexto (VRS, cara a cara, último partido).
- **Apuestas**, organizadas como en una casa de apuestas: ganador, hándicap y total de mapas, ganador de cada mapa, marcador exacto, rondas en un mapa, kills de un jugador y quién hará más kills. Cada selección muestra su probabilidad y su cuota justa; al pulsarla puedes escribir la cuota de tu casa. Si pones las dos cuotas de un mercado, el valor se calcula con una mezcla de 70 % mercado (sin margen) y 30 % modelo, y solo se marca a partir de +5 %. «Dónde discrepa el modelo» resume esos casos.
- **Jugadores**: tabla con kills, rango habitual, ADR, KAST y K/D esperados, y un editor para meter suplentes.
- **Historial**: últimas series de cada equipo, enfrentamientos de los últimos 24 meses y el **registro de predicciones** (log loss frente al mercado y CLV; el beneficio solo se enseña a partir de 100 partidos).
- **Método**: métricas calculadas en el pipeline, comparadas con un modelo solo de Elo, tabla de calibración y glosario.
- **Próximos partidos con cuotas reales**: aparecen arriba cuando hay partidos (necesitan una clave gratuita de OddsPapi, ver abajo).
- **Compartir**: cada partido tiene su enlace, por ejemplo `#team-spirit-vs-furia-esports-bo3`. Al compartirlo por WhatsApp sale una tarjeta con imagen (`docs/og.jpg`).
- **Tema oscuro** por defecto, con opción de tema claro.

Lo que guardas en el navegador caduca solo: el veto y el directo a las 12 horas, las alineaciones cambiadas a las 24 y las cuotas a las 48.

**Web:** https://alfredobrocalserrano.github.io/predictor-cs2/

La web es estática: `docs/index.html` + `docs/data.json`. No necesita servidor ni backend.

## Cómo de bien acierta

Las cifras se calculan en `pipeline/series_model.py` con partidos que el modelo no vio al entrenar, se guardan en `docs/data.json` y la pestaña **Método** las enseña siempre actualizadas. Con los datos hasta el 5 de diciembre de 2026 (1.422 series de prueba):

| Métrica | Modelo | Solo Elo |
|---|---|---|
| Acierto del favorito (serie) | 62,4 % (tier 1: 64,7 %) | 61,6 % |
| Log loss (serie) | 0,650 | 0,653 |
| AUC (serie) | 0,667 | 0,660 |

- Los mapas que se acabaron jugando recibían de media un 44 % de probabilidad. Elegir los mapas que más juega cada equipo da un 44 % y el azar un 29 %.
- Error medio en kills por mapa y jugador: ±4,2 (±4,3 usando la media de todos los jugadores).
- En los mercados de rondas, el hándicap mejora algo a la media histórica y el total de rondas casi nada.

CS2 tiene mucho ruido y el modelo solo mejora un poco a un Elo. Si se aleja mucho de una casa grande, lo normal es que se equivoque el modelo.

**Si lo usas para apostar:** las casas tienen más información que el modelo (alineaciones de última hora, estado de los equipos) y sus cuotas llevan margen. Trátalo como una referencia, no como una garantía. Juego responsable, solo para mayores de 18: [jugarbien.es](https://www.jugarbien.es).

## Cómo funciona

1. **`pipeline/build_features.py`** recorre todos los partidos en orden cronológico y calcula, solo con información anterior a cada partido:
   - el Elo de cada equipo, ajustado por el margen de rondas;
   - el Elo de cada jugador;
   - un ajuste de Elo por equipo y mapa;
   - la forma reciente y la experiencia en cada mapa.
2. **`pipeline/series_model.py`**:
   - entrena una regresión logística que da la probabilidad de ganar cada mapa;
   - ajusta cómo eligen y banean mapas los equipos simulando miles de vetos;
   - calibra la probabilidad de cada mapa con un solo factor ajustado antes del periodo de prueba, de modo que todos los mercados salen de la misma fuente;
   - calcula las métricas de prueba y las compara con un modelo solo de Elo.
3. **`pipeline/players.py`**:
   - proyecta las estadísticas por ronda de cada jugador con una media móvil, acercada a la media general cuando tiene pocos mapas;
   - las ajusta según lo favorito que sea su equipo;
   - mide el error con las rondas esperadas, no con las reales, para que el rango que enseña la web sea honesto.
4. **`pipeline/odds.py`** descarga las cuotas de OddsPapi y **`pipeline/registro.py`** guarda las predicciones (`log`) y anota los resultados (`settle`).
5. **`pipeline/markets.py`** ajusta, para un mapa, la probabilidad de ganar por 2 o más rondas (hasta 9) y la de superar cada total de rondas (incluida la prórroga), en función de la probabilidad de ganar el mapa.
6. **`pipeline/export.py`** genera `docs/data.json`, que usa la web. Empareja los nombres con HLTV y VRS con una lista de equivalencias y avisa de los equipos del top 30 sin datos.
7. **`docs/index.html`** repite en JavaScript el mismo cálculo: modelo de mapa, 6.000 vetos simulados, proyección de jugadores y mercados. Las kills de toda la serie se simulan teniendo en cuenta cuántos mapas se juegan.

`pipeline/train_map.py` compara variantes del modelo de mapa (solo Elo, Elo + alineación, completo).

## Automatización (GitHub Actions)

Hay dos procesos en `.github/workflows/`. Para que funcionen, añade los secretos en **Settings → Secrets and variables → Actions → New repository secret**.

| Proceso | Cuándo | Qué hace | Secretos |
|---|---|---|---|
| `datos.yml` | Lunes, 05:41 UTC | Descarga el dataset de Kaggle y las estadísticas de HLTV, reentrena el modelo, regenera `docs/data.json` y anota los resultados del registro | `KAGGLE_USERNAME` y `KAGGLE_KEY` (de `kaggle.json`), o `KAGGLE_API_TOKEN` |
| `cuotas.yml` | Cada día, 08:23 UTC | Descarga de OddsPapi las cuotas de ganador de los partidos de las próximas 48 h (`docs/odds.json`) y guarda la predicción del modelo antes del partido (`docs/predicciones.json`) | `ODDSPAPI_KEY` |

- **Clave de Kaggle**: en kaggle.com, entra en *Settings → API → Create New Token*.
- **Clave de OddsPapi**: es gratis en oddspapi.io. El plan gratuito permite 250 peticiones al mes y cada ejecución diaria usa como mucho 7. Puedes cambiar el límite con las variables `ODDS_MAX_CALLS` y `ODDS_WINDOW_HOURS`.

Sin los secretos, los procesos no fallan: dejan un aviso y no hacen nada. Cualquiera de los dos se puede lanzar a mano desde la pestaña **Actions → Run workflow**.

## Actualizar los datos a mano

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

## Imágenes propias (opcional)

La web funciona sin imágenes. Si quieres logos o imágenes de mapas, súbelas a `docs/img/equipos/` y `docs/img/mapas/` con el nombre del equipo o del mapa en minúsculas y con guiones (por ejemplo `team-spirit.png` o `mirage.jpg`). El proceso `imagenes.yml` actualiza `docs/img/imagenes.json` y la web las enseña. Los nombres de cada equipo están en `docs/img/LEEME.md`.

Los logos son marcas de cada equipo y las imágenes del juego son de Valve: asegúrate de que puedes usarlas (lo más seguro son capturas tuyas y los kits de prensa de los equipos).

## Datos y créditos

- **Partidos y estadísticas de jugadores:** [CS2 Professional Esports Matches](https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches), por ektarr en Kaggle, recopilado de HLTV.org. Licencia CC BY-SA 4.0. `docs/data.json` es una obra derivada y se comparte con la misma licencia.
- **Pick/ban, rondas CT/T y puntos VRS:** [StrandedPond/hltv_scraper](https://github.com/StrandedPond/hltv_scraper), a partir de HLTV.org.
- La web no incluye logos oficiales, fotos ni imágenes del juego; los colores de cada mapa son propios.

Proyecto no oficial, sin relación con Valve, HLTV ni ningún equipo.
