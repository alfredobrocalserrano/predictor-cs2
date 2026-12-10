# Imágenes propias (opcional)

La web funciona sin imágenes: usa el color de cada equipo y de cada mapa. Si quieres poner logos o imágenes de mapas, súbelas aquí:

- Logos en `equipos/`, imágenes de mapas en `mapas/`.
- Formatos: png, jpg, jpeg, webp o svg. Mejor cuadrados para los logos (unos 128 px) y apaisados para los mapas (unos 320 × 200 px).
- El nombre es el del equipo o el mapa en minúsculas y con guiones.

Al subirlas a GitHub, el proceso `imagenes.yml` actualiza `imagenes.json` y la web las enseña. En local, ejecuta `python3 pipeline/imagenes.py`.

Asegúrate de que puedes usarlas: los logos son marcas de cada equipo y las imágenes del juego son de Valve. Lo más seguro es usar capturas hechas por ti y los kits de prensa que publican los equipos.

## Mapas

| Mapa | Archivo |
|---|---|
| Ancient | `ancient.jpg` |
| Anubis | `anubis.jpg` |
| Cache | `cache.jpg` |
| Dust2 | `dust2.jpg` |
| Inferno | `inferno.jpg` |
| Mirage | `mirage.jpg` |
| Nuke | `nuke.jpg` |

## Equipos (los 30 primeros por Elo)

| Equipo | Archivo |
|---|---|
| FURIA Esports | `furia-esports.png` |
| Team Vitality | `team-vitality.png` |
| FUT Esports | `fut-esports.png` |
| MOUZ | `mouz.png` |
| Team Spirit | `team-spirit.png` |
| Natus Vincere | `natus-vincere.png` |
| Nemiga Gaming | `nemiga-gaming.png` |
| Team Falcons | `team-falcons.png` |
| The Mongolz | `the-mongolz.png` |
| 1w Team | `1w-team.png` |
| G2 Esports | `g2-esports.png` |
| Fnatic | `fnatic.png` |
| BETBOOM TEAM | `betboom-team.png` |
| Ninjas in Pyjamas | `ninjas-in-pyjamas.png` |
| Aurora Gaming | `aurora-gaming.png` |
| Virtus.pro | `virtus-pro.png` |
| 100 Thieves | `100-thieves.png` |
| HOTU | `hotu.png` |
| Astralis | `astralis.png` |
| Eternal Fire | `eternal-fire.png` |
| MIBR | `mibr.png` |
| Legacy | `legacy.png` |
| Heroic | `heroic.png` |
| Sinners Esports | `sinners-esports.png` |
| PARIVISION | `parivision.png` |
| BIG | `big.png` |
| magic | `magic.png` |
| B8 Esports | `b8-esports.png` |
| Sangal Esports | `sangal-esports.png` |
| FaZe Clan | `faze-clan.png` |

Para cualquier otro equipo, el nombre sale igual: «Ninjas in Pyjamas» → `ninjas-in-pyjamas.png`.
