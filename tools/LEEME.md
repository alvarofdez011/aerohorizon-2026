# AeroHorizon 2026: datos reales y cómo se generan

Los cambios del juego están hechos sobre `index.html`, **no** sobre las fuentes del Mac: si se regenera desde las fuentes antiguas se pierden.

| Carpeta | Qué es | Fuente | Licencia |
|---|---|---|---|
| `terrain/hd/14`, `12`, `10` | Foto de satélite a ~7, ~29 y ~117 m por píxel; el canal alfa marca el agua | Sentinel-2, ESA WorldCover 2021 | CC BY 4.0 |
| `terrain/dem/11`, `12` | Relieve a ~58 m (toda la Península y Canarias, y cada aeropuerto) y ~29 m (montañas), con la costa de la foto | AWS Terrain Tiles | varias, libres |
| `terrain/bld` | Edificios: cajas orientadas y, los grandes o irregulares, con su planta exacta | Overture Maps / OpenStreetMap | ODbL |
| `terrain/road` | Carreteras, trenes, calles de rodaje, plataformas y puertas de embarque | Overture Maps / OpenStreetMap | ODbL |

Si falta alguna carpeta el juego funciona igual, con lo que había antes en esa parte.

## Generarlos

```
pip install rasterio numpy opencv-python-headless pillow pillow-avif-plugin pyarrow shapely pandas requests
python3 tools/hd_tiles_list.py tools/hd_sites.json tiles.json
python3 tools/build_hd_sat.py --list tiles.json
python3 tools/build_buildings.py
python3 tools/build_roads.py
python3 tools/build_dem.py tools/hd_sites.json
```

El orden importa: los tejados toman el color de la foto y el relieve toma de ella la línea de costa. Todo se puede parar y continuar.

Más zonas a máximo detalle (sur, oeste, norte, este):

```
python3 tools/build_hd_sat.py --bbox 35.9 -9.6 43.9 4.4 --z 14
python3 tools/build_buildings.py
python3 tools/build_roads.py
```

La web de GitHub Pages admite como mucho 1 GB; ahora todo ocupa unos 960 MB.

## Dónde está cada cosa en `index.html`

- `HD GROUND`: `HDS`, `hdTick`, `HD_GLSL` (foto por teselas alrededor del avión).
- `fine relief`: `DEMT`, `demFollow`, `demSlopes` (relieve que sigue al avión).
- `REAL BUILDINGS`: `RB`, `rbTick`, `rbBuild`, `rbPolys`.
- `REAL ROADS`: `RDS`, `rdTick`, `rdLamps`, `rdTrees`, `carsTick`; aeropuertos en `rdAirport`, `rdParked`.
- `performance test`: `benchRun` (botón en Ajustes).

## Seguridad

- `index.html` lleva una política de contenido (Content-Security-Policy) con la huella de sus dos scripts. **Después de cualquier cambio en
  `index.html` hay que ejecutar `python3 tools/csp.py`**; si no, el navegador bloquea el juego y se queda en la pantalla de carga.
- Los datos guardados en el navegador (`ah26.*`) pasan por `SAVE`, que los reconstruye campo a campo. Un campo nuevo en una partida hay que
  añadirlo también ahí, o se perderá al leerlo.
- `window.__AH` (consola de pruebas) solo existe en `localhost` o si se define `window.__AHDEV` antes de cargar la página.
