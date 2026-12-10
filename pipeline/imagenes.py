"""Lista las imágenes propias de docs/img en docs/img/imagenes.json.

Pon los logos en docs/img/equipos/ y las imágenes de mapas en docs/img/mapas/,
con el nombre del equipo o del mapa en minúsculas y con guiones:
  "Team Spirit" -> team-spirit.png    "FURIA Esports" -> furia-esports.png
  "Mirage"      -> mirage.jpg         "Dust2"         -> dust2.jpg
Formatos: png, jpg, jpeg, webp o svg.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
EXT = {".png", ".jpg", ".jpeg", ".webp", ".svg"}


def slug(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def main() -> int:
    data = json.loads((DOCS / "data.json").read_text())
    known = {
        "equipos": {slug(t["name"]) for t in data["teams"]},
        "mapas": {slug(m) for m in data["meta"]["pool"]} | {"overpass", "train", "vertigo"},
    }
    out = {"equipos": {}, "mapas": {}}
    for kind in out:
        folder = DOCS / "img" / kind
        for f in sorted(folder.glob("*")) if folder.exists() else []:
            if f.suffix.lower() not in EXT:
                continue
            key = slug(f.stem)
            if key not in known[kind]:
                print(f"aviso: {kind}/{f.name} no coincide con ningún nombre conocido")
            out[kind][key] = f"{kind}/{f.name}"
    (DOCS / "img" / "imagenes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(out['equipos'])} logos y {len(out['mapas'])} mapas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
