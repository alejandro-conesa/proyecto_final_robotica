
import json
from pathlib import Path

# Carpeta principal del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Archivo generado por nuestro compañero
MANIFEST_PATH = PROJECT_ROOT / "dataset_maps" / "manifest.json"


def cargar_episodios(nombre_mundo, limite=None):
    """
    Obtiene los episodios de un mundo del manifest.json.

    Si limite=None, devuelve todos los episodios disponibles.
    """
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for mundo in manifest:
        if mundo["name"] == nombre_mundo:
            episodios = mundo["episodes"]

            if limite is not None:
                episodios = episodios[:limite]

            return episodios

    raise ValueError(f"No se encontró el mundo {nombre_mundo}")


def main():
    nombre_mundo = "map_000"

    episodios = cargar_episodios(nombre_mundo)

    print(f"Mundo seleccionado: {nombre_mundo}")
    print(f"Total de episodios: {len(episodios)}")

    for i, episodio in enumerate(episodios, start=1):
        inicio = episodio["start"]
        destino = episodio["goal"]

        print(f"\nEpisodio {i}")
        print(f"  Inicio: {inicio}")
        print(f"  Destino: {destino}")


if __name__ == "__main__":
    main()
