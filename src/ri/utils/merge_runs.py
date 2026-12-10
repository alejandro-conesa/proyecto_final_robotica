#!/usr/bin/env python3
"""Junta varias ejecuciones de la automatización (runs/<nombre>) en una sola carpeta.

    python src/ri/utils/merge_runs.py runs/test_a runs/test_b --out runs/test

- Copia los bags (no mueve nada: las carpetas de origen quedan intactas).
- Escribe un episodes.csv limpio con UNA fila por episodio: la última con estado
  definitivo (los "error" que luego se repitieron con --resume desaparecen).
- Avisa de bags vacíos o incompletos (p. ej. una copia desde el laboratorio cortada).
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

FINAL = {"succeeded", "failed", "timeout", "rejected"}


def bag_problem(bag_dir):
    """Devuelve un texto si el bag está incompleto, o None si parece bueno."""
    meta = bag_dir / "episode.json"
    mcaps = list(bag_dir.glob("*.mcap"))
    if not meta.exists() or meta.stat().st_size == 0:
        return "episode.json vacío o ausente"
    if not mcaps or any(m.stat().st_size == 0 for m in mcaps):
        return ".mcap vacío o ausente"
    if not (bag_dir / "metadata.yaml").exists():
        return "metadata.yaml ausente"
    try:
        json.loads(meta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "episode.json corrupto"
    return None


def read_rows(run_dir):
    path = run_dir / "episodes.csv"
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def merge(sources, out, overwrite=False):
    out = Path(out)
    if out.exists() and not overwrite:
        raise SystemExit(f"Ya existe {out}. Usa --overwrite para rehacerla")
    if out.exists():
        shutil.rmtree(out)
    (out / "bags").mkdir(parents=True)

    final_rows = {}      # (mundo, episodio) -> fila definitiva
    problems = []
    copied = 0
    for src in map(Path, sources):
        for row in read_rows(src):
            if row.get("status") in FINAL and row.get("episode_in_world", "").isdigit():
                final_rows[(row["world"], int(row["episode_in_world"]))] = dict(row, source=src.name)
        for bag in sorted((src / "bags").glob("*_ep_*")):
            problem = bag_problem(bag)
            if problem:
                problems.append(f"{src.name}/{bag.name}: {problem}")
                continue
            dst = out / "bags" / bag.name
            if dst.exists():
                problems.append(f"{src.name}/{bag.name}: duplicado, se queda el primero")
                continue
            shutil.copytree(bag, dst)
            copied += 1

    fields = ["world", "episode_in_world", "status", "seconds", "sim_seconds",
              "final_distance", "rosbag", "source"]
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(final_rows):
            row = final_rows[key]
            bag = out / "bags" / f"{key[0]}_ep_{key[1]:02d}"
            row["rosbag"] = f"bags/{bag.name}" if bag.exists() else ""
            writer.writerow(row)

    statuses = {}
    for row in final_rows.values():
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    print(f"{out}: {copied} bags copiados; episodios en CSV: {len(final_rows)} {statuses}")
    if problems:
        print(f"AVISO: {len(problems)} bags no copiados:")
        for p in problems[:10]:
            print("  " + p)
        if len(problems) > 10:
            print(f"  ... y {len(problems) - 10} más")
    return copied, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="Carpetas de ejecución a juntar")
    ap.add_argument("--out", required=True, help="Carpeta de destino")
    ap.add_argument("--overwrite", action="store_true", help="Rehace el destino si ya existe")
    args = ap.parse_args()
    merge(args.sources, args.out, args.overwrite)


if __name__ == "__main__":
    main()
