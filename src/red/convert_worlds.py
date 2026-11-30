#!/usr/bin/env python3
"""Regenera los mundos como SDF de Gazebo Harmonic a partir del manifest existente."""
import json
import shutil
import sys
from pathlib import Path

import gen_maps as g

root = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset_maps")
mf_path = root / "manifest.json"
shutil.copy(mf_path, root / "manifest.classic.json")      # copia de seguridad

manifest = json.loads(mf_path.read_text())
for m in manifest:
    name = m["name"]
    new_rel = f"worlds/{name}.sdf"
    g.write_world(root / new_rel, m["obstacles"], "gz")
    old = root / m["world"]
    if old.suffix == ".world" and old.exists():
        old.rename(old.with_suffix(".world.bak"))
    m["world"] = new_rel

mf_path.write_text(json.dumps(manifest, indent=1))
print(f"{len(manifest)} mundos convertidos en {root}/worlds/")