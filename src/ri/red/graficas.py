"""Gráficas y tablas LaTeX de validación y test a partir de los logs del entrenamiento.

    uv run python -m ri.red.graficas                       # todos los modelos de logs/
    uv run python -m ri.red.graficas --modelos base,sin_vel --out resources

Lee logs/<modelo>/version_N/metrics.csv (la última versión de cada modelo) y escribe en
``out``:
    fig_perdida.pdf/.png        pérdida (MSE) de train y validación por época
    fig_error_val.pdf/.png      error medio de v y ω en validación por época
    fig_test.pdf/.png           error medio en test de cada modelo y de la referencia
    tabla_test.tex              métricas de test (+ referencias triviales)
    tabla_validacion.tex        mejor época de cada modelo
Las referencias ("copiar la velocidad actual" y "predecir 0") se calculan sobre
data/test.npz si existe. Las tablas usan booktabs (\\usepackage{booktabs}).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

# Colores fijos por modelo (paleta categórica validada) y gris para las referencias.
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRIS = "#8c8c8c"
TEXTO = "#191919"
TEXTO_2 = "#666666"

NOMBRES = {"base": "Con velocidad (base)", "sin_vel": "Sin velocidad (sin_vel)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXTO_2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


def nombre(modelo):
    return NOMBRES.get(modelo, modelo)


def ultima_version(logs, modelo):
    versiones = sorted((logs / modelo).glob("version_*"), key=lambda p: int(p.name.split("_")[1]))
    if not versiones:
        raise SystemExit(f"No hay logs de '{modelo}' en {logs / modelo}")
    return versiones[-1]


def leer_metricas(carpeta):
    """Devuelve {'train': {col: [(época, valor)]}, 'val': {...}, 'test': {col: valor}}."""
    train, val, test = {}, {}, {}
    with (carpeta / "metrics.csv").open(newline="", encoding="utf-8") as fp:
        for fila in csv.DictReader(fp):
            for col, valor in fila.items():
                if not valor or col in ("epoch", "step"):
                    continue
                v = float(valor)
                if col.startswith("test_"):
                    test[col[5:]] = v
                elif col.startswith("train_"):
                    train.setdefault(col[6:], []).append((int(fila["epoch"]), v))
                elif col.startswith("val_"):
                    val.setdefault(col[4:], []).append((int(fila["epoch"]), v))
    return {"train": train, "val": val, "test": test}


def referencias(data_dir):
    """Errores en test de dos predictores triviales, en las mismas unidades que la red."""
    path, stats_path = Path(data_dir) / "test.npz", Path(data_dir) / "stats.json"
    if not path.exists() or not stats_path.exists():
        return {}
    d = np.load(path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    escala = np.array([stats["v_max"], stats["w_max"]])
    y = d["labels"].astype(np.float64)
    out = {}
    for clave, pred in (("Copiar la velocidad actual", d["vels"].astype(np.float64)),
                        ("Predecir siempre 0", np.zeros_like(y))):
        mae = (np.abs(pred - y) * escala).mean(axis=0)
        out[clave] = {"loss": float(((pred - y) ** 2).mean()), "mae_v": float(mae[0]),
                      "mae_w": float(mae[1])}
    return out


def guardar(fig, out, nombre_fichero):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{nombre_fichero}.{ext}")
    plt.close(fig)


def fig_perdida(metricas, out):
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for i, (modelo, m) in enumerate(metricas.items()):
        c = COLORES[i % len(COLORES)]
        ep_t, tr = zip(*m["train"]["loss"])
        ep_v, va = zip(*m["val"]["loss"])
        ax.plot(ep_t, tr, color=c, lw=1.5, ls="--", alpha=0.8)
        ax.plot(ep_v, va, color=c, lw=2, label=nombre(modelo))
        mejor = int(np.argmin(va))
        ax.plot(ep_v[mejor], va[mejor], "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida MSE (escala log.)")
    ax.set_title("Pérdida por época: validación (continua) y entrenamiento (discontinua)")
    # Leyenda de estilos además de la de modelos.
    estilos = [plt.Line2D([], [], color=TEXTO_2, lw=2, label="Validación"),
               plt.Line2D([], [], color=TEXTO_2, lw=1.5, ls="--", label="Entrenamiento"),
               plt.Line2D([], [], color=TEXTO_2, marker="o", ls="", label="Mejor época (pesos guardados)")]
    ley1 = ax.legend(loc="upper right")
    ax.add_artist(ley1)
    ax.legend(handles=estilos, loc="lower left")
    guardar(fig, out, "fig_perdida")


def fig_error_val(metricas, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, clave, titulo, unidad in ((axes[0], "mae_v", "Velocidad lineal v", "m/s"),
                                      (axes[1], "mae_w", "Velocidad angular ω", "rad/s")):
        for i, (modelo, m) in enumerate(metricas.items()):
            ep, val = zip(*m["val"][clave])
            ax.plot(ep, val, color=COLORES[i % len(COLORES)], lw=2, label=nombre(modelo))
        ax.set_title(titulo)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Época")
        ax.set_ylabel(f"Error absoluto medio ({unidad})")
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper right")
    fig.suptitle("Error medio en validación por época", fontsize=10)
    fig.tight_layout()
    guardar(fig, out, "fig_error_val")


def fig_test(metricas, refs, out):
    filas = [(nombre(m), v["test"], COLORES[i % len(COLORES)]) for i, (m, v) in enumerate(metricas.items())]
    if "Copiar la velocidad actual" in refs:
        filas.append(("Copiar vel. actual (referencia)", refs["Copiar la velocidad actual"], GRIS))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, clave, titulo, unidad in ((axes[0], "mae_v", "Velocidad lineal v", "m/s"),
                                      (axes[1], "mae_w", "Velocidad angular ω", "rad/s")):
        x = np.arange(len(filas))
        valores = [f[1][clave] for f in filas]
        ax.bar(x, valores, width=0.6, color=[f[2] for f in filas], edgecolor="white", linewidth=2)
        for xi, v in zip(x, valores):
            ax.text(xi, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8, color=TEXTO)
        ax.set_xticks(x, [f[0].replace(" (", "\n(") for f in filas], fontsize=7)
        ax.set_title(titulo)
        ax.set_ylabel(f"Error absoluto medio ({unidad})")
        ax.set_ylim(0, max(valores) * 1.18)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Error medio en test (episodios de los mapas de test)", fontsize=10)
    fig.tight_layout()
    guardar(fig, out, "fig_test")


def _tex(s):
    return s.replace("_", r"\_").replace("ω", r"$\omega$")


def tabla_test(metricas, refs, out):
    lineas = [r"\begin{table}[htbp]", r"\centering",
              r"\caption{Error en el conjunto de test. MSE sobre las velocidades normalizadas a "
              r"$[-1, 1]$; MAE en unidades reales. Las referencias no usan red.}",
              r"\label{tab:test}", r"\begin{tabular}{lrrr}", r"\toprule",
              r"Modelo & MSE & MAE $v$ (m/s) & MAE $\omega$ (rad/s) \\", r"\midrule"]
    for modelo, m in metricas.items():
        t = m["test"]
        lineas.append(f"{_tex(nombre(modelo))} & {t['loss']:.5f} & {t['mae_v']:.4f} & {t['mae_w']:.4f} \\\\")
    if refs:
        lineas.append(r"\midrule")
        for clave, t in refs.items():
            lineas.append(f"{clave} (referencia) & {t['loss']:.5f} & {t['mae_v']:.4f} & {t['mae_w']:.4f} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "tabla_test.tex").write_text("\n".join(lineas), encoding="utf-8")


def tabla_validacion(metricas, out):
    lineas = [r"\begin{table}[htbp]", r"\centering",
              r"\caption{Mejor época de cada modelo según la pérdida de validación "
              r"(son los pesos que se guardan).}",
              r"\label{tab:validacion}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
              r"Modelo & Mejor época & Épocas & MSE train & MSE val & MAE $v$ (m/s) & MAE $\omega$ (rad/s) \\",
              r"\midrule"]
    for modelo, m in metricas.items():
        ep, val = zip(*m["val"]["loss"])
        i = int(np.argmin(val))
        mejor = ep[i]
        train = dict(m["train"]["loss"]).get(mejor, float("nan"))
        mae_v = dict(m["val"]["mae_v"])[mejor]
        mae_w = dict(m["val"]["mae_w"])[mejor]
        lineas.append(f"{_tex(nombre(modelo))} & {mejor} & {max(ep) + 1} & {train:.5f} & {val[i]:.5f} & "
                      f"{mae_v:.4f} & {mae_w:.4f} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "tabla_validacion.tex").write_text("\n".join(lineas), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default="logs", help="Carpeta de logs del entrenamiento")
    ap.add_argument("--modelos", help="Modelos separados por comas (por defecto, todos los de logs/)")
    ap.add_argument("--data_dir", default="data", help="Para calcular las referencias en test")
    ap.add_argument("--out", default="resources", help="Carpeta de salida")
    args = ap.parse_args()

    logs, out = Path(args.logs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modelos = args.modelos.split(",") if args.modelos else sorted(p.name for p in logs.iterdir() if p.is_dir())
    metricas = {m: leer_metricas(ultima_version(logs, m)) for m in modelos}
    sin_test = [m for m, v in metricas.items() if not v["test"]]
    if sin_test:
        raise SystemExit(f"Sin métricas de test: {sin_test} (entrena con --test True)")
    refs = referencias(args.data_dir)

    fig_perdida(metricas, out)
    fig_error_val(metricas, out)
    fig_test(metricas, refs, out)
    tabla_test(metricas, refs, out)
    tabla_validacion(metricas, out)
    print(f"Modelos: {', '.join(modelos)}")
    for f in sorted(out.iterdir()):
        print(f"  {f}")


if __name__ == "__main__":
    main()
