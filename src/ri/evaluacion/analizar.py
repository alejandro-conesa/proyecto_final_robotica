"""Gráficas y tablas LaTeX de la comparación Nav2 vs red (salida de evaluar.py).

    uv run python -m ri.evaluacion.analizar --run runs/eval_test --out resources

Escribe en ``out`` (cada figura en .pdf y .png):
    fig_eval_resultados     resultado de los episodios por controlador (llegada, choque...)
    fig_eval_recursos       CPU por segundo simulado y memoria del controlador
    fig_eval_tiempos        tiempo hasta el destino y eficiencia del recorrido (episodios con
                            éxito; el tiempo, relativo a Nav2 en los mismos episodios)
    fig_eval_trayectorias   recorridos de los tres controladores sobre el mapa
    tabla_eval.tex          resumen por controlador
    tabla_eval_mapas.tex    tasa de éxito por mapa
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # medias de listas vacías -> "--"

from ri.red.graficas import COLORES, GRIS, TEXTO, TEXTO_2, guardar  # noqa: E402  (aplica el estilo)

# Color fijo por controlador (los modelos, igual que en las gráficas del entrenamiento).
COLOR = {"base": COLORES[0], "sin_vel": COLORES[1], "nav2": COLORES[2]}
NOMBRE = {"nav2": "Nav2 (MPPI)", "base": "Red con velocidad (base)", "sin_vel": "Red sin velocidad (sin_vel)"}
CORTO = {"nav2": "Nav2", "base": "Red base", "sin_vel": "Red sin_vel"}
TEX = {c: v.replace("_", r"\_") for c, v in CORTO.items()}
# Colores de estado (reservados para estados, con su etiqueta).
ESTADOS = [("llegada", "Llega al destino", "#0aac23"), ("choque", "Choca", "#dc3c3d"),
           ("atascado", "Se atasca", "#fbb315"), ("timeout", "Tiempo agotado", "#f18a59"),
           ("nav2_fallo", "Nav2 aborta", GRIS)]


def leer(run):
    with (Path(run) / "resultados.csv").open(newline="", encoding="utf-8") as fp:
        filas = [r for r in csv.DictReader(fp) if r["estado"] != "error"]
    for r in filas:
        for k, v in r.items():
            if k not in ("controlador", "mapa", "estado", "nav2_estado", "error"):
                r[k] = float(v) if v not in ("", None) else np.nan
        r["episodio"] = int(r["episodio"])
    orden = [c for c in ("nav2", "base", "sin_vel") if any(r["controlador"] == c for r in filas)]
    orden += sorted({r["controlador"] for r in filas} - set(orden))
    return filas, orden


def nombre(c):
    return NOMBRE.get(c, c)


def col(filas, c, k, solo=None):
    return np.array([r[k] for r in filas if r["controlador"] == c and (solo is None or solo(r))], float)


def exitos(filas, c):
    """Filtro de los episodios resueltos (llega sin chocar)."""
    return lambda r: r["exito"] == 1  # noqa: E731


def ratio_nav2(filas, c, k="t_llegada"):
    """Cociente red / Nav2 de la métrica k en los episodios que resuelven los dos."""
    por_ep = {}
    for r in filas:
        if r["exito"] == 1:
            por_ep.setdefault((r["mapa"], r["episodio"]), {})[r["controlador"]] = r[k]
    v = np.array([d[c] / d["nav2"] for d in por_ep.values() if c in d and "nav2" in d and d["nav2"] > 0], float)
    return v[np.isfinite(v)]


# ------------------------------------------------------------------ figuras
def fig_resultados(filas, orden, out):
    fig, ax = plt.subplots(figsize=(6.4, 0.75 * len(orden) + 1.3))
    y = np.arange(len(orden))[::-1]
    for yi, c in zip(y, orden):
        estados = [r["estado"] for r in filas if r["controlador"] == c]
        n, izq = len(estados), 0.0
        for clave, _, color in ESTADOS:
            pct = 100 * estados.count(clave) / n if n else 0
            if pct == 0:
                continue
            ax.barh(yi, pct, left=izq, color=color, height=0.6, edgecolor="white", linewidth=2)
            if pct >= 6:
                ax.text(izq + pct / 2, yi, f"{pct:.0f} %", ha="center", va="center", fontsize=8,
                        color="white" if clave in ("llegada", "choque") else TEXTO)
            izq += pct
        ax.text(101, yi, f"n = {n}", va="center", fontsize=8, color=TEXTO_2)
    ax.set_yticks(y, [nombre(c) for c in orden])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de episodios")
    ax.grid(axis="y", visible=False)
    ax.set_title("Resultado de los episodios de test por controlador")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for clave, _, color in ESTADOS
               if any(r["estado"] == clave for r in filas)]
    labels = [et for clave, et, _ in ESTADOS if any(r["estado"] == clave for r in filas)]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=len(labels))
    guardar(fig, out, "fig_eval_resultados")


def _barras(ax, orden, valores, fmt, unidad, titulo):
    x = np.arange(len(orden))
    ax.bar(x, valores, width=0.6, color=[COLOR.get(c, GRIS) for c in orden], edgecolor="white", linewidth=2)
    for xi, v in zip(x, valores):
        ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXTO)
    ax.set_xticks(x, [CORTO.get(c, c) for c in orden])
    ax.set_ylim(0, max(valores) * 1.18)
    ax.set_ylabel(unidad)
    ax.set_title(titulo)
    ax.grid(axis="x", visible=False)


def fig_recursos(filas, orden, out):
    cpu = [np.nanmedian(col(filas, c, "cpu_ms_por_s")) / 1000 for c in orden]
    ram = [np.nanmedian(col(filas, c, "rss_mb")) for c in orden]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
    _barras(axes[0], orden, cpu, "{:.2f}", "s de CPU por s simulado", "CPU del controlador")
    _barras(axes[1], orden, ram, "{:.0f} MB", "Memoria residente (MB)", "Memoria del controlador")
    fig.suptitle("Recursos del controlador (mediana por episodio; sin Gazebo ni AMCL)", fontsize=10)
    fig.tight_layout()
    guardar(fig, out, "fig_eval_recursos")


def _puntos(ax, i, v, c):
    v = v[np.isfinite(v)]
    if not len(v):
        return
    jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
    ax.scatter(np.full(len(v), i) + jit, v, s=14, color=COLOR.get(c, GRIS), alpha=0.6, lw=0)
    ax.hlines(np.median(v), i - 0.3, i + 0.3, color=TEXTO, lw=2)
    ax.text(i, ax.get_ylim()[0], f"n = {len(v)}", ha="center", va="bottom", fontsize=7, color=TEXTO_2)


def fig_tiempos(filas, orden, out):
    redes = [c for c in orden if c != "nav2"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
    ax = axes[0]
    ax.axhline(1, color=COLOR["nav2"], lw=1.5, ls="--")
    ax.text(-0.55, 1.03, "Nav2 = 1", color=TEXTO_2, fontsize=8, va="bottom", ha="left")
    datos = [ratio_nav2(filas, c) for c in redes]
    ax.set_ylim(0, max([np.max(v) for v in datos if len(v)] + [2]) * 1.1)
    for i, (c, v) in enumerate(zip(redes, datos)):
        _puntos(ax, i, v, c)
    ax.set_xticks(range(len(redes)), [CORTO.get(c, c) for c in redes])
    ax.set_xlim(-0.6, len(redes) - 0.4)
    ax.set_title("Tiempo de la red / tiempo de Nav2")
    ax.set_ylabel("cociente (mismo episodio)")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.set_ylim(0, 1.05)
    for i, c in enumerate(orden):
        _puntos(ax, i, col(filas, c, "eficiencia", exitos(filas, c)), c)
    ax.set_xticks(range(len(orden)), [CORTO.get(c, c) for c in orden])
    ax.set_title("Eficiencia del recorrido")
    ax.set_ylabel("línea recta / recorrido")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Episodios con éxito; raya = mediana", fontsize=10)
    fig.tight_layout()
    guardar(fig, out, "fig_eval_tiempos")


def _leer_pgm(path):
    data = Path(path).read_bytes()
    partes, pos = [], 0
    while len(partes) < 4:          # P5, ancho, alto, maxval (saltando comentarios)
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        fin = pos
        while not data[fin:fin + 1].isspace():
            fin += 1
        partes.append(data[pos:fin])
        pos = fin
    ancho, alto = int(partes[1]), int(partes[2])
    return np.frombuffer(data[pos + 1:pos + 1 + ancho * alto], np.uint8).reshape(alto, ancho)


def fig_trayectorias(filas, orden, run, out, dataset="dataset_maps", mapa=None, n=4):
    run = Path(run)
    if mapa is None:
        # El mapa con más contraste entre controladores (más diferencia de éxito).
        tasas = {}
        for r in filas:
            tasas.setdefault(r["mapa"], {}).setdefault(r["controlador"], []).append(r["exito"])
        mapa = max(tasas, key=lambda m: np.ptp([np.mean(v) for v in tasas[m].values()]))
    manifest = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
    entrada = next(m for m in manifest if m["name"] == mapa)
    episodios = sorted({r["episodio"] for r in filas if r["mapa"] == mapa})[:n]
    img = _leer_pgm(Path(dataset) / entrada["map"].replace(".yaml", ".pgm"))[::4, ::4]
    fig, axes = plt.subplots(1, len(episodios), figsize=(1.75 * len(episodios) + 0.4, 2.3))
    axes = np.atleast_1d(axes)
    for ax, ep in zip(axes, episodios):
        ax.imshow(img, cmap="gray", extent=(-5, 5, -5, 5), vmin=0, vmax=255)
        for c in orden:
            f = run / "trayectorias" / c / f"{mapa}_ep_{ep:02d}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            t = d["tray"]
            if len(t):
                ax.plot(t[:, 1], t[:, 2], color=COLOR.get(c, GRIS), lw=1.6, label=CORTO.get(c, c))
                estado = next(r["estado"] for r in filas if r["controlador"] == c
                              and r["mapa"] == mapa and r["episodio"] == ep)
                if estado != "llegada":
                    ax.plot(t[-1, 1], t[-1, 2], "x", color=COLOR.get(c, GRIS), ms=7, mew=2)
            s, g = d["start"], d["goal"]
        ax.plot(s[0], s[1], "o", color=TEXTO, ms=5)
        ax.plot(g[0], g[1], "*", color=TEXTO, ms=10)
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"Episodio {ep}", fontsize=8)
    handles = [plt.Line2D([], [], color=COLOR.get(c, GRIS), lw=2, label=CORTO.get(c, c)) for c in orden]
    handles += [plt.Line2D([], [], color=TEXTO, marker="o", ls="", label="Inicio"),
                plt.Line2D([], [], color=TEXTO, marker="*", ms=9, ls="", label="Destino"),
                plt.Line2D([], [], color=TEXTO_2, marker="x", ls="", mew=2, label="No llega")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Recorridos en {mapa} (mapa de test)", fontsize=10)
    fig.tight_layout()
    guardar(fig, out, "fig_eval_trayectorias")
    return mapa


# ------------------------------------------------------------------ tablas
def _f(v, d=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def tabla_resumen(filas, orden, out):
    filas_tex = []
    for c in orden:
        rs = [r for r in filas if r["controlador"] == c]
        n = len(rs)
        pct = lambda e: 100 * sum(r["estado"] == e for r in rs) / n  # noqa: E731
        ok = exitos(filas, c)
        rt = ratio_nav2(filas, c) if c != "nav2" else np.array([1.0])
        filas_tex.append([
            nombre(c), str(n), _f(100 * np.mean([r["exito"] for r in rs]), 0),
            _f(100 * np.mean([r["choque"] for r in rs]), 0), _f(pct("atascado") + pct("timeout"), 0),
            _f(np.nanmedian(col(filas, c, "t_llegada", ok)), 1),
            _f(np.median(rt), 2) + ("" if c == "nav2" else f" ({len(rt)})"),
            _f(np.nanmedian(col(filas, c, "eficiencia", ok)), 2),
            _f(np.nanmedian(col(filas, c, "vel_media", ok)), 2),
            _f(np.nanmedian(col(filas, c, "dist_min_obst")), 2),
            _f(np.nanmedian(col(filas, c, "suavidad_w")), 2),
            _f(np.nanmedian(col(filas, c, "cpu_ms_por_s")) / 1000, 2),
            _f(np.nanmedian(col(filas, c, "cpu_pct")), 0),
            _f(np.nanmedian(col(filas, c, "rss_mb")), 0),
            _f(np.nanmedian(col(filas, c, "inferencia_ms")), 1)])
    cab = [r"Controlador", r"$n$", r"Éxito (\%)", r"Choques (\%)", r"Atascos (\%)",
           r"Tiempo (s)", r"Tiempo / Nav2", r"Eficiencia", r"$\bar v$ (m/s)", r"Dist.\ mín.\ (m)",
           r"$|\Delta\omega|$ (rad/s$^2$)", r"CPU (s/s)", r"CPU (\%)", r"RAM (MB)", r"Inferencia (ms)"]
    # Tabla traspuesta (una columna por controlador): cabe en una página.
    lineas = [r"\begin{table}[htbp]", r"\centering",
              r"\caption{Nav2 frente a las redes en los mapas de test. Tiempo, eficiencia y "
              r"velocidad: mediana en los episodios que resuelve cada controlador. Tiempo / Nav2: "
              r"mediana del cociente en los episodios que resuelven la red y Nav2 (entre paréntesis, "
              r"cuántos). Distancia mínima al obstáculo, suavidad y recursos: mediana por "
              r"episodio. CPU (s/s): segundos de CPU por segundo simulado; CPU (\%): de un núcleo "
              r"en tiempo real. Los recursos son solo del controlador (sin Gazebo ni AMCL).}",
              r"\label{tab:eval}", r"\begin{tabular}{l" + "r" * len(orden) + "}", r"\toprule",
              "Métrica & " + " & ".join(TEX.get(c, c) for c in orden) + r" \\", r"\midrule"]
    for j, nom in enumerate(cab[1:], 1):
        lineas.append(nom + " & " + " & ".join(f[j] for f in filas_tex) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "tabla_eval.tex").write_text("\n".join(lineas), encoding="utf-8")
    return filas_tex, cab


def tabla_mapas(filas, orden, out):
    mapas = sorted({r["mapa"] for r in filas})
    lineas = [r"\begin{table}[htbp]", r"\centering",
              r"\caption{Tasa de éxito (\%) por mapa de test.}", r"\label{tab:eval_mapas}",
              r"\begin{tabular}{l" + "r" * len(orden) + "}", r"\toprule",
              "Mapa & " + " & ".join(TEX.get(c, c) for c in orden) + r" \\", r"\midrule"]
    for m in mapas:
        vals = [np.mean([r["exito"] for r in filas if r["mapa"] == m and r["controlador"] == c] or [np.nan])
                for c in orden]
        lineas.append(m.replace("_", r"\_") + " & " + " & ".join(_f(100 * v, 0) for v in vals) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "tabla_eval_mapas.tex").write_text("\n".join(lineas), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/eval_test", help="Carpeta de evaluar.py")
    ap.add_argument("--out", default="resources")
    ap.add_argument("--dataset", default="dataset_maps")
    ap.add_argument("--mapa", help="Mapa de la figura de trayectorias (por defecto, el de más contraste)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    filas, orden = leer(args.run)
    fig_resultados(filas, orden, out)
    fig_recursos(filas, orden, out)
    fig_tiempos(filas, orden, out)
    mapa = fig_trayectorias(filas, orden, args.run, out, args.dataset, args.mapa)
    tabla_f, cab = tabla_resumen(filas, orden, out)
    tabla_mapas(filas, orden, out)
    print(f"{len(filas)} episodios; trayectorias de {mapa}; escrito en {out}/")
    ancho = max(len(c) for c in cab)
    print(" " * ancho + "".join(f"{CORTO.get(c, c):>14}" for c in orden))
    for j, nom in enumerate(cab[1:], 1):
        print(f"{nom:<{ancho}}" + "".join(f"{f[j]:>14}" for f in tabla_f))


if __name__ == "__main__":
    main()
