"""Evalúa el modelo sobre los datos reales y guarda tablas, un gráfico y un resumen.

Uso:
    python evaluar.py --csv data/valores.csv
    python evaluar.py --csv https://raw.githubusercontent.com/<usuario>/pipeline-indicadores-chile/main/data/valores.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: sirve en servidores y en GitHub Actions
import matplotlib.pyplot as plt

from prediccion import modelo


def grafico(res, ruta: Path) -> None:
    fig, (arriba, abajo) = plt.subplots(2, 1, figsize=(10, 7))

    ultimos = res.tail(60)
    arriba.plot(ultimos.index, ultimos["real"], label="Real", color="#1f77b4", linewidth=1.3)
    arriba.plot(ultimos.index, ultimos["modelo"], label="Modelo", color="#d62728", linewidth=1.3)
    arriba.axhline(0, color="gray", linewidth=0.8, label="Persistencia (sin cambio)")
    arriba.set_title("Retorno diario: real vs. modelo (últimas 60 observaciones evaluadas)")
    arriba.set_ylabel("Retorno (%)")
    arriba.legend()

    ventaja = ((res["real"] - res["persistencia"]).abs() - (res["real"] - res["modelo"]).abs()).cumsum()
    abajo.plot(ventaja.index, ventaja, color="#2ca02c", linewidth=1.3)
    abajo.axhline(0, color="gray", linewidth=0.8)
    abajo.set_title("Ventaja acumulada del modelo sobre la persistencia (sube = el modelo acierta más)")
    abajo.set_ylabel("Error evitado (puntos %)")

    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def resumen(serie, resultado) -> str:
    c = resultado["comparacion"]
    tabla = resultado["metricas"].round(3).astype(object).fillna("–").to_markdown()
    return (
        f"# Resultados de la evaluación\n\n"
        f"- **Indicador:** {serie.name}, {serie.index[0].date()} a {serie.index[-1].date()} ({len(serie)} observaciones)\n"
        f"- **Observaciones evaluadas (walk-forward):** {c['n']}\n\n"
        f"{tabla}\n\n"
        f"**Conclusión:** {resultado['veredicto']}\n\n"
        f"![Evaluación](evaluacion.png)\n"
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default="data/valores.csv", help="CSV del pipeline (ruta o URL)")
    parser.add_argument("--indicador", default="dolar")
    parser.add_argument("--salida", default="resultados")
    args = parser.parse_args(argv)

    serie = modelo.cargar_serie(args.csv, args.indicador)
    resultado = modelo.evaluar(serie)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    resultado["predicciones"].to_csv(salida / "predicciones.csv")
    resultado["metricas"].to_csv(salida / "metricas.csv")
    grafico(resultado["predicciones"], salida / "evaluacion.png")
    (salida / "resumen.md").write_text(resumen(serie, resultado), encoding="utf-8")

    print(resultado["metricas"].round(3).to_string())
    print("\n" + resultado["veredicto"])
    print(f"\nArchivos guardados en {salida}/")


if __name__ == "__main__":
    main()
