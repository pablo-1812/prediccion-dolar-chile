"""Valida el método de evaluación con datos donde SÍ conocemos la respuesta.

1. Ruido puro (caminata aleatoria): no hay nada que predecir. Un buen método de
   evaluación no debería declarar ganador al modelo.
2. Serie con señal (cada retorno depende del anterior): sí hay algo que aprender.
   Un buen método debería detectarlo.

Si el método fallara en alguno de los dos casos, sus conclusiones sobre el dólar
real no valdrían nada. Uso:  python simulacion.py --semillas 20
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from prediccion import modelo


def a_serie(retornos_pct) -> pd.Series:
    precios = 900 * np.cumprod(1 + np.asarray(retornos_pct) / 100)
    return pd.Series(precios, index=pd.bdate_range("2019-01-01", periods=len(precios)), name="dolar")


def ruido(semilla: int, n: int) -> pd.Series:
    return a_serie(np.random.default_rng(semilla).normal(0, 0.5, n))


def con_senal(semilla: int, n: int, phi: float = 0.5) -> pd.Series:
    rng = np.random.default_rng(semilla)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + rng.normal(0, 0.5)
    return a_serie(r)


def correr(generador, semillas: int, n: int) -> np.ndarray:
    return np.array([modelo.evaluar(generador(1000 + s, n))["comparacion"]["t"] for s in range(semillas)])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--semillas", type=int, default=20, help="cuántas series simuladas por caso")
    parser.add_argument("--n", type=int, default=1500, help="largo de cada serie")
    args = parser.parse_args(argv)

    t_ruido = correr(ruido, args.semillas, args.n)
    t_senal = correr(con_senal, args.semillas, args.n)
    u = modelo.UMBRAL_T
    print(f"{args.semillas} series de cada tipo, {args.n} observaciones, umbral |t| = {u}\n")
    print("Ruido puro (no hay nada que predecir):")
    print(f"  t medio = {t_ruido.mean():+.2f} | el método declara ganador al modelo en {(t_ruido >= u).sum()} de {args.semillas}")
    print(f"  el modelo resulta significativamente peor en {(t_ruido <= -u).sum()} de {args.semillas}")
    print("Serie con señal (retorno depende del anterior):")
    print(f"  t medio = {t_senal.mean():+.2f} | el método declara ganador al modelo en {(t_senal >= u).sum()} de {args.semillas}")


if __name__ == "__main__":
    main()
