"""Pronóstico del retorno del dólar con validación walk-forward y baselines.

Idea central: el dólar es muy difícil de predecir, así que un modelo solo vale si
supera a alternativas ingenuas. Todo el módulo está pensado para medir eso sin
engañarse: las variables no usan información futura y la evaluación entrena
siempre con el pasado y prueba con el futuro.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REZAGOS = 5
MIN_ENTRENAMIENTO = 250  # observaciones mínimas antes de empezar a evaluar (~1 año hábil)
PASO = 20                # cada cuántas observaciones se vuelve a entrenar
UMBRAL_T = 2.0           # |t| mínimo para decir que una diferencia no parece azar


def cargar_serie(origen, codigo: str = "dolar") -> pd.Series:
    """Lee la serie desde el CSV que exporta el proyecto pipeline-indicadores-chile.

    `origen` puede ser una ruta local o una URL (por ejemplo, la versión 'raw' de GitHub).
    El CSV tiene las columnas: codigo, fecha, valor.
    """
    df = pd.read_csv(origen)
    df = df[df["codigo"] == codigo]
    if df.empty:
        raise ValueError(f"No hay datos del indicador '{codigo}' en {origen}")
    serie = pd.Series(df["valor"].to_numpy(dtype=float), index=pd.to_datetime(df["fecha"]), name=codigo)
    serie = serie.sort_index()
    return serie[~serie.index.duplicated(keep="last")]


def retornos(serie: pd.Series) -> pd.Series:
    """Variación porcentual entre observaciones consecutivas."""
    return (serie / serie.shift(1) - 1) * 100


def _matriz(r: pd.Series, rezagos: int) -> pd.DataFrame:
    """Variables explicativas. La fila de la fecha t solo usa retornos de t-1 hacia atrás."""
    X = pd.DataFrame({f"ret_t-{k}": r.shift(k) for k in range(1, rezagos + 1)})
    previo = r.shift(1)
    for ventana in (5, 20):
        X[f"media_{ventana}"] = previo.rolling(ventana).mean()
        X[f"desv_{ventana}"] = previo.rolling(ventana).std()
    return X


def crear_variables(serie: pd.Series, rezagos: int = REZAGOS) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y): variables y retorno a predecir, sin filas incompletas."""
    r = retornos(serie)
    datos = _matriz(r, rezagos).assign(objetivo=r).dropna()
    return datos.drop(columns="objetivo"), datos["objetivo"]


def variables_siguiente(serie: pd.Series, rezagos: int = REZAGOS) -> pd.DataFrame:
    """Fila de variables para predecir la próxima observación (aún desconocida)."""
    siguiente = serie.index[-1] + pd.offsets.BDay(1)
    ampliada = pd.concat([serie, pd.Series([np.nan], index=[siguiente], name=serie.name)])
    fila = _matriz(retornos(ampliada), rezagos).iloc[[-1]]
    if fila.isna().to_numpy().any():
        raise ValueError("No hay suficientes datos recientes para armar las variables.")
    return fila


def nuevo_modelo(alpha: float = 1.0):
    """Regresión lineal con regularización (Ridge): simple, rápida y difícil de sobreajustar."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def walk_forward(
    X: pd.DataFrame, y: pd.Series, min_train: int = MIN_ENTRENAMIENTO, paso: int = PASO, alpha: float = 1.0
) -> pd.DataFrame:
    """Predice cada tramo entrenando solo con datos anteriores a ese tramo.

    Devuelve, para cada fecha evaluada: el retorno real, el del modelo y el de dos
    alternativas ingenuas ('persistencia': el precio no cambia; 'media_historica':
    el retorno promedio visto hasta entonces).
    """
    n = len(y)
    pred, media = np.full(n, np.nan), np.full(n, np.nan)
    for inicio in range(min_train, n, paso):
        fin = min(inicio + paso, n)
        modelo = nuevo_modelo(alpha).fit(X.iloc[:inicio], y.iloc[:inicio])
        pred[inicio:fin] = modelo.predict(X.iloc[inicio:fin])
        media[inicio:fin] = y.iloc[:inicio].mean()
    res = pd.DataFrame(
        {"real": y.to_numpy(), "modelo": pred, "persistencia": 0.0, "media_historica": media}, index=y.index
    )
    return res.iloc[min_train:]


def metricas(res: pd.DataFrame) -> pd.DataFrame:
    """Error absoluto medio (MAE), raíz del error cuadrático medio (RMSE) y aciertos de dirección."""
    filas = {}
    se_movio = res["real"] != 0
    for nombre in ("modelo", "persistencia", "media_historica"):
        error = res["real"] - res[nombre]
        if nombre == "persistencia":
            aciertos = np.nan  # no predice dirección
        else:
            aciertos = float((np.sign(res[nombre][se_movio]) == np.sign(res["real"][se_movio])).mean() * 100)
        filas[nombre] = {
            "MAE (%)": float(error.abs().mean()),
            "RMSE (%)": float(np.sqrt((error**2).mean())),
            "aciertos de dirección (%)": aciertos,
        }
    return pd.DataFrame(filas).T


def comparar(res: pd.DataFrame, base: str = "persistencia") -> dict:
    """Contrasta el error del modelo con el de una alternativa ingenua.

    Para cada fecha se calcula cuánto menor fue el error del modelo (positivo = el
    modelo acertó más). El estadístico t divide el promedio de esa diferencia por su
    error estándar: con |t| menor a 2, la diferencia es compatible con el azar.
    (Es una aproximación: supone diferencias independientes entre días.)
    """
    ventaja = (res["real"] - res[base]).abs() - (res["real"] - res["modelo"]).abs()
    n = len(ventaja)
    media = float(ventaja.mean())
    error_estandar = float(ventaja.std(ddof=1) / np.sqrt(n))
    t = media / error_estandar if error_estandar > 0 else 0.0
    mae_base = float((res["real"] - res[base]).abs().mean())
    return {
        "base": base,
        "n": n,
        "mejora_mae_pct": media / mae_base * 100 if mae_base else 0.0,
        "t": t,
    }


def veredicto(comparacion: dict) -> str:
    """Conclusión en palabras, sin exagerar lo que los datos permiten decir."""
    t, base, mejora = comparacion["t"], comparacion["base"], comparacion["mejora_mae_pct"]
    if t >= UMBRAL_T:
        return (
            f"En esta muestra el modelo supera a la alternativa '{base}': su error absoluto medio es "
            f"{mejora:.1f}% menor (t = {t:.2f}). Una muestra y un período no garantizan que siga igual."
        )
    if t <= -UMBRAL_T:
        return (
            f"En esta muestra el modelo es peor que la alternativa '{base}': su error es "
            f"{abs(mejora):.1f}% mayor (t = {t:.2f})."
        )
    return (
        f"En esta muestra el modelo no se distingue de la alternativa '{base}' "
        f"(diferencia de {mejora:+.1f}% en el error, t = {t:.2f}, dentro de lo que explicaría el azar)."
    )


def evaluar(
    serie: pd.Series,
    rezagos: int = REZAGOS,
    min_train: int = MIN_ENTRENAMIENTO,
    paso: int = PASO,
    alpha: float = 1.0,
) -> dict:
    """Evaluación completa: predicciones, métricas, comparación con la persistencia y veredicto."""
    X, y = crear_variables(serie, rezagos)
    if len(y) < min_train + paso:
        raise ValueError(
            f"Muy pocos datos: hay {len(y)} observaciones utilizables y se necesitan al menos {min_train + paso}. "
            "Carga más historia con `python actualizar.py --anios ...` en el proyecto del pipeline."
        )
    res = walk_forward(X, y, min_train, paso, alpha)
    comparacion = comparar(res)
    return {
        "predicciones": res,
        "metricas": metricas(res),
        "comparacion": comparacion,
        "veredicto": veredicto(comparacion),
    }


def pronosticar_siguiente(serie: pd.Series, rezagos: int = REZAGOS, alpha: float = 1.0) -> dict:
    """Retorno esperado para la próxima observación, entrenando con toda la historia."""
    X, y = crear_variables(serie, rezagos)
    retorno = float(nuevo_modelo(alpha).fit(X, y).predict(variables_siguiente(serie, rezagos))[0])
    ultimo = float(serie.iloc[-1])
    return {"retorno_pct": retorno, "ultimo_valor": ultimo, "valor_estimado": ultimo * (1 + retorno / 100)}
