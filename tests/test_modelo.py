"""Pruebas del modelo con series sintéticas cuyo comportamiento conocemos."""

import numpy as np
import pandas as pd
import pytest

from prediccion import modelo


def serie_desde_retornos(retornos_pct, inicio="2019-01-01") -> pd.Series:
    precios = 900 * np.cumprod(1 + np.asarray(retornos_pct) / 100)
    indice = pd.bdate_range(inicio, periods=len(precios))
    return pd.Series(precios, index=indice, name="dolar")


def caminata_aleatoria(n=1500, semilla=1):
    """Retornos sin ninguna estructura: no hay nada que predecir."""
    return serie_desde_retornos(np.random.default_rng(semilla).normal(0, 0.5, n))


def serie_con_senal(n=1500, phi=0.5, semilla=2):
    """Cada retorno depende del anterior: un buen modelo debería detectarlo."""
    rng = np.random.default_rng(semilla)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + rng.normal(0, 0.5)
    return serie_desde_retornos(r)


def test_las_variables_no_usan_informacion_futura():
    serie = caminata_aleatoria(400)
    X1, _ = modelo.crear_variables(serie)

    alterada = serie.copy()
    alterada.iloc[-10:] *= 1.5  # cambiamos solo los últimos días
    X2, _ = modelo.crear_variables(alterada)

    # Las filas anteriores a la alteración deben ser idénticas
    pd.testing.assert_frame_equal(X1.iloc[:-12], X2.iloc[:-12])


def test_walk_forward_no_ve_el_futuro():
    serie = caminata_aleatoria(600)
    X, y = modelo.crear_variables(serie)
    base = modelo.walk_forward(X, y, min_train=250, paso=20)

    y_roto = y.copy()
    k = 400                      # un dato absurdo en el futuro de las primeras predicciones
    y_roto.iloc[k] = 1000.0
    roto = modelo.walk_forward(X, y_roto, min_train=250, paso=20)

    antes = base.index[base.index <= y.index[k - 1]]
    pd.testing.assert_series_equal(base.loc[antes, "modelo"], roto.loc[antes, "modelo"])
    pd.testing.assert_series_equal(base.loc[antes, "media_historica"], roto.loc[antes, "media_historica"])


def test_walk_forward_evalua_solo_despues_del_entrenamiento_minimo():
    X, y = modelo.crear_variables(caminata_aleatoria(600))
    res = modelo.walk_forward(X, y, min_train=250, paso=20)
    assert len(res) == len(y) - 250
    assert res["modelo"].notna().all()


def test_en_una_caminata_aleatoria_el_modelo_nunca_figura_como_ganador():
    # Sin nada que aprender, predecir "no cambia" es difícil de batir y el ruido de
    # estimación del modelo lo deja igual o algo peor. Lo que no debe ocurrir es que
    # el método declare una mejora que no existe.
    resultado = modelo.evaluar(caminata_aleatoria())
    assert resultado["comparacion"]["t"] < modelo.UMBRAL_T
    assert "supera" not in resultado["veredicto"]


def test_si_hay_senal_el_modelo_la_detecta():
    resultado = modelo.evaluar(serie_con_senal())
    assert resultado["comparacion"]["t"] > modelo.UMBRAL_T
    assert resultado["comparacion"]["mejora_mae_pct"] > 0
    assert "supera" in resultado["veredicto"]
    assert resultado["metricas"].loc["modelo", "aciertos de dirección (%)"] > 55


def test_metricas_tienen_el_formato_esperado():
    m = modelo.evaluar(serie_con_senal(900))["metricas"]
    assert list(m.index) == ["modelo", "persistencia", "media_historica"]
    assert m.loc["persistencia", "aciertos de dirección (%)"] != m.loc["persistencia", "aciertos de dirección (%)"]  # NaN
    assert (m["RMSE (%)"] >= m["MAE (%)"]).all()


def test_pocos_datos_da_un_error_claro():
    with pytest.raises(ValueError, match="Muy pocos datos"):
        modelo.evaluar(caminata_aleatoria(200))


def test_variables_siguiente_tiene_las_mismas_columnas():
    serie = caminata_aleatoria(300)
    X, _ = modelo.crear_variables(serie)
    fila = modelo.variables_siguiente(serie)
    assert list(fila.columns) == list(X.columns) and len(fila) == 1


def test_pronosticar_siguiente_devuelve_un_valor_coherente():
    serie = serie_con_senal(600)
    p = modelo.pronosticar_siguiente(serie)
    assert np.isfinite(p["retorno_pct"])
    assert p["valor_estimado"] == pytest.approx(p["ultimo_valor"] * (1 + p["retorno_pct"] / 100))


def test_cargar_serie_filtra_el_indicador_y_ordena(tmp_path):
    csv = tmp_path / "valores.csv"
    pd.DataFrame(
        {
            "codigo": ["uf", "dolar", "dolar", "dolar"],
            "fecha": ["2026-01-02", "2026-01-05", "2026-01-02", "2026-01-05"],
            "valor": [39000.0, 931.0, 930.0, 932.0],
        }
    ).to_csv(csv, index=False)
    serie = modelo.cargar_serie(csv, "dolar")
    assert list(serie.index) == list(pd.to_datetime(["2026-01-02", "2026-01-05"]))
    assert serie.iloc[-1] == 932.0  # ante fechas repetidas se queda con la última
    with pytest.raises(ValueError):
        modelo.cargar_serie(csv, "euro")
