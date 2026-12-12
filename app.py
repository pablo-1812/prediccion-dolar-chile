"""App web (Streamlit): evaluación honesta de un modelo que intenta predecir el dólar.

Ejecutar:  streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st

from prediccion import modelo

st.set_page_config(page_title="¿Se puede predecir el dólar?", layout="wide")
st.title("¿Se puede predecir el dólar en Chile?")
st.write(
    "Un modelo simple intenta predecir el cambio porcentual del dólar entre una observación y la siguiente. "
    "Lo importante no es el pronóstico, sino **si el modelo le gana a alternativas ingenuas**, "
    "medido siempre sobre datos que no vio al entrenar."
)

origen = st.sidebar.text_input(
    "CSV del pipeline (ruta o URL)", os.environ.get("VALORES_CSV", "data/valores.csv")
)
indicador = st.sidebar.selectbox("Indicador", ["dolar", "euro"])


@st.cache_data(ttl=3600)
def correr(origen: str, indicador: str):
    serie = modelo.cargar_serie(origen, indicador)
    return serie, modelo.evaluar(serie), modelo.pronosticar_siguiente(serie)


try:
    serie, resultado, pronostico = correr(origen, indicador)
except (OSError, ValueError) as error:
    st.error(f"No se pudo evaluar: {error}")
    st.stop()

c = resultado["comparacion"]
st.subheader("Resultado")
st.info(resultado["veredicto"])

col1, col2, col3 = st.columns(3)
col1.metric("Observaciones evaluadas", f"{c['n']:,}")
col2.metric("Mejora del error vs. persistencia", f"{c['mejora_mae_pct']:+.1f}%")
col3.metric("Estadístico t", f"{c['t']:+.2f}", help="Con |t| menor a 2, la diferencia es compatible con el azar.")

st.dataframe(resultado["metricas"].round(3))
st.caption(
    "Persistencia: predice que el precio no cambia. Media histórica: predice el retorno promedio visto hasta entonces. "
    "MAE y RMSE están en puntos porcentuales de variación."
)

res = resultado["predicciones"]
ventaja = ((res["real"] - res["persistencia"]).abs() - (res["real"] - res["modelo"]).abs()).cumsum()
st.subheader("Ventaja acumulada del modelo sobre la persistencia")
st.line_chart(ventaja)
st.caption("Si la línea sube de forma sostenida, el modelo acierta más que predecir 'no cambia'. Si oscila o baja, no.")

st.subheader("Pronóstico para la próxima observación")
st.write(
    f"Retorno esperado: **{pronostico['retorno_pct']:+.3f}%** "
    f"(de {pronostico['ultimo_valor']:,.2f} a {pronostico['valor_estimado']:,.2f})."
)
st.warning(
    "Ejercicio educativo. No es una recomendación financiera ni una herramienta para operar: "
    "si el modelo no supera a la persistencia, este pronóstico no aporta información."
)
