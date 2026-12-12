# Proyecto 3: ¿Se puede predecir el dólar en Chile?

> Parte de un portafolio de 3 proyectos de datos: **1** análisis de titulados de informática · **2** [pipeline de indicadores](https://github.com/pablo-1812/pipeline-indicadores-chile), que produce los datos · **3** este modelo.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pablo-1812/prediccion-dolar-chile/blob/main/notebooks/evaluacion_modelo.ipynb) ← evaluación paso a paso en un notebook

Un modelo de machine learning intenta predecir el cambio porcentual del dólar entre una observación y la siguiente. Lo importante del proyecto no es el pronóstico, sino **medir con honestidad si el modelo le gana a alternativas ingenuas**, usando solo datos que no vio al entrenar.

> El dólar es muy difícil de predecir. Este proyecto muestra cómo evaluar un modelo sin engañarse, y qué conclusión sale de los datos reales, sea cual sea.

## Pregunta y enfoque

- **Qué se predice:** el retorno porcentual de la próxima observación del dólar.
- **Modelo:** regresión Ridge (lineal, con regularización) sobre 9 variables: los 5 retornos anteriores y el promedio y la desviación de los últimos 5 y 20 retornos.
- **Alternativas ingenuas con las que se compara:**
  - *Persistencia:* "el precio no cambia" (retorno 0).
  - *Media histórica:* el retorno promedio visto hasta ese momento.
- **Validación walk-forward:** se entrena con el pasado, se predice un tramo de 20 observaciones y se repite avanzando en el tiempo. Nunca se mezclan datos del futuro en el entrenamiento, que es el error más común en proyectos de predicción con series de tiempo.
- **Contraste estadístico:** se mide cuánto menor es el error del modelo que el de la persistencia, y un estadístico *t* indica si esa diferencia es distinguible del azar (|t| ≥ 2).

## Datos

Usa el CSV que produce el proyecto `pipeline-indicadores-chile` ([repositorio](https://github.com/pablo-1812/pipeline-indicadores-chile); columnas `codigo`, `fecha`, `valor`), con datos de mindicador.cl. El script acepta una ruta local o la URL "raw" de GitHub:

```bash
python evaluar.py --csv https://raw.githubusercontent.com/pablo-1812/pipeline-indicadores-chile/main/data/valores.csv
```

Se necesitan al menos unas 270 observaciones del dólar. Si tienes menos, carga más historia en el pipeline con `python actualizar.py --anios 2022 2023 2024 2025 2026`.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt

python evaluar.py --csv data/valores.csv   # genera la carpeta resultados/
streamlit run app.py                       # app web
python simulacion.py                       # validación del método con datos sintéticos

pip install -r requirements-dev.txt
pytest
```

`evaluar.py` guarda en `resultados/`: `resumen.md` (tabla de métricas y conclusión), `evaluacion.png`, `metricas.csv` y `predicciones.csv`.

## Resultados con datos reales

Los resultados dependen de los datos que cargues, así que se generan al ejecutar `evaluar.py`: **copia aquí el contenido de `resultados/resumen.md`** y escribe tu lectura. Esta sección queda vacía a propósito para no mostrar cifras que no salieron de tu ejecución.

## ¿Cómo sé que el método de evaluación funciona?

`simulacion.py` lo prueba con datos donde se conoce la respuesta (20 series de 1.500 observaciones cada tipo):

| Serie simulada | El método declara ganador al modelo | *t* medio |
|---|---|---|
| Ruido puro (no hay nada que predecir) | 0 de 20 | -1,62 |
| Retorno que depende del anterior (sí hay señal) | 20 de 20 | +8,35 |

Es decir: no inventa mejoras donde no existen y detecta una señal cuando la hay. Además, en el ruido puro el modelo resultó significativamente peor que la persistencia en 6 de 20 casos: cuando no hay nada que aprender, predecir "no cambia" es difícil de batir, y el ruido de estimación del modelo lo deja algo peor. Por eso, si con datos reales el modelo no supera a la persistencia, es un resultado esperable y no un fallo del código.

## Decisiones de diseño

- **Variables sin fuga de datos:** la fila de la fecha *t* solo usa retornos hasta *t-1*. Una prueba automática lo verifica alterando datos futuros.
- **El walk-forward no ve el futuro:** otra prueba inserta un valor absurdo en el futuro y comprueba que las predicciones anteriores no cambian.
- **Modelo simple a propósito:** con pocos datos y mucho ruido, un modelo complejo se sobreajusta. Ridge es una línea base razonable.
- **El veredicto se escribe solo y con cautela:** "supera", "no se distingue" o "es peor", siempre acompañado del estadístico y de la advertencia de que una muestra no garantiza el futuro.

## Limitaciones

- **Un solo indicador y variables basadas solo en sus propios retornos.** No usa cobre, tasas, noticias ni variables externas, que son las que en la práctica mueven el dólar.
- **El estadístico *t* es aproximado:** supone que las diferencias de error entre días son independientes, y no lo son del todo.
- **El dólar no tiene datos en fines de semana ni feriados;** un lunes compara contra el viernes.
- **Pronosticar el retorno no es lo mismo que operar con él:** no se consideran costos ni se evalúa ninguna estrategia de inversión.
- El pronóstico de la app es un ejercicio educativo, no una recomendación financiera.

## Estructura

```
prediccion/modelo.py     variables, walk-forward, métricas, comparación y veredicto
evaluar.py               evaluación sobre datos reales; guarda tablas, gráfico y resumen
simulacion.py            validación del método con datos sintéticos
app.py                   app web en Streamlit
notebooks/               evaluacion_modelo.ipynb: la evaluación paso a paso (Colab)
tests/test_modelo.py     10 pruebas
data/                    aquí va valores.csv (copiado del pipeline)
resultados/              salida de evaluar.py
```

## Próximos pasos

- Agregar variables externas (precio del cobre, tasas) y ver si alguna aporta información.
- Probar otros modelos (árboles, gradient boosting) manteniendo la misma validación.
- Evaluar con la UF o el euro y comparar.
