# Predicción de incumplimiento de pago de tarjetas de crédito

## Trabajo Práctico Integrador – 2026

**Universidad:** Universidad de Buenos Aires (UBA).

**Materia:** ME72V – Implementación de Modelos de Aprendizaje Automático.

**Integrantes:** Franco Cavalli, Diego Agustín Cuello y María Paula Ross Tacco.

## 1. Objetivo del proyecto

Desarrollar e implementar un modelo de aprendizaje automático que permita anticipar el incumplimiento de pago de clientes de tarjetas de crédito.

Se plantea un escenario de negocio ficticio correspondiente al Banco Comercial de Taiwán (BCT), cuyo área de Cobranzas y Recuperos busca mejorar la asignación de los recursos destinados a las acciones preventivas, manteniendo un volumen de alertas comparable al de la estrategia tradicional basada en los antecedentes de atraso.

## 2. Conjunto de datos

Se utiliza el dataset Default of Credit Card Clients.

- 30.000 clientes de tarjetas de crédito de Taiwán.
- 23 predictores originales.
- Información correspondiente al período abril-septiembre de 2005.
- Variable objetivo: incumplimiento de pago durante el mes siguiente.

Fuente: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

### Partición de los datos

| Conjunto | Registros | Proporción |
|---|---:|---:|
| Entrenamiento | 18.000 | 60 % |
| Evaluación offline | 6.000 | 20 % |
| Producción simulada | 6.000 | 20 % |

Se utiliza una partición aleatoria estratificada con semilla 42, reservando el lote de producción hasta la etapa de monitoreo.

## 3. Etapas del proyecto

- Entendimiento del problema de negocio.
- Análisis exploratorio y preparación de los datos.
- Ingeniería de predictores y construcción del pipeline.
- Entrenamiento y optimización de hiperparámetros.
- Seguimiento de experimentos.
- Evaluación, análisis de errores y equidad.
- Selección y despliegue del modelo.
- Monitoreo e interpretación.
- Identificación de limitaciones y propuestas de refinamiento.

## 4. Estructura del repositorio

| Archivo o carpeta | Contenido |
|---|---|
| TP_Integrador_Grupal_Cavalli_Cuello_Ross.ipynb | Notebook principal del trabajo integrador. |
| notebooks/ | Notebooks y análisis complementarios. |
| data/ | Conjuntos de datos y lote de producción. |
| src/ | Scripts de transformación, carga del modelo y predicción por lotes. |
| models/ | Modelo seleccionado empaquetado mediante MLflow. |
| outputs/ | Predicciones de producción y bitácora. |
| requirements.txt | Dependencias del proyecto. |
| README.md | Documentación e instrucciones de ejecución. |

## 5. Preparación del entorno

Se utiliza Python 3.13 como entorno de referencia para la operacionalización del modelo.

Desde la raíz del repositorio, instalar las dependencias mediante:

```bash
pip install -r requirements.txt
```

El análisis mediante Error Analysis Dashboard utiliza un entorno específico. Las instrucciones correspondientes se encuentran en su notebook complementario.

El paquete MLflow conserva sus propios archivos de configuración y dependencias.

## 6. Obtención y preparación de los datos

El notebook principal incluye la descarga del dataset desde Kaggle y la generación de los archivos:

- train_raw.csv
- test_raw.csv
- prod_raw.csv

La preparación de los datos y la construcción de los predictores derivados se realizan mediante las funciones incluidas en transformaciones.py.

Las transformaciones se encuentran integradas al pipeline del modelo para garantizar su aplicación consistente durante el entrenamiento y la predicción.

## 7. Ejecución de los notebooks

El notebook TP_Integrador_Grupal_Cavalli_Cuello_Ross.ipynb contiene el desarrollo integrado del trabajo.

Se recomienda ejecutarlo en Google Colab, respetando el orden de sus secciones y configurando las rutas de acceso a los archivos.

Los notebooks complementarios contienen análisis adicionales de desempeño, selección de umbrales, errores y equidad.

## 8. Modelo seleccionado

Se seleccionó XGBoost con predictores derivados, considerando su desempeño predictivo y su adecuación al criterio de éxito establecido desde la perspectiva del negocio.

- Algoritmo: XGBoost.
- Versión: 1.0.0.
- Umbral de clasificación: 0.293468713760376.
- Empaquetado: MLflow.
- Modalidad de despliegue: predicción por lotes.

El modelo devuelve probabilidades estimadas de incumplimiento, sobre las cuales se aplica el umbral de clasificación seleccionado.

## 9. Ejecución del proceso de predicción por lotes

El script src/predecir_lote.py permite ejecutar el modelo independientemente del notebook de desarrollo.

Desde la raíz del repositorio:

```bash
python src/predecir_lote.py data/clientes_mes.csv outputs/predicciones_prueba.csv --modelo models --bitacora outputs/bitacora_prueba.csv
```

### Entrada

Archivo CSV que contiene el identificador ID y los 23 predictores originales.

### Salida

Archivo CSV con los siguientes campos:

- ID.
- probabilidad.
- prediccion.
- contactar.
- revisar_datos.

Los registros con datos faltantes se identifican mediante el indicador revisar_datos.

### Bitácora

Cada ejecución registra información correspondiente a las predicciones realizadas, incluyendo fecha y hora, versión del modelo, identificador de la predicción, resumen de los datos de entrada, valores faltantes, probabilidad, clasificación, umbral y tiempo de ejecución.

Los resultados originales correspondientes al lote de producción se encuentran en:

- outputs/predicciones_mes.csv
- outputs/bitacora_predicciones.csv

El comando de ejemplo genera archivos de prueba independientes para preservar los resultados originales de la entrega.

### Compatibilidad entre sistemas operativos

El módulo cargar_modelo.py contempla diferencias en la representación del estado del generador aleatorio de XGBoost entre Linux y Windows, permitiendo recuperar el modelo sin modificar sus archivos originales.

## 10. Principales resultados

| Indicador | Evaluación offline | Producción simulada |
|---|---:|---:|
| Recall | 53,3 % | 56,7 % |
| Precisión | 53,5 % | 54,5 % |
| AUC-ROC | 0,778 | 0,794 |
| Alertas | 1.322 | 1.382 |

Respecto de la línea base de negocio, XGBoost permitió identificar 58 incumplidores adicionales y reducir en 46 los falsos positivos durante la evaluación offline.

En producción simulada se mantuvo la mejora respecto de la estrategia tradicional.

Dado que los conjuntos de datos corresponden al mismo período histórico, estos resultados no permiten establecer conclusiones sobre la estabilidad temporal del modelo.

## 11. Monitoreo e interpretación

Se implementaron análisis de:

- Desempeño predictivo en producción.
- Intervalos de confianza.
- Detección de desvíos en las distribuciones.
- Simulación de cambios en la composición de la cartera.
- Criterios de monitoreo y reentrenamiento.
- Importancia global de los predictores.
- Interpretación de predicciones individuales.

Los resultados y las propuestas de refinamiento se desarrollan en el informe grupal y en los notebooks correspondientes.

## 12. Organización del trabajo

El desarrollo se planificó mediante sprints cortos y una distribución de responsabilidades entre los integrantes.

| Sprint | Período | Responsable | Actividades |
|---|---|---|---|
| 1 | 30/11 al 02/12 | Franco | Entendimiento, adquisición y preparación de datos. |
| 2 | 03/12 al 05/12 | Paula | Entrenamiento, experimentación, evaluación y selección. |
| 3 | 06/12 al 08/12 | Diego | Despliegue, monitoreo e interpretación. |
| Cierre | 08/12 | Todos | Integración y revisión final. |

## 13. Herramientas utilizadas

- Python.
- Google Colab.
- Scikit-learn.
- XGBoost.
- Scikit-optimize.
- Fairlearn.
- Error Analysis Dashboard.
- Comet ML.
- MLflow.
- GitHub.
- Google Drive.

Los enlaces a los notebooks, experimentos y materiales complementarios se presentan en el Anexo A del informe grupal.

## 14. Estado del proyecto

Desarrollo académico finalizado, con modelo empaquetado, despliegue por lotes y monitoreo sobre un conjunto de producción simulada.

Se identificaron limitaciones y oportunidades de refinamiento para futuras iteraciones del modelo y de la estrategia de decisión desde la perspectiva del negocio.
