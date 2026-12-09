BCT · Predicción de incumplimiento de pago de tarjetas de crédito
Modelo XGBoost v1.0.0 (umbral 0.2935) que prioriza a los clientes que el área de
Pagos y Recuperos contacta antes del cierre de ciclo. Dataset: Default of Credit Card Clients (Taiwán, 2005).
Preparar el entorno (Python 3.13)
```bash
pip install -r requirements.txt
```
Obtener los datos
La sección 2.2 del notebook descarga el dataset de Kaggle y genera `train_raw.csv`, `test_raw.csv` y
`prod_raw.csv` (partición 60/20/20, estratificada, semilla 42). Si no están disponibles, la sección 8.0
los regenera con el mismo código.
Notebook
`TP_Integrador_Grupal.ipynb` contiene el trabajo completo y se ejecuta en Colab o localmente:
entendimiento del problema, preparación, modelado y selección (secciones 1 a 7), y despliegue,
monitoreo e interpretación del modelo (secciones 8 a 10).
Proceso mensual por lotes
```bash
python predecir_lote.py clientes.csv predicciones.csv
```
Entrada: un CSV con la columna `ID` y los 23 predictores originales.
Salida: `ID`, `probabilidad`, `prediccion`, `contactar` y `revisar_datos` para cada cliente.
Bitácora: cada ejecución agrega una fila por cliente en `bitacora_predicciones.csv`
(fecha y hora, versión, identificador de la predicción, resumen de la entrada, probabilidad, predicción y tiempo).
El modelo publicado es el paquete MLflow de la carpeta `model/`.
Compatibilidad entre sistemas operativos
XGBoost guarda el estado de su generador aleatorio con un formato que depende del sistema operativo.
`cargar_modelo.py` permite cargar en Windows un modelo guardado en Linux (Colab) y viceversa, sin modificar las predicciones.
## 7. Estado del proyecto

En desarrollo.
