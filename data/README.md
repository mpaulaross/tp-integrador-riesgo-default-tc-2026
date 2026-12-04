# Conjunto de datos

Dataset: Default of Credit Card Clients.

Fuente: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

| Archivo | Descripción |
|---|---|
| UCI_Credit_Card.csv | Dataset original: 30.000 registros. |
| train_raw.csv | Entrenamiento: 18.000 registros (60%). |
| test_raw.csv | Evaluación offline: 6.000 registros (20%). |
| prod_raw.csv | Producción simulada: 6.000 registros (20%). |

Las particiones fueron realizadas mediante muestreo aleatorio estratificado, utilizando random_state=42.

El conjunto de producción se reserva exclusivamente para la etapa de monitoreo.
