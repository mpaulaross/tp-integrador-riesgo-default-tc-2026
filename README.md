# Riesgo de default de clientes de tarjetas de crédito

## Trabajo Práctico Integrador — 2026

**Materia:** Implementación de modelos de aprendizaje automático.

**Integrantes:** Franco, Paula y Diego.

## 1. Objetivo del proyecto

Desarrollar y operacionalizar un modelo de aprendizaje automático que permita anticipar el riesgo de incumplimiento de pago de clientes de tarjetas de crédito, a partir de su historial financiero y crediticio de los últimos seis meses.

El modelo busca contribuir a la gestión preventiva del riesgo, proporcionando información para la evaluación de la exposición crediticia y la planificación de posibles acciones preventivas.

## 2. Conjunto de datos

Se utiliza el dataset *Default of Credit Card Clients*, disponible en el repositorio UCI Machine Learning Repository.

- 30.000 clientes de tarjetas de crédito de Taiwán.
- 23 predictores originales.
- Información correspondiente al período abril-septiembre de 2005.
- Variable objetivo binaria: incumplimiento de pago durante el mes siguiente (1: incumple; 0: no incumple).

**Fuente:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

### Partición de los datos

| Conjunto | Registros | Proporción |
|---|---:|---:|
| Entrenamiento | 18.000 | 60% |
| Evaluación offline | 6.000 | 20% |
| Producción simulada | 6.000 | 20% |

Se utiliza una partición aleatoria estratificada, reservando el lote de producción hasta la etapa de monitoreo.

## 3. Etapas del proyecto

- Entendimiento del problema de negocio y de los datos.
- Análisis exploratorio y preparación de los datos.
- Ingeniería de predictores y construcción del pipeline.
- Entrenamiento, búsqueda de hiperparámetros y seguimiento de experimentos.
- Evaluación, análisis de errores, equidad y selección del modelo.
- Persistencia y despliegue.
- Monitoreo e interpretación del modelo.

## 4. Herramientas

- Python.
- Google Colab.
- Scikit-learn.
- Comet ML.
- MLflow.
- GitHub.

## 5. Organización del trabajo

El proyecto se organiza en sprints cortos, con una distribución de tareas y responsabilidades entre los integrantes.

| Sprint | Período | Responsable | Actividades |
|---|---|---|---|
| 1 | 30/11 al 02/12 | Franco | Entendimiento, adquisición y preparación de datos. |
| 2 | 03/12 al 05/12 | Paula | Entrenamiento, experimentación, evaluación y selección. |
| 3 | 06/12 al 08/12 | Diego | Despliegue, monitoreo e interpretación. |
| Cierre | 08/12 | Todos | Integración y revisión final. |

## 6. Instrucciones de ejecución

El desarrollo se realiza mediante el notebook grupal en Google Colab.

Las instrucciones específicas de instalación de dependencias, entrenamiento, despliegue y monitoreo se completarán a medida que avance el proyecto.

## 7. Estado del proyecto

En desarrollo.
