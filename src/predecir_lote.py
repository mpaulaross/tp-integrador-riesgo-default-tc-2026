"""Proceso mensual por lotes del BCT.

Uso: python predecir_lote.py <clientes.csv> <predicciones.csv> [--modelo model] [--bitacora bitacora_predicciones.csv]
"""
import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone

import pandas as pd

parser = argparse.ArgumentParser(description="Predicción de incumplimiento por lotes")
parser.add_argument("entrada", help="CSV con los clientes a evaluar (incluye ID)")
parser.add_argument("salida", help="CSV de predicciones a generar")
parser.add_argument("--modelo", default="model", help="Carpeta del paquete MLflow")
parser.add_argument("--bitacora", default="bitacora_predicciones.csv", help="Bitácora de predicciones")
args = parser.parse_args()

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow

# El paquete trae su propio código: transformaciones y carga compatible entre sistemas
sys.path.insert(0, os.path.join(args.modelo, "code"))
from cargar_modelo import rng_state_compatible

with rng_state_compatible():
    modelo = mlflow.pyfunc.load_model(args.modelo)

metadatos = modelo.metadata.metadata
version, umbral = metadatos["version"], float(metadatos["umbral"])
columnas = modelo.metadata.get_input_schema().input_names()

clientes = pd.read_csv(args.entrada)

# 1. Columnas requeridas
faltan = [c for c in ["ID"] + columnas if c not in clientes.columns]
if faltan:
    sys.exit(f"ERROR: faltan columnas requeridas: {faltan}. No se generaron predicciones.")
ignoradas = [c for c in clientes.columns if c not in ["ID"] + columnas]

# 2. Tipos: lo que no es numérico pasa a faltante y lo imputa el pipeline
entrada = clientes[columnas].apply(pd.to_numeric, errors="coerce").astype(float)
no_numericos = int(entrada.isna().sum().sum() - clientes[columnas].isna().sum().sum())

# 3. Predicción
inicio = time.perf_counter()
probabilidad = modelo.predict(entrada)[:, 1]
ms_por_caso = (time.perf_counter() - inicio) * 1000 / len(clientes)
prediccion = (probabilidad >= umbral).astype(int)

# Un cliente con datos faltantes recibe valores imputados "típicos", que pueden ocultar su riesgo:
# se marca para revisión manual en lugar de descartarlo en silencio
revisar = entrada.isna().any(axis=1).to_numpy()

pd.DataFrame({
    "ID": clientes["ID"],
    "probabilidad": probabilidad.round(6),
    "prediccion": prediccion,
    "contactar": pd.Series(prediccion).map({1: "Sí", 0: "No"}),
    "revisar_datos": pd.Series(revisar).map({True: "Sí", False: "No"}),
}).to_csv(args.salida, index=False)

# 4. Bitácora: una fila por predicción
RESUMEN = ["LIMIT_BAL", "PAY_0", "BILL_AMT1", "PAY_AMT1"]
resumen = entrada[RESUMEN].astype(object).where(entrada[RESUMEN].notna(), None)

bitacora = pd.DataFrame({
    "fecha_hora": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "version_modelo": version,
    "id_prediccion": [uuid.uuid4().hex for _ in range(len(clientes))],
    "ID": clientes["ID"].to_numpy(),
    "archivo_entrada": os.path.basename(args.entrada),
    "entrada_resumen": [json.dumps(r) for r in resumen.to_dict(orient="records")],
    "n_faltantes": entrada.isna().sum(axis=1).to_numpy(),
    "probabilidad": probabilidad.round(6),
    "prediccion": prediccion,
    "umbral": umbral,
    "ms_por_caso": round(ms_por_caso, 4),
})
bitacora.to_csv(args.bitacora, mode="a", index=False, header=not os.path.exists(args.bitacora))

if ignoradas:
    print(f"AVISO: se ignoraron columnas no requeridas: {ignoradas}")
if no_numericos:
    print(f"AVISO: {no_numericos} valores no numéricos se trataron como faltantes")
if revisar.any():
    print(f"AVISO: {revisar.sum():,} clientes con datos faltantes marcados para revisión manual")
print(f"{len(clientes):,} predicciones · {prediccion.sum():,} clientes a contactar "
      f"({prediccion.mean():.1%}) · {ms_por_caso:.3f} ms por caso · modelo v{version}")
