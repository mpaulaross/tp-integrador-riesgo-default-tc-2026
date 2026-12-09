"""Carga del modelo persistido en cualquier sistema operativo.

Problema: XGBoost guarda dentro del modelo el estado de su generador aleatorio (`rng_state`) como
texto, con un formato que depende de la biblioteca estándar de C++ de cada sistema. Un modelo
guardado en Linux (Colab) falla en Windows con `XGBoostError: input stream corrupted`, y viceversa.

Solución: `rng_state_compatible()` intenta la carga normal y, sólo si falla, reemplaza `rng_state`
por uno generado en el sistema actual. `rng_state` sólo interviene si se sigue entrenando: las
predicciones no cambian. Los archivos originales no se modifican.

Uso:
    from cargar_modelo import cargar_modelo, rng_state_compatible
    modelo = cargar_modelo("Entrega_Diego/modelo_final.joblib")     # joblib
    with rng_state_compatible():                                      # cualquier otro cargador
        modelo = mlflow.pyfunc.load_model("model")
"""
import json
import os
import sys
from contextlib import contextmanager

import joblib
import numpy as np
import xgboost as xgb
import xgboost.core as xgb_core

_CLAVE = b"rng_state"


def _ubicar_rng_state(buffer: bytes) -> tuple[int, int]:
    """Devuelve (posición, largo) del texto de rng_state dentro del buffer UBJSON del booster."""
    i = buffer.index(_CLAVE) + len(_CLAVE)
    if buffer[i:i + 2] != b"SL":                 # string con largo int64
        raise ValueError("Formato de rng_state no reconocido")
    return i, int.from_bytes(buffer[i + 2:i + 10], "big")


def _rng_state_local() -> bytes:
    """rng_state en el formato del sistema actual, tomado de un modelo mínimo entrenado acá."""
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.r_[np.zeros(5), np.ones(5)]
    buffer = bytes(xgb.XGBClassifier(n_estimators=1).fit(X, y).get_booster().__getstate__()["handle"])
    i, largo = _ubicar_rng_state(buffer)
    return buffer[i + 10:i + 10 + largo]


@contextmanager
def rng_state_compatible():
    """Dentro del bloque, un booster con rng_state de otro sistema se carga con uno local."""
    original = xgb_core.Booster.__setstate__

    def setstate_compatible(self, state):
        try:
            original(self, state)
        except xgb.core.XGBoostError:
            buffer = bytes(state["handle"])
            i, largo = _ubicar_rng_state(buffer)
            nuevo = _rng_state_local()
            buffer = buffer[:i + 2] + len(nuevo).to_bytes(8, "big") + nuevo + buffer[i + 10 + largo:]
            original(self, {**state, "handle": bytearray(buffer)})

    xgb_core.Booster.__setstate__ = setstate_compatible
    try:
        yield
    finally:
        xgb_core.Booster.__setstate__ = original


def cargar_modelo(ruta_modelo: str, ruta_transformaciones: str | None = None):
    """Carga el pipeline .joblib. `ruta_transformaciones`: carpeta de transformaciones.py (por defecto, la del modelo)."""
    carpeta = ruta_transformaciones or os.path.dirname(os.path.abspath(ruta_modelo))
    if carpeta not in sys.path:
        sys.path.insert(0, carpeta)              # el pipeline referencia transformaciones.agregar_predictores
    with rng_state_compatible():
        return joblib.load(ruta_modelo)


def cargar_config(ruta_config: str) -> dict:
    with open(ruta_config, encoding="utf-8") as archivo:
        return json.load(archivo)
