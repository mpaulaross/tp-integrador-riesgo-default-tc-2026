
import pandas as pd

# Transformaciones sin estado

# Definir listas de columnas originales (excluyendo ID)
NUMERICAS = [
    "LIMIT_BAL", "AGE",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

CATEGORICAS = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
]

PREDICTORES = NUMERICAS + CATEGORICAS

# Predictores derivados
NUEVOS = [
    "UTILIZACION_SEP",
    "CANT_MESES_ATRASO",
    "RATIO_PAGO_PROMEDIO",
    "SIN_PAGO_SEP",
    "CANT_MESES_SIN_PAGO",
    "MAX_ATRASO",
    "EVOLUCION_ATRASO",
    "EVOLUCION_UTILIZACION",
    "SALDO_PREVIO_POSITIVO",
]


def agregar_predictores(df: pd.DataFrame) -> pd.DataFrame:
    """Limpiar categorías y construir predictores financieros sin estado."""

    X = df.copy()

    # Reagrupar categorías no documentadas
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})

    # Columnas ordenadas desde septiembre hasta abril
    cols_pay = [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]

    cols_bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    cols_pay_amt = [f"PAY_AMT{i}" for i in range(1, 7)]

    # Considerar atrasos y saldos positivos
    # sin modificar las variables originales
    atrasos = X[cols_pay].clip(lower=0)
    saldos = X[cols_bill].clip(lower=0)

    # Evitar divisiones por límites nulos o negativos
    limite = X["LIMIT_BAL"].where(X["LIMIT_BAL"] > 0)

    # 1. Utilización del crédito en septiembre
    X["UTILIZACION_SEP"] = saldos["BILL_AMT1"] / limite

    # 2. Cantidad de meses con atraso
    X["CANT_MESES_ATRASO"] = (
        (atrasos > 0).sum(axis=1)
        .where(atrasos.notna().all(axis=1))
    )

    # 3. Pago mensual promedio relativo al límite crediticio
    X["RATIO_PAGO_PROMEDIO"] = (
        X[cols_pay_amt].mean(axis=1, skipna=False) / limite
    )

    # Saldo de agosto y pago de septiembre
    saldo_previo = X["BILL_AMT2"]
    pago = X["PAY_AMT1"]

    # 4. Ausencia de pago con saldo previo positivo
    X["SIN_PAGO_SEP"] = (
        ((pago == 0) & (saldo_previo > 0))
        .astype(float)
        .where(pago.notna() & saldo_previo.notna())
    )

    # 5. Cantidad de meses sin pago
    # considerando la existencia de saldo previo positivo
    indicadores_sin_pago = []

    for i in range(1, 6):

        pago_mes = X[f"PAY_AMT{i}"]
        saldo_anterior = X[f"BILL_AMT{i + 1}"]

        indicador = (
            ((pago_mes == 0) & (saldo_anterior > 0))
            .astype(float)
            .where(pago_mes.notna() & saldo_anterior.notna())
        )

        indicadores_sin_pago.append(indicador)

    X["CANT_MESES_SIN_PAGO"] = pd.concat(
        indicadores_sin_pago, axis=1
    ).sum(axis=1, min_count=5)

    # 6. Máxima severidad del atraso
    X["MAX_ATRASO"] = (
        atrasos.max(axis=1)
        .where(atrasos.notna().all(axis=1))
    )

    # 7. Evolución de los atrasos
    # Julio-septiembre respecto de abril-junio
    atraso_reciente = atrasos.iloc[:, :3].mean(axis=1)
    atraso_anterior = atrasos.iloc[:, 3:].mean(axis=1)

    X["EVOLUCION_ATRASO"] = (
        (atraso_reciente - atraso_anterior)
        .where(atrasos.notna().all(axis=1))
    )

    # 8. Evolución de la utilización del crédito
    saldo_reciente = saldos.iloc[:, :3].mean(axis=1)
    saldo_anterior = saldos.iloc[:, 3:].mean(axis=1)

    X["EVOLUCION_UTILIZACION"] = (
        ((saldo_reciente - saldo_anterior) / limite)
        .where(saldos.notna().all(axis=1))
    )

    # 9. Indicador de saldo previo positivo
    X["SALDO_PREVIO_POSITIVO"] = (
        (saldo_previo > 0)
        .astype(float)
        .where(saldo_previo.notna())
    )

    return X
