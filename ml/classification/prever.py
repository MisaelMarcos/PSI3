"""Previsao com o modelo final congelado — arquivo de integracao para a API e o dashboard.

O modelo fica em `modelo_final/modelo_chuva.json` (Logistic Regression exportada como
coeficientes). So precisa de numpy e pandas: funciona com qualquer versao do scikit-learn
e pode ser portado para outra linguagem.

Uso em Python (ex.: endpoint FastAPI):

    from prever import carregar_modelo, prever_de_observacoes
    modelo = carregar_modelo()
    resultado = prever_de_observacoes(df_horario)   # >= 25 horas seguidas de observacoes INMET

Linha de comando (prevê a ultima hora de um CSV no formato do INMET/df_recife_datetime):

    python ml/classification/prever.py dados/df_recife_datetime.csv
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

MODELO_DIR = Path(__file__).resolve().parent / "modelo_final"
MODELO_PATH = MODELO_DIR / "modelo_chuva.json"
HORAS_HISTORICO = 25  # a feature mais longa (chuva_lag_24h) precisa de 24 h antes de t

NIVEIS = {
    "alerta_chuva_forte": "Alerta: risco de chuva forte (>= 10 mm) nas próximas 3 horas",
    "atencao_chuva_moderada_ou_forte": "Atenção: risco de chuva moderada ou forte (>= 2,5 mm) nas próximas 3 horas",
    "sem_alerta": "Sem alerta de chuva relevante nas próximas 3 horas",
}


def _hash(modelo_sem_hash: dict) -> str:
    return hashlib.sha256(json.dumps(modelo_sem_hash, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def carregar_modelo(caminho: str | Path = MODELO_PATH) -> dict:
    """Le o JSON e confere o hash da versao congelada."""
    modelo = json.loads(Path(caminho).read_text(encoding="utf-8"))
    esperado = modelo.pop("sha256")
    if _hash(modelo) != esperado:
        raise ValueError("modelo_chuva.json foi alterado depois de congelado (hash nao confere).")
    modelo["sha256"] = esperado
    return modelo


def prever_proba(modelo: dict, X: pd.DataFrame) -> np.ndarray:
    """Probabilidades das 4 classes (mesma conta do LogisticRegression multinomial do scikit-learn)."""
    faltando = [f for f in modelo["features"] if f not in X.columns]
    if faltando:
        raise ValueError(f"Features ausentes: {faltando}")
    z = (X[modelo["features"]].to_numpy(float) - np.array(modelo["scaler"]["media"])) / np.array(modelo["scaler"]["escala"])
    logits = z @ np.array(modelo["coeficientes"]).T + np.array(modelo["intercepto"])
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def prever(X: pd.DataFrame, modelo: dict | None = None) -> list[dict]:
    """Uma previsao por linha de features: probabilidades, classe e nivel de alerta."""
    modelo = modelo or carregar_modelo()
    proba = prever_proba(modelo, X)
    a_forte = modelo["alertas"]["forte"]
    a_mod = modelo["alertas"]["moderada_ou_forte"]
    saida = []
    for p in proba:
        alerta_forte = bool(p[a_forte["classes"]].sum() >= a_forte["limiar"])
        alerta_mod = bool(p[a_mod["classes"]].sum() >= a_mod["limiar"])
        nivel = "alerta_chuva_forte" if alerta_forte else "atencao_chuva_moderada_ou_forte" if alerta_mod else "sem_alerta"
        saida.append({
            "probabilidades": {c: round(float(v), 4) for c, v in zip(modelo["classes"], p)},
            "classe_mais_provavel": modelo["classes"][int(p.argmax())],
            "alerta_chuva_forte": alerta_forte,
            "alerta_chuva_moderada_ou_forte": alerta_mod,
            "nivel": nivel,
            "mensagem": NIVEIS[nivel],
            "versao_modelo": modelo["versao"],
        })
    return saida


def prever_de_observacoes(df_horario: pd.DataFrame, modelo: dict | None = None) -> dict:
    """Recebe observacoes horarias ja tratadas por `data.ler_csv`/`ler_observacoes_csv` e preve a ultima hora."""
    ml_dir = Path(__file__).resolve().parents[1]
    if str(ml_dir) not in sys.path:
        sys.path.insert(0, str(ml_dir))
    from features import construir_features

    df = df_horario.sort_values("datetime_utc")
    ultimas = df["datetime_utc"].iloc[-HORAS_HISTORICO:]
    if len(ultimas) < HORAS_HISTORICO or (ultimas.iloc[-1] - ultimas.iloc[0]) != pd.Timedelta(hours=HORAS_HISTORICO - 1):
        raise ValueError(f"Sao necessarias {HORAS_HISTORICO} horas seguidas de observacoes ate o instante da previsao.")
    feats = construir_features(df.iloc[-(HORAS_HISTORICO + 6):])  # folga para as janelas de 6 h
    resultado = prever(feats.iloc[[-1]], modelo)[0]
    resultado["referencia_utc"] = str(df["datetime_utc"].iloc[-1])
    return resultado


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data import ler_csv

    caminho = sys.argv[1] if len(sys.argv) > 1 else None
    obs = ler_csv(caminho) if caminho else ler_csv()
    print(json.dumps(prever_de_observacoes(obs), ensure_ascii=False, indent=2))
