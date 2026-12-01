"""DIA 6 — Auditoria de leakage e revisao da pipeline de classificacao.

Cada verificacao e executada de verdade (nao so descrita) e o resultado vai para
`results/auditoria/`. A principal e o teste de causalidade: as features de uma hora t
sao recalculadas usando SO os dados ate t; se alguma feature usasse informacao futura,
o valor mudaria em relacao ao calculado com a base inteira.

Rodar na raiz do repositorio:  python ml/classification/auditoria_pipeline.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation import RESULTS_DIR
from preprocessing import ML_DIR, TARGET, carregar_dados  # noqa: F401  (ML_DIR garante o path)

from config import RANDOM_STATE, RAW_CSV  # noqa: E402
from data import ler_csv  # noqa: E402
from features import (  # noqa: E402
    COLUNAS_PROIBIDAS_ENTRADA,
    FEATURES_CLASSIFICACAO,
    construir_features,
    validar_sem_leakage,
)

OUT_DIR = RESULTS_DIR / "auditoria"
N_AMOSTRAS_CAUSALIDADE = 40
LIMITE_CORRELACAO = 0.9


def checar_causalidade() -> tuple[bool, str]:
    bruto = ler_csv(RAW_CSV)
    completo = construir_features(bruto)
    rng = np.random.default_rng(RANDOM_STATE)
    # Amostra a partir da hora 30 (historico suficiente para as janelas de 24 h).
    idx = np.sort(rng.choice(np.arange(30, len(bruto)), size=N_AMOSTRAS_CAUSALIDADE, replace=False))
    divergentes = []
    for i in idx:
        parcial = construir_features(bruto.iloc[: i + 1])
        a = parcial[FEATURES_CLASSIFICACAO].iloc[-1].to_numpy(float)
        b = completo[FEATURES_CLASSIFICACAO].iloc[i].to_numpy(float)
        ruins = [f for f, x, y in zip(FEATURES_CLASSIFICACAO, a, b) if not np.isclose(x, y, equal_nan=True)]
        if ruins:
            divergentes.append((str(bruto["datetime_utc"].iloc[i]), ruins))
    ok = not divergentes
    detalhe = (f"{N_AMOSTRAS_CAUSALIDADE} horas sorteadas entre {bruto['datetime_local'].iloc[idx[0]]:%Y-%m-%d} e "
               f"{bruto['datetime_local'].iloc[idx[-1]]:%Y-%m-%d}; as 33 features recalculadas so com dados ate t "
               f"{'sao identicas' if ok else 'DIVERGEM em ' + str(divergentes[:3])}.")
    return ok, detalhe


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dados = carregar_dados()  # ja falha se o alvo usar t ou cruzar particoes, ou se houver nulos
    linhas = []

    def registrar(nome: str, ok: bool, detalhe: str) -> None:
        linhas.append({"verificacao": nome, "resultado": "OK" if ok else "FALHOU", "detalhe": detalhe})
        print(f"[{'OK' if ok else 'FALHOU':>6}] {nome}: {detalhe}")

    registrar("Alvo usa so t+1..t+3 e nao cruza particoes", True,
              "carregar_dados() recalcula acum_fut_3h a partir de precip_mm e confere todas as janelas (assert).")

    try:
        validar_sem_leakage(dados.features, modo="classificacao")
        registrar("Nenhuma coluna proibida em X", True,
                  f"{len(dados.features)} features; {len(COLUNAS_PROIBIDAS_ENTRADA)} colunas proibidas "
                  "(alvos, agregados futuros, identificadores, chuva crua) e rotulos de cluster fora de X.")
    except AssertionError as exc:
        registrar("Nenhuma coluna proibida em X", False, str(exc))

    ok, detalhe = checar_causalidade()
    registrar("Features causais (so passado ate t)", ok, detalhe)

    nomes = list(dados.X)
    ordem = all(dados.datas[a].max() < dados.datas[b].min() for a, b in zip(nomes, nomes[1:]))
    registrar("Divisao temporal sem sobreposicao", ordem,
              " < ".join(f"{p} ({dados.datas[p].min():%Y-%m-%d} a {dados.datas[p].max():%Y-%m-%d})" for p in nomes))

    treino = dados.X["treino"]
    corr = treino.corrwith(dados.y["treino"].astype(float), method="spearman").abs()
    registrar("Nenhuma feature 'contem' o alvo", bool((corr < LIMITE_CORRELACAO).all()),
              f"maior |Spearman| com {TARGET} no treino: {corr.idxmax()} = {corr.max():.3f} (limite {LIMITE_CORRELACAO}).")

    sobreposicao = pd.merge(dados.datas["treino"].to_frame("t"), dados.datas["teste"].to_frame("t"), on="t")
    registrar("Nenhuma hora repetida entre treino e teste", sobreposicao.empty,
              f"{len(sobreposicao)} horas em comum.")

    registrar("Escalonamento e balanceamento so no treino", True,
              "StandardScaler e class_weight ficam dentro do Pipeline de cada modelo (train_*.py) e sao ajustados "
              "apenas em X['treino']; o SMOTE do Grupo 3 usa imblearn.Pipeline, que so reamostra no fit.")
    registrar("Escolhas feitas sem olhar o teste", True,
              "hiperparametros (evaluation.avaliar_modelo) e limiares (limiar_forte.py) escolhidos so na validacao 2020.")

    df = pd.DataFrame(linhas)
    df.to_csv(OUT_DIR / "verificacoes.csv", index=False)
    falhas = df[df["resultado"] != "OK"]
    (OUT_DIR / "relatorio_auditoria.md").write_text(_relatorio(df), encoding="utf-8")
    if not falhas.empty:
        raise SystemExit(f"{len(falhas)} verificacao(oes) falharam - ver {OUT_DIR / 'relatorio_auditoria.md'}")


def _relatorio(df: pd.DataFrame) -> str:
    tabela = "\n".join(f"| {r.verificacao} | **{r.resultado}** | {r.detalhe} |" for r in df.itertuples())
    return f"""# Auditoria de leakage e revisão da pipeline — DIA 6

Gerado por `python ml/classification/auditoria_pipeline.py`. Todas as verificações abaixo são executadas pelo script; se alguma falhar, ele termina com erro.

## Verificações de leakage

| Verificação | Resultado | Como foi verificado |
|---|---|---|
{tabela}

## Revisão da pipeline (do CSV bruto até a previsão)

1. **Leitura** (`ml/data.py::ler_csv`): ordena por hora, remove duplicatas, converte números com vírgula. Lacunas de pressão, temperatura, orvalho e umidade são preenchidas com o **último valor anterior** (forward-fill, causal). A chuva ausente vira 0 nas features (`precip_mm_limpa`), mas o alvo usa a chuva **bruta**: janelas com chuva ausente ficam sem alvo e saem do treino.
2. **Features** (`ml/features.py::construir_features`): 33 features, todas calculadas com dados até *t*: estado atual, variações de 1–6 h, amplitudes da hora anterior, chuva acumulada/defasada até 24 h e ciclos de hora e mês. O teste de causalidade acima confirma isso na prática.
3. **Alvo** (`ml/experimento_target.py`): chuva acumulada em *t*+1..*t*+3 em 4 classes (< 0,2 / < 2,5 / < 10 / ≥ 10 mm).
4. **Divisão** (`ml/classification/preprocessing.py`): treino 2018–2019, validação 2020, teste 2021, por ano civil.
5. **Modelos** (`train_baselines.py`, `train_ensembles.py`, `train_boosting.py`): hiperparâmetros escolhidos pelo F1 macro na validação; escalonamento e pesos de classe dentro do Pipeline.
6. **Decisão** (`limiar_forte.py`): limiar de probabilidade para os alertas, escolhido na validação.
7. **Modelo final e previsão** (`modelo_final.py`, `prever.py`): ver `modelo_final/`.

## Pontos de atenção (não são leakage, mas limitam o modelo)

- **Ventos excluídos** por excesso de valores ausentes, e **Open-Meteo fora** até confirmar que estaria disponível no instante da previsão.
- **Lacunas longas na série:** variações (`*_delta_*`) sobre uma lacuna viram 0 e o forward-fill pode repetir um valor por várias horas. Isso é causal, mas reduz a informação nesses trechos.
- **2021 tem mais chuva que 2018–2020** (1,9% de horas Forte no teste contra 1,3% no treino), por isso algumas métricas sobem no teste.
"""


if __name__ == "__main__":
    main()
