"""DIA 6 — Modelo final: escolha, metricas consolidadas, exportacao e congelamento.

Escolha (feita em `limiar_forte.py`, so com a validacao 2020): Logistic Regression com
dois alertas — chuva Forte e chuva Moderada ou Forte. Este script:
1. reajusta exatamente esse modelo no treino 2018-2019;
2. confere que os limiares batem com `results/limiar_forte/resultados_limiar.csv`;
3. consolida as metricas de treino, validacao e teste;
4. exporta `modelo_final/modelo_chuva.json` (coeficientes, escalonamento, limiares,
   features, metricas) com hash SHA-256 que congela a versao;
5. confere que `prever.py` reproduz o scikit-learn e gera `features_do_modelo.md`.

Rodar na raiz do repositorio:  python ml/classification/modelo_final.py
"""

from __future__ import annotations

from datetime import date
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from evaluation import METRICS_DIR, RESULTS_DIR, metricas
from limiar_forte import ALERTAS, META_RECALL, OUT_DIR as LIMIAR_DIR, _avaliar_alerta, _escolher_limiar
from prever import MODELO_DIR, MODELO_PATH, _hash, carregar_modelo, prever, prever_de_observacoes, prever_proba
from preprocessing import NOMES_CLASSES, PARTICOES, carregar_dados
from train_baselines import MODELOS

from config import RAW_CSV  # noqa: E402
from data import ler_csv  # noqa: E402

VERSAO = "1.0.0"
MODELO = "Logistic Regression"
CHAVES_ALERTA = {"Forte (>= 10 mm em 3h)": "forte", "Moderada ou Forte (>= 2,5 mm em 3h)": "moderada_ou_forte"}

DESCRICOES = {
    "chuva_1h": ("Chuva na hora t", "mm", "1 h"),
    "chuva_3h": ("Chuva acumulada nas últimas 3 h", "mm", "3 h"),
    "chuva_6h": ("Chuva acumulada nas últimas 6 h", "mm", "6 h"),
    "chuva_12h": ("Chuva acumulada nas últimas 12 h", "mm", "12 h"),
    "chuva_24h": ("Chuva acumulada nas últimas 24 h", "mm", "24 h"),
    "chuva_max_3h": ("Maior chuva horária nas últimas 3 h", "mm", "3 h"),
    "chuva_max_6h": ("Maior chuva horária nas últimas 6 h", "mm", "6 h"),
    "chuva_lag_1h": ("Chuva 1 h antes de t", "mm", "2 h"),
    "chuva_lag_3h": ("Chuva 3 h antes de t", "mm", "4 h"),
    "chuva_lag_6h": ("Chuva 6 h antes de t", "mm", "7 h"),
    "chuva_lag_12h": ("Chuva 12 h antes de t", "mm", "13 h"),
    "chuva_lag_24h": ("Chuva 24 h antes de t", "mm", "25 h"),
    "pressao_mb": ("Pressão atmosférica na estação", "mB", "1 h"),
    "pressao_delta_1h": ("Variação da pressão em 1 h", "mB", "2 h"),
    "pressao_delta_3h": ("Variação da pressão em 3 h", "mB", "4 h"),
    "pressao_delta_6h": ("Variação da pressão em 6 h", "mB", "7 h"),
    "amp_pressao_1h": ("Pressão máx. − mín. na hora anterior", "mB", "1 h"),
    "temp_c": ("Temperatura do ar", "°C", "1 h"),
    "temp_orvalho_c": ("Temperatura do ponto de orvalho", "°C", "1 h"),
    "orvalho_depressao": ("Temperatura − ponto de orvalho (quanto menor, mais saturado)", "°C", "1 h"),
    "temp_delta_1h": ("Variação da temperatura em 1 h", "°C", "2 h"),
    "temp_delta_3h": ("Variação da temperatura em 3 h", "°C", "4 h"),
    "orvalho_delta_3h": ("Variação do ponto de orvalho em 3 h", "°C", "4 h"),
    "amp_temp_1h": ("Temperatura máx. − mín. na hora anterior", "°C", "1 h"),
    "umid_pct": ("Umidade relativa do ar", "%", "1 h"),
    "umid_delta_1h": ("Variação da umidade em 1 h", "p.p.", "2 h"),
    "umid_delta_3h": ("Variação da umidade em 3 h", "p.p.", "4 h"),
    "amp_umid_1h": ("Umidade máx. − mín. na hora anterior", "p.p.", "1 h"),
    "hora_sin": ("Seno da hora local (ciclo diário)", "—", "—"),
    "hora_cos": ("Cosseno da hora local (ciclo diário)", "—", "—"),
    "mes_sin": ("Seno do mês (ciclo anual)", "—", "—"),
    "mes_cos": ("Cosseno do mês (ciclo anual)", "—", "—"),
    "estacao_chuvosa": ("1 se o mês é de abril a julho (quadra chuvosa de Recife)", "0/1", "—"),
}


def _n(v: float, casas: int = 2) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def main() -> None:
    MODELO_DIR.mkdir(parents=True, exist_ok=True)
    dados = carregar_dados()

    # 1) Modelo escolhido na validacao (limiar_forte.py) e seus hiperparametros (DIA 5).
    res_limiar = pd.read_csv(LIMIAR_DIR / "resultados_limiar.csv")
    params = json.loads(pd.read_csv(METRICS_DIR / "comparativo_modelos.csv").set_index("modelo").loc[MODELO, "parametros"])
    estimador = dict((nome, est) for nome, est, _, _ in MODELOS)[MODELO]
    pipe = clone(estimador).set_params(**params).fit(dados.X["treino"], dados.y["treino"])
    proba = {p: pipe.predict_proba(dados.X[p]) for p in PARTICOES}

    # 2) Limiares: recalculados na validacao e conferidos com o experimento publicado.
    alertas = {}
    for nome_alerta, classes in ALERTAS.items():
        ev = np.isin(dados.y["validacao"].to_numpy(), classes)
        limiar = _escolher_limiar(ev, proba["validacao"][:, classes].sum(axis=1))
        publicado = res_limiar.query("alerta == @nome_alerta and modelo == @MODELO")["limiar"].iloc[0]
        assert np.isclose(limiar, publicado), f"Limiar {nome_alerta} divergiu do publicado ({limiar} x {publicado})"
        alertas[CHAVES_ALERTA[nome_alerta]] = {"descricao": nome_alerta, "classes": classes, "limiar": limiar,
                                               "meta_recall_validacao": META_RECALL}

    # 3) Metricas consolidadas por particao.
    linhas = []
    for p in PARTICOES:
        y = dados.y[p].to_numpy()
        m = metricas(y, proba[p].argmax(axis=1))
        linha = {"particao": p, "anos": ", ".join(map(str, PARTICOES[p])), "registros": len(y),
                 "f1_macro_regra_padrao": m["f1_macro"], "accuracy_regra_padrao": m["accuracy"]}
        for chave, a in alertas.items():
            ev = np.isin(y, a["classes"])
            pe = proba[p][:, a["classes"]].sum(axis=1)
            r = _avaliar_alerta(ev, pe, a["limiar"], dados.datas[p])
            linha |= {f"{chave}_recall": r["recall"], f"{chave}_precisao": r["precision"],
                      f"{chave}_avisos_falsos_semana": r["avisos_falsos_por_semana"],
                      f"{chave}_pr_auc": average_precision_score(ev, pe)}
        linhas.append(linha)
    consolidadas = pd.DataFrame(linhas)
    consolidadas.to_csv(MODELO_DIR / "metricas_consolidadas.csv", index=False, float_format="%.6f")

    # 4) Exportacao e congelamento.
    scaler, clf = pipe.named_steps["scaler"], pipe.named_steps["clf"]
    modelo = {
        "versao": VERSAO,
        "criado_em": date.today().isoformat(),
        "modelo": "LogisticRegression multinomial (StandardScaler + class_weight='balanced')",
        "hiperparametros": params,
        "classes": NOMES_CLASSES,
        "limites_classes_mm_3h": [0.2, 2.5, 10.0],
        "horizonte_h": 3,
        "features": dados.features,
        "scaler": {"media": scaler.mean_.tolist(), "escala": scaler.scale_.tolist()},
        "coeficientes": clf.coef_.tolist(),
        "intercepto": clf.intercept_.tolist(),
        "alertas": alertas,
        "treino": {"periodo": f"{dados.datas['treino'].min():%Y-%m-%d} a {dados.datas['treino'].max():%Y-%m-%d}",
                   "registros": len(dados.y["treino"])},
        "metricas": consolidadas.round(4).to_dict(orient="records"),
        # Quebras de linha normalizadas: o Git no Windows (autocrlf) troca LF por CRLF.
        "dataset_sha256": hashlib.sha256(RAW_CSV.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "scikit_learn_usado": sklearn.__version__,
    }
    modelo["sha256"] = _hash(modelo)
    MODELO_PATH.write_text(json.dumps(modelo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 5) Conferencias da versao congelada.
    congelado = carregar_modelo()
    for p in PARTICOES:
        assert np.allclose(prever_proba(congelado, dados.X[p]), proba[p], atol=1e-10), f"prever.py diverge em {p}"
    obs = ler_csv(RAW_CSV)
    alvo = dados.X["teste"].index[-1]
    via_obs = prever_de_observacoes(obs.loc[:alvo], congelado)
    via_lote = prever(dados.X["teste"].loc[[alvo]], congelado)[0]
    assert via_obs["probabilidades"] == via_lote["probabilidades"], "prever_de_observacoes diverge das features em lote"
    (MODELO_DIR / "exemplo_saida.json").write_text(json.dumps(via_obs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (MODELO_DIR / "features_do_modelo.md").write_text(_doc_features(congelado), encoding="utf-8")
    (MODELO_DIR / "README.md").write_text(_relatorio(congelado, consolidadas, via_obs), encoding="utf-8")
    print(consolidadas.round(3).T.to_string())
    print(f"Modelo congelado: {MODELO_PATH.name} (sha256 {congelado['sha256'][:12]}...)")


def _doc_features(modelo: dict) -> str:
    coef = np.array(modelo["coeficientes"])
    linhas = "\n".join(
        f"| {i} | `{f}` | {DESCRICOES[f][0]} | {DESCRICOES[f][1]} | {DESCRICOES[f][2]} | {_n(coef[3, i], 3)} |"
        for i, f in enumerate(modelo["features"])
    )
    return f"""# Features exigidas pelo modelo final (v{modelo['versao']})

O modelo recebe **{len(modelo['features'])} features, nesta ordem**, calculadas por `ml/features.py::construir_features` a partir das observações horárias da estação INMET A301 (Recife). Todas usam só dados até a hora *t* da previsão (verificado em `results/auditoria/`).

**Para prever a hora *t* são necessárias as observações horárias de *t*−24 h até *t*** (25 horas seguidas) com: chuva (mm), pressão (mB, com máx./mín. da hora), temperatura e ponto de orvalho (°C, com máx./mín.), umidade (%, com máx./mín.) e data/hora em UTC. `prever.prever_de_observacoes()` faz o cálculo e recusa a previsão se faltar histórico.

"Histórico" indica quantas horas até *t* cada feature precisa. O coeficiente é o peso padronizado da feature para a classe Forte: positivo aumenta a probabilidade de chuva forte, negativo diminui (com as demais features fixas).

| # | Feature | Significado | Unidade | Histórico | Coef. (Forte) |
|---:|---|---|---|---|---:|
{linhas}

Não entram no modelo: vento (muitos valores ausentes), dados do Open-Meteo, rótulos de cluster, identificadores de tempo (ano, dia, hora crua) e qualquer coluna de chuva futura.
"""


def _relatorio(modelo: dict, met: pd.DataFrame, exemplo: dict) -> str:
    a_f, a_m = modelo["alertas"]["forte"], modelo["alertas"]["moderada_ou_forte"]
    tab = "\n".join(
        f"| {r.particao} ({r.anos}) | {_n(r.f1_macro_regra_padrao, 3)} | {_n(r.forte_recall * 100, 0)}% | {_n(r.forte_precisao * 100, 0)}% | "
        f"{_n(r.forte_avisos_falsos_semana, 1)} | {_n(r.moderada_ou_forte_recall * 100, 0)}% | {_n(r.moderada_ou_forte_precisao * 100, 0)}% | "
        f"{_n(r.moderada_ou_forte_avisos_falsos_semana, 1)} |"
        for r in met.itertuples()
    )
    return f"""# Modelo final de previsão de chuva — v{modelo['versao']}

**Modelo:** {modelo['modelo']}, hiperparâmetros `{json.dumps(modelo['hiperparametros'])}`, treinado em {modelo['treino']['periodo']} ({modelo['treino']['registros']:,} horas).
**Prevê:** a chuva acumulada nas próximas {modelo['horizonte_h']} horas, em 4 classes ({', '.join(modelo['classes'])}), e dispara dois alertas:

| Alerta | Dispara quando | Limiar |
|---|---|---:|
| **Chuva forte** (≥ 10 mm em 3 h) | P(Forte) ≥ limiar | {_n(a_f['limiar'])} |
| **Chuva moderada ou forte** (≥ 2,5 mm em 3 h) | P(Moderada) + P(Forte) ≥ limiar | {_n(a_m['limiar'])} |

Os limiares foram escolhidos na validação (2020) para detectar pelo menos {a_f['meta_recall_validacao']:.0%} dos eventos com o menor número de alarmes falsos (`results/limiar_forte/`).

## Por que este modelo

Entre os 9 classificadores comparados (`../results/relatorio_comparacao.md`), a Logistic Regression é a que melhor ordena o risco de chuva forte (maior PR-AUC da classe Forte) e, com o limiar, gera menos avisos falsos para a mesma cobertura. Os modelos de boosting têm F1 macro um pouco maior, mas detectam pouca chuva forte e mostram overfitting forte. Para um sistema de alerta, deixar passar chuva forte é o erro mais caro. Bônus: é um modelo pequeno e explicável (os coeficientes estão em `features_do_modelo.md`).

## Métricas consolidadas

| Partição | F1 macro (4 classes, regra padrão) | Forte: recall | Forte: precisão | Forte: avisos falsos/semana | Mod./Forte: recall | Mod./Forte: precisão | Mod./Forte: avisos falsos/semana |
|---|---:|---:|---:|---:|---:|---:|---:|
{tab}

O treino e a validação têm desempenho parecido (sem overfitting relevante); o teste (2021, nunca usado em escolhas) confirma a generalização. "Avisos falsos" contam horas seguidas de alerta como um único aviso.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `modelo_chuva.json` | Modelo congelado: features em ordem, escalonamento, coeficientes, limiares, métricas e `sha256`. |
| `../prever.py` | Integração: `carregar_modelo()`, `prever(X)` e `prever_de_observacoes(df_horario)`. Só usa numpy e pandas. |
| `features_do_modelo.md` | As 33 features: significado, unidade, histórico necessário e peso no modelo. |
| `metricas_consolidadas.csv` | Métricas por partição. |
| `exemplo_saida.json` | Saída real de `prever_de_observacoes` para a última hora do teste. |

## Versão congelada

- `sha256` do modelo: `{modelo['sha256']}`. `carregar_modelo()` recusa o arquivo se ele for alterado.
- Base de dados: `dados/df_recife_datetime.csv` (sha256 `{modelo['dataset_sha256'][:16]}…`).
- Gerado com scikit-learn {modelo['scikit_learn_usado']}, mas o JSON não depende da versão: `prever.py` refaz a conta e o script confere que as probabilidades são idênticas às do scikit-learn nas três partições.

## Como usar (API e dashboard)

```python
import sys; sys.path.insert(0, "ml/classification")
from prever import carregar_modelo, prever_de_observacoes
modelo = carregar_modelo()
resultado = prever_de_observacoes(df_horario, modelo)  # df no formato de ml/data.py (ler_csv / ler_observacoes_csv)
```

Exemplo de saída (`exemplo_saida.json`):

```json
{json.dumps(exemplo, ensure_ascii=False, indent=2)}
```

Para gerar tudo de novo: `python ml/classification/modelo_final.py`.
"""


if __name__ == "__main__":
    main()
