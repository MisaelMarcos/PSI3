# Modelo final de previsão de chuva — v1.0.0

**Modelo:** LogisticRegression multinomial (StandardScaler + class_weight='balanced'), hiperparâmetros `{"clf__C": 0.01}`, treinado em 2018-01-03 a 2019-12-31 (16,974 horas).
**Prevê:** a chuva acumulada nas próximas 3 horas, em 4 classes (Sem chuva, Fraca, Moderada, Forte), e dispara dois alertas:

| Alerta | Dispara quando | Limiar |
|---|---|---:|
| **Chuva forte** (≥ 10 mm em 3 h) | P(Forte) ≥ limiar | 0,28 |
| **Chuva moderada ou forte** (≥ 2,5 mm em 3 h) | P(Moderada) + P(Forte) ≥ limiar | 0,49 |

Os limiares foram escolhidos na validação (2020) para detectar pelo menos 70% dos eventos com o menor número de alarmes falsos (`results/limiar_forte/`).

## Por que este modelo

Entre os 9 classificadores comparados (`../results/relatorio_comparacao.md`), a Logistic Regression é a que melhor ordena o risco de chuva forte (maior PR-AUC da classe Forte) e, com o limiar, gera menos avisos falsos para a mesma cobertura. Os modelos de boosting têm F1 macro um pouco maior, mas detectam pouca chuva forte e mostram overfitting forte. Para um sistema de alerta, deixar passar chuva forte é o erro mais caro. Bônus: é um modelo pequeno e explicável (os coeficientes estão em `features_do_modelo.md`).

## Métricas consolidadas

| Partição | F1 macro (4 classes, regra padrão) | Forte: recall | Forte: precisão | Forte: avisos falsos/semana | Mod./Forte: recall | Mod./Forte: precisão | Mod./Forte: avisos falsos/semana |
|---|---:|---:|---:|---:|---:|---:|---:|
| treino (2018, 2019) | 0,373 | 76% | 8% | 4,5 | 74% | 22% | 4,7 |
| validacao (2020) | 0,341 | 72% | 5% | 5,1 | 71% | 17% | 4,8 |
| teste (2021) | 0,307 | 82% | 6% | 7,2 | 87% | 18% | 5,6 |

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

- `sha256` do modelo: `8b046b7feeec57a2f2418c76a7f52b74661bb183aa17ddd592ea774421548032`. `carregar_modelo()` recusa o arquivo se ele for alterado.
- Base de dados: `dados/df_recife_datetime.csv` (sha256 `c5eb0aa028e8ff56…`).
- Gerado com scikit-learn 1.9.1, mas o JSON não depende da versão: `prever.py` refaz a conta e o script confere que as probabilidades são idênticas às do scikit-learn nas três partições.

## Como usar (API e dashboard)

```python
import sys; sys.path.insert(0, "ml/classification")
from prever import carregar_modelo, prever_de_observacoes
modelo = carregar_modelo()
resultado = prever_de_observacoes(df_horario, modelo)  # df no formato de ml/data.py (ler_csv / ler_observacoes_csv)
```

Exemplo de saída (`exemplo_saida.json`):

```json
{
  "probabilidades": {
    "Sem chuva": 0.0864,
    "Fraca": 0.3111,
    "Moderada": 0.3799,
    "Forte": 0.2226
  },
  "classe_mais_provavel": "Moderada",
  "alerta_chuva_forte": false,
  "alerta_chuva_moderada_ou_forte": true,
  "nivel": "atencao_chuva_moderada_ou_forte",
  "mensagem": "Atenção: risco de chuva moderada ou forte (>= 2,5 mm) nas próximas 3 horas",
  "versao_modelo": "1.0.0",
  "referencia_utc": "2021-11-12 03:00:00+00:00"
}
```

Para gerar tudo de novo: `python ml/classification/modelo_final.py`.
