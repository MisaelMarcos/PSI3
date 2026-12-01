# Explicabilidade do modelo final (SHAP)

O modelo final é uma Logistic Regression que estima a chance de chuva moderada e de chuva forte nas próximas 3 horas (`../../modelo_final/`). Aqui usamos **SHAP** para mostrar **por que** ele chega a cada previsão: para cada hora, o SHAP divide o escore do modelo entre as variáveis, indicando quanto cada uma empurrou o risco para cima (+) ou para baixo (−) em relação a uma hora típica.

## Como foi feito

- Explicamos o **modelo congelado** usado pelo aplicativo (`modelo_chuva.json`), sem retreinar.
- Saída explicada: o escore do modelo para **chuva forte** (e, na comparação, para chuva moderada), em log-odds. Quanto maior o escore, maior a probabilidade.
- Referência: as horas de treino (2018–2019). Horas explicadas: as 7.436 horas de 2021, o ano de teste.
- Para modelos lineares o SHAP é **exato** (`shap.LinearExplainer`): a contribuição de cada variável é o seu peso vezes a distância do seu valor até a média. O script confere essa conta e confere que a soma das contribuições reproduz o escore do modelo.
- Variáveis parecidas entre si (por exemplo, chuva nas últimas 1, 3 e 6 horas) dividem o crédito. Por isso também analisamos a importância por **grupo de variáveis**.

## Explicabilidade global

### Top 10 variáveis para o risco de chuva forte

| # | Variável | Grupo | Impacto médio (\|SHAP\|) | Efeito |
|---:|---|---|---:|---|
| 1 | Temperatura do ponto de orvalho (`temp_orvalho_c`) | Umidade e saturação | 0,437 | valores altos aumentam o risco |
| 2 | Umidade relativa do ar (`umid_pct`) | Umidade e saturação | 0,355 | valores altos aumentam o risco |
| 3 | Temperatura − ponto de orvalho (quanto menor, mais saturado) (`orvalho_depressao`) | Umidade e saturação | 0,231 | valores altos reduzem o risco |
| 4 | Variação da temperatura em 3 h (`temp_delta_3h`) | Temperatura | 0,206 | valores altos aumentam o risco |
| 5 | Variação da temperatura em 1 h (`temp_delta_1h`) | Temperatura | 0,177 | valores altos reduzem o risco |
| 6 | Cosseno da hora local (ciclo diário) (`hora_cos`) | Hora do dia e época do ano | 0,159 | valores altos aumentam o risco |
| 7 | 1 se o mês é de abril a julho (quadra chuvosa de Recife) (`estacao_chuvosa`) | Hora do dia e época do ano | 0,159 | valores altos aumentam o risco |
| 8 | Variação da pressão em 1 h (`pressao_delta_1h`) | Pressão | 0,134 | valores altos aumentam o risco |
| 9 | Chuva acumulada nas últimas 3 h (`chuva_3h`) | Chuva recente | 0,125 | valores altos aumentam o risco |
| 10 | Variação da umidade em 3 h (`umid_delta_3h`) | Umidade e saturação | 0,120 | valores altos reduzem o risco |

![Importância global](figuras/importancia_global_forte.png)

![Beeswarm](figuras/beeswarm_forte.png)

*Como ler o gráfico acima: cada ponto é uma hora de 2021. A posição horizontal mostra quanto a variável aumentou (direita) ou reduziu (esquerda) o risco de chuva forte naquela hora; a cor mostra se o valor da variável era alto (vermelho) ou baixo (azul).*

### Por grupo de variáveis

| Grupo | Variáveis | Chuva forte: todas as horas | Chuva forte: só horas com chuva forte | Chuva moderada: todas as horas |
|---|---:|---:|---:|---:|
| Umidade e saturação | 7 | 48,1% | 36,2% | 40,0% |
| Hora do dia e época do ano | 5 | 17,1% | 8,8% | 14,4% |
| Chuva recente | 12 | 14,0% | 46,2% | 10,8% |
| Pressão | 5 | 12,1% | 6,0% | 14,9% |
| Temperatura | 4 | 8,8% | 2,8% | 20,0% |

![Por grupo](figuras/importancia_por_grupo.png)

![Dependência](figuras/dependencia_top4.png)

*Como ler: cada ponto é uma hora; o eixo horizontal é o valor da variável e o vertical, a sua contribuição para o risco de chuva forte.*

## Explicabilidade local: três horas reais de 2021

1. **Chuva forte prevista corretamente.** **11/04/2021, 02h** — probabilidade de chuva forte 99,8% (limiar 28%); chuva real nas 3 horas seguintes: Forte. Maiores contribuições: chuva acumulada nas últimas 3 h = 63,6 mm (+6,38), chuva na hora t = 23,0 mm (+3,61), chuva acumulada nas últimas 12 h = 105,6 mm (+1,40), maior chuva horária nas últimas 3 h = 23,2 mm (−0,90).

   ![Alerta correto](figuras/local_alerta_correto.png)

2. **Alarme falso típico.** **26/07/2021, 23h** — probabilidade de chuva forte 40,2% (limiar 28%); chuva real nas 3 horas seguintes: Fraca. Maiores contribuições: umidade relativa do ar = 100,0 % (+0,66), temperatura − ponto de orvalho (quanto menor, mais saturado) = 0,0 °C (+0,40), temperatura do ponto de orvalho = 22,2 °C (+0,38), cosseno da hora local (ciclo diário) = 1,0 (+0,24).

   ![Alarme falso](figuras/local_alarme_falso.png)

3. **Chuva forte sem alerta.** **21/03/2021, 01h** — probabilidade de chuva forte 9,1% (limiar 28%); chuva real nas 3 horas seguintes: Forte. Maiores contribuições: umidade relativa do ar = 89,0 % (+0,35), temperatura do ponto de orvalho = 22,1 °C (+0,34), cosseno da hora local (ciclo diário) = 1,0 (+0,24), temperatura − ponto de orvalho (quanto menor, mais saturado) = 1,8 °C (+0,24).

   ![Chuva perdida](figuras/local_chuva_perdida.png)

*Como ler (gráfico em cascata): começa no escore de uma hora típica (embaixo) e cada barra soma a contribuição de uma variável até chegar ao escore daquela hora (em cima). Vermelho aumenta o risco; azul diminui.*

## Interpretações

1. **Ar saturado de vapor é a condição de base.** Ponto de orvalho alto, umidade alta e pouca diferença entre temperatura e ponto de orvalho são as variáveis de maior impacto médio; juntas, as variáveis de umidade respondem por 48% do impacto. Quanto mais seco o ar, menor o risco estimado, mesmo nas outras condições iguais.
2. **Durante um temporal, a chuva recente é o que decide.** Na média de todas as horas a chuva recente pesa só 14%, porque na maior parte do tempo não está chovendo. Nas horas que antecedem chuva forte, ela passa a ser o grupo mais importante (46%). 89% das chuvas fortes detectadas já tinham chuva nas 3 horas anteriores.
3. **A época do ano e a hora do dia modulam o risco.** Na quadra chuvosa (abril a julho), 3,4% das horas são seguidas de chuva forte, contra 1,0% no resto do ano, e o modelo aprendeu esse efeito. À noite e de madrugada a proporção é 2,3%, contra 1,1% à tarde, o que aparece no peso da hora do dia.
4. **Mudanças recentes de temperatura e pressão trazem sinal.** Esfriamento na última hora, típico quando a chuva começa, aumenta o risco. As variações de pressão também têm peso, mas a pressão oscila naturalmente ao longo do dia e esse ciclo se mistura ao sinal de tempo instável. Como essas variáveis andam juntas, o efeito deve ser lido em conjunto, pelo grupo, e não variável por variável.
5. **Boa parte dos alarmes falsos são "quase acertos".** Dos 1.657 alarmes falsos de 2021 (contados hora a hora), 57% foram horas em que choveu, mas menos de 10 mm em 3 horas (636 com chuva fraca e 310 com chuva moderada). O alarme reflete uma situação realmente chuvosa.
6. **O ponto fraco são as chuvas que começam de repente.** Das 26 horas de chuva forte que passaram sem alerta, 50% não tinham chuva nas 3 horas anteriores. Sem chuva em andamento, a estação só vê ar úmido, sinal fraco demais para disparar o alerta. Antecipar o início de um temporal exigiria dados de radar ou satélite.

## Arquivos

- `importancia_features.csv`: as 33 variáveis com impacto médio (chuva forte e moderada), direção e coeficiente.
- `importancia_grupos.csv`: impacto por grupo de variáveis.
- `shap_forte_teste.csv`: valores SHAP de cada hora de 2021 para chuva forte.
- `figuras/`: PNG (300 dpi) e PDF.

Para reproduzir, na raiz do repositório: `python ml/classification/shap_modelo_final.py`.
