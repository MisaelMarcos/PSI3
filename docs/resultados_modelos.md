# Previsão de chuva em Recife: como chegamos ao modelo final

Projeto Interdisciplinar para Sistemas de Informação 3 (PISI 3) — Bacharelado em Sistemas de Informação, UFRPE.

**Equipe:** Arthur Iarley Nascimento do Carmo, Daniel Zacheu, Lucas Ferreira Pinto, Luís Gabriel Araújo do Nascimento, Misael Marcos da Costa Gomes e Wanderson Mendonça Correia.

## Resumo

- Construímos um modelo que avisa, com **3 horas de antecedência**, quando vem chuva moderada ou forte em Recife, usando só o que uma estação meteorológica mede.
- Antes de prever, agrupamos as horas da série em **5 tipos de clima**. Os dois tipos mais úmidos concentram 90% de toda a chuva, sinal de que os dados permitem prever.
- Comparamos **9 modelos** nas mesmas condições. O escolhido foi a **Logistic Regression**, com dois níveis de alerta.
- Em 2021, um ano que o modelo nunca viu, o alerta de chuva forte avisou **82%** das horas de chuva forte. Quando ele não alertou, acertou em **99,5%** das vezes.
- O custo são alertas que não se confirmam, cerca de **7 por semana**. Optamos por isso de propósito: num alerta de chuva, deixar passar um temporal é um erro muito pior do que avisar sem necessidade.

## 1. Contexto e objetivo

Em Recife, chuvas fortes concentradas em poucas horas causam alagamentos, trânsito parado e risco nas áreas de encosta. Saber com algumas horas de antecedência que uma chuva forte está chegando permite adiar uma saída, evitar ruas que alagam ou proteger o que está do lado de fora.

O objetivo do projeto é responder: **com o que a estação meteorológica mede agora, é possível avisar com 3 horas de antecedência que vem chuva forte?** A resposta alimenta um aplicativo e um painel (dashboard) com alertas para a população.

## 2. Os dados

Usamos as medições horárias da estação automática do INMET (Instituto Nacional de Meteorologia) em Recife, de janeiro de 2018 a novembro de 2021: **33.371 horas**. A cada hora a estação registra a chuva (em milímetros), a pressão do ar, a temperatura, o ponto de orvalho (indicador da quantidade de vapor no ar) e a umidade.

A partir dessas medições criamos 33 variáveis que descrevem a situação até o momento da previsão: quanto choveu nas últimas horas, como a pressão e a umidade vêm mudando, a hora do dia e a época do ano. Nenhuma delas usa informação do futuro.

## 3. A linha de raciocínio, passo a passo

1. **Garantir dados confiáveis.** Verificamos registros duplicados, valores ausentes e lacunas, sem descartar valores extremos automaticamente.
2. **Entender o clima antes de prever.** Agrupamos as horas em tipos de clima e confirmamos que alguns tipos concentram a chuva: há sinal nos dados.
3. **Definir exatamente o que prever.** A chuva acumulada nas próximas 3 horas, em 4 faixas de intensidade.
4. **Separar os dados por ano.** Os modelos aprendem com 2018–2019, são ajustados com 2020 e avaliados em 2021. Horas vizinhas são quase iguais; misturá-las entre aprendizado e avaliação daria resultados falsamente bons.
5. **Comparar com justiça.** Os 9 modelos usaram os mesmos dados, a mesma separação e as mesmas medidas de desempenho.
6. **Olhar além da acurácia.** Como a chuva forte é rara, a porcentagem de acertos gerais engana. Priorizamos a capacidade de detectar a chuva forte.
7. **Identificar o problema.** Na forma padrão de decidir, os modelos quase não avisavam chuva forte.
8. **Testar soluções.** Dar mais peso à chuva forte ajudou pouco. A solução foi um limiar de decisão: avisar quando a chance de chuva forte passa de um valor escolhido com os dados de 2020.
9. **Escolher o modelo e verificar.** Escolhemos o modelo que melhor identifica o risco de chuva forte e conferimos que nenhuma informação do futuro vazou para o treino.
10. **Preparar a integração.** O modelo foi salvo em um formato simples, com dois níveis de alerta, pronto para o aplicativo e o painel.

## 4. Os tipos de clima de Recife

Antes de prever, queríamos saber se as horas se organizam em "tipos de clima" que se repetem. Para isso usamos **clusterização**: técnicas que agrupam automaticamente as horas parecidas, olhando pressão, temperatura, ponto de orvalho, umidade, hora do dia e mês. **A chuva não foi usada para formar os grupos**; ela serve depois para conferir se os grupos fazem sentido.

Antes de agrupar, **padronizamos** as variáveis (todas na mesma escala, para nenhuma dominar por ter números maiores) e aplicamos **PCA**, que resume as 8 variáveis em 6 componentes mantendo 97,6% da informação. O número de grupos do K-Means foi escolhido testando de 2 a 20 grupos, com os critérios de Elbow e Silhouette calculados depois do PCA.

Comparamos quatro técnicas na mesma base:

| Técnica | Grupos | Horas sem grupo | Separação (Silhouette) | Chuva nos 2 grupos mais chuvosos | Concordância com o K-Means (ARI) |
|---|---|---|---|---|---|
| K-Means | 5 | 0,0% | 0,217 | 90% | 1,00 |
| DBSCAN | 4 | 10,1% | 0,022 | 69% | 0,19 |
| HDBSCAN | 6 | 5,5% | 0,008 | 67% | 0,20 |
| Mean Shift | 6 | 0,0% | 0,214 | 88% | 0,63 |

**Escolhemos o K-Means com 5 grupos**: é o que melhor separa os grupos, cobre todas as horas e mais concentra a chuva em poucos grupos. O Mean Shift, que descobre sozinho quantos grupos existem, encontrou grupos parecidos, o que confirma o resultado. DBSCAN e HDBSCAN formam poucos grupos muito grandes e deixam parte das horas sem grupo.

Para cada tipo mostramos a média e o desvio-padrão: grupos com a mesma média podem ter variações muito diferentes.

| Tipo de clima (K-Means) | Horas | Temperatura (média ± desvio) | Umidade (média ± desvio) | Horas com chuva | Parte de toda a chuva |
|---|---|---|---|---|---|
| 0 — Fresco e muito úmido | 22% | 22,7 ± 1,4 °C | 89 ± 7% | 26,2% | 37% |
| 1 — Morno e abafado | 23% | 25,1 ± 1,7 °C | 88 ± 6% | 23,5% | 53% |
| 2 — Morno e umidade intermediária | 19% | 25,4 ± 1,4 °C | 79 ± 7% | 7,0% | 7% |
| 3 — Quente e menos úmido | 17% | 27,3 ± 1,5 °C | 67 ± 7% | 4,7% | 2% |
| 4 — Muito quente e mais seco | 20% | 29,8 ± 1,4 °C | 62 ± 7% | 2,3% | 1% |

![Como ler: cada círculo é um grupo de uma técnica; quanto mais à esquerda, mais fresco; quanto mais alto, mais horas com chuva; o tamanho indica quantas horas o grupo tem. Os grupos frescos e úmidos (canto superior esquerdo) concentram a chuva.](../reports/comparacao_clustering/figuras/chuva_por_grupo.png)

*Como ler: cada círculo é um grupo de uma técnica; quanto mais à esquerda, mais fresco; quanto mais alto, mais horas com chuva; o tamanho indica quantas horas o grupo tem. Os grupos frescos e úmidos (canto superior esquerdo) concentram a chuva.*

## 5. O que exatamente o modelo prevê

A cada hora, o modelo estima quanto vai chover **somando as próximas 3 horas**, em quatro faixas:

| Faixa | Chuva somada nas próximas 3 horas | Parte das horas |
|---|---|---|
| Sem chuva | menos de 0,2 mm | 74,8% |
| Fraca | de 0,2 a 2,5 mm | 18,3% |
| Moderada | de 2,5 a 10 mm | 5,4% |
| Forte | 10 mm ou mais | 1,4% |

A faixa "Forte" é a que mais importa para o alerta e também a mais rara: em cada 70 horas, mais ou menos 1 é seguida de chuva forte. Essa raridade explica boa parte das decisões seguintes.

## 6. Os 9 modelos testados

Um **modelo** aprende, com exemplos do passado, a relação entre a situação atual do tempo e a chuva que veio depois. Testamos nove tipos, de modelos simples (como a Logistic Regression) a métodos que combinam muitas árvores de decisão (como Random Forest e XGBoost). Todos aprenderam com 2018–2019, tiveram os ajustes escolhidos com 2020 e foram avaliados em 2021.

| Modelo | Família | Acurácia | F1 macro | Detecta chuva forte | Precisão na chuva forte |
|---|---|---|---|---|---|
| LightGBM | Gradient Boosting | 63% | 0,399 | 9% | 19% |
| XGBoost | Gradient Boosting | 63% | 0,398 | 11% | 13% |
| Extra Trees | Ensembles de árvores | 61% | 0,407 | 49% | 14% |
| Random Forest | Ensembles de árvores | 61% | 0,422 | 47% | 17% |
| CatBoost | Gradient Boosting | 61% | 0,392 | 14% | 8% |
| SVM | Modelos tradicionais | 54% | 0,347 | 18% | 5% |
| KNN | Modelos tradicionais | 71% | 0,382 | 11% | 23% |
| Logistic Regression | Modelos tradicionais | 48% | 0,307 | 77% | 9% |
| Decision Tree | Modelos tradicionais | 54% | 0,345 | 63% | 8% |

Ordem: do melhor para o pior em F1 macro nos dados de 2020. **Acurácia** é a porcentagem de horas classificadas corretamente; **F1 macro** resume o desempenho nas quatro faixas com o mesmo peso para cada uma; **detecta chuva forte** é a porcentagem das horas de chuva forte que o modelo identificou.

![Como ler: à esquerda, o F1 macro de cada modelo em 2020 (azul) e 2021 (laranja); no meio, quanto de chuva forte cada modelo detectou; à direita, o tempo de treinamento, em escala logarítmica.](../ml/classification/results/figures/comparativo_modelos.png)

*Como ler: à esquerda, o F1 macro de cada modelo em 2020 (azul) e 2021 (laranja); no meio, quanto de chuva forte cada modelo detectou; à direita, o tempo de treinamento, em escala logarítmica.*

Os modelos com melhor F1 macro quase não detectam chuva forte quando decidem pela forma padrão (escolher a faixa mais provável). Como a chuva forte é rara, ela quase nunca é a faixa mais provável.

## 7. Como medir o acerto de um alerta

"Porcentagem de acerto" pode significar coisas diferentes. Para o alerta final, em 2021:

| Medida | Alerta de chuva forte | Alerta de chuva moderada ou forte | O que significa |
|---|---|---|---|
| Acerto quando não há alerta | 99,5% | 98,1% | Quando o alerta não toca, a chuva realmente não vem. |
| Chuvas detectadas | 82% | 87% | Das chuvas que aconteceram, quantas foram avisadas. |
| Acerto hora a hora | 77% | 65% | Horas classificadas corretamente, com e sem alerta. |
| Alertas confirmados | 6,5% | 17,9% | Quando o alerta toca, quantas vezes a chuva vem. |

A medida mais baixa é a de alertas confirmados (a **precisão**). Isso decorre dos dados, não de um defeito do modelo:

- **A chuva forte é rara.** Ela aparece em 1,9% das horas de 2021. Um modelo que sempre dissesse "sem chuva" teria 70,4% de acurácia sem prever nada; por isso a acurácia sozinha não serve para avaliar um alerta. O KNN, por exemplo, tem a maior acurácia dos nove (70,6%) e detecta só 11% das chuvas fortes.
- **Detectar mais e errar menos competem entre si.** Para detectar pelo menos 70% das chuvas fortes, nenhum dos modelos passou de 7% de precisão. Exigir uma precisão muito alta faria o alerta quase nunca tocar.
- **Há um limite físico.** A estação mede o tempo em um único ponto e não vê a chuva se aproximando. Previsões de chuva de curtíssimo prazo costumam usar radar e satélite, dados que este projeto não usa.

## 8. Por que é melhor um alarme falso do que deixar passar uma chuva forte

Todo alerta pode acertar ou errar de dois jeitos, e os dois erros não custam o mesmo:

| O que aconteceu | Nome técnico | Consequência |
|---|---|---|
| Alertou e choveu forte | Verdadeiro positivo | A pessoa se prepara: adia a saída, evita a rua que alaga, recolhe o que está do lado de fora. |
| Alertou e não choveu forte | Falso positivo (alarme falso) | Custo pequeno: precaução sem necessidade. Se acontecer demais, as pessoas passam a ignorar o alerta. |
| Não alertou e choveu forte | Falso negativo (chuva perdida) | Custo alto: o temporal chega sem aviso, com risco de alagamento e de acidentes. |
| Não alertou e não choveu | Verdadeiro negativo | Nada acontece. É a situação mais comum. |

É a lógica de um detector de fumaça: ele pode tocar quando o bolo queima, mas não pode ficar quieto num incêndio. Num sistema de alerta, **deixar passar a chuva forte é o erro mais caro**, por isso o modelo foi ajustado para errar preferencialmente do lado do alarme falso.

**Na prática, em 2021:** decidindo da forma padrão, o modelo com melhor F1 macro (LightGBM) teria deixado passar 129 das 141 horas de chuva forte. O alerta escolhido deixou passar 26.

**O alarme falso também tem limite.** Um alerta que toca o tempo todo perde a credibilidade. Por isso o critério não foi "avisar sempre": escolhemos o limiar que detecta pelo menos 70% das chuvas fortes **com o menor número possível de alarmes falsos**, contando horas seguidas de alerta como um único aviso.

**Uma diferença grande entre detecção e precisão pode indicar vazamento de dados.** Aqui ela é proposital: vem do limiar, escolhido para priorizar a detecção, e do fato de a chuva forte ser rara. A verificação de vazamento (seção 12) confirma que o modelo não usa nenhuma informação do futuro.

## 9. A solução: um limiar de decisão

Em vez de escolher sempre a faixa mais provável, o alerta passa a tocar quando a **probabilidade de chuva forte passa de um limiar**. O limiar de cada modelo foi escolhido com os dados de 2020 e conferido em 2021. A última linha mostra uma regra simples, sem modelo ("se choveu forte nas últimas 3 horas, vai continuar"), como referência.

| Modelo | Limiar | Detecta chuva forte | Precisão | Avisos falsos por semana |
|---|---|---|---|---|
| Extra Trees | 0,16 | 84% | 7% | 6,2 |
| Logistic Regression | 0,28 | 82% | 6% | 7,2 |
| Decision Tree | 0,21 | 74% | 6% | 7,7 |
| Random Forest | 0,13 | 82% | 6% | 9,2 |
| CatBoost | 0,08 | 75% | 6% | 9,5 |
| XGBoost | 0,02 | 80% | 6% | 11,6 |
| LightGBM | 0,01 | 75% | 6% | 12,3 |
| Persistência (regra simples, sem modelo) | — | 30% | 30% | 0,5 |

Com o limiar, todos os modelos passam a detectar a maior parte das chuvas fortes. A regra simples erra pouco, mas deixa passar 70% das chuvas fortes, porque só reage depois que a chuva já começou.

**Antes do limiar, testamos quatro estratégias de balanceamento** em cinco modelos: nenhuma, pesos de classe, SMOTE e SMOTENC, sempre com reamostragem só no treino. Embora as 33 features estejam codificadas numericamente, `estacao_chuvosa` é binária; SMOTE pode criar valores fracionários sem significado nessa coluna. SMOTENC trata essa feature como categórica. Os resultados completos por modelo estão em `ml/classification/results/relatorio_investigacao_erros.md`. O limiar foi avaliado separadamente, escolhido na validação.

![Como ler: cada linha mostra, para um modelo, a troca entre detectar mais chuvas fortes (eixo horizontal) e ter mais alertas confirmados (eixo vertical). Quanto mais alta e mais à direita a linha, melhor o modelo identifica o risco. A linha pontilhada é o acaso; a tracejada, a meta de 70% de detecção.](../ml/classification/results/limiar_forte/curva_precisao_recall_forte.png)

*Como ler: cada linha mostra, para um modelo, a troca entre detectar mais chuvas fortes (eixo horizontal) e ter mais alertas confirmados (eixo vertical). Quanto mais alta e mais à direita a linha, melhor o modelo identifica o risco. A linha pontilhada é o acaso; a tracejada, a meta de 70% de detecção.*

**Por que a Logistic Regression:** é o modelo cuja linha fica mais alta no gráfico, ou seja, o que melhor distingue as horas de risco. Ela tem desempenho parecido nos dados de treino e nos de avaliação (não "decorou" o treino), é simples de explicar e de colocar no aplicativo. Os modelos de boosting têm F1 macro um pouco maior, mas se ajustam demais aos dados de treino e identificam pior o risco de chuva forte.

## 10. O modelo final

Logistic Regression com dois alertas: **chuva moderada ou forte** (2,5 mm ou mais nas próximas 3 horas; limiar 0,49) e **chuva forte** (10 mm ou mais; limiar 0,28).

| Período | Anos | Forte: detecta | Forte: avisos falsos/semana | Moderada ou forte: detecta | Moderada ou forte: avisos falsos/semana |
|---|---|---|---|---|---|
| treino | 2018, 2019 | 76% | 4,5 | 74% | 4,7 |
| validação | 2020 | 72% | 5,1 | 71% | 4,8 |
| teste | 2021 | 82% | 7,2 | 87% | 5,6 |

O desempenho é parecido nos anos de treino e de ajuste, e se mantém em 2021, o ano de avaliação.

![Como ler (matriz de confusão, forma padrão de decidir): cada linha é a faixa real e cada coluna a faixa prevista; a diagonal são os acertos. As porcentagens são em relação ao total de cada faixa real.](../ml/classification/results/confusion_matrices/logistic_regression.png)

*Como ler (matriz de confusão, forma padrão de decidir): cada linha é a faixa real e cada coluna a faixa prevista; a diagonal são os acertos. As porcentagens são em relação ao total de cada faixa real.*

**Equilíbrio entre detectar e alarmar.** A meta de detecção pode ser ajustada. Detectar menos chuvas fortes reduz os avisos falsos:

| Meta de detecção (2020) | Limiar | Detecta em 2021 | Precisão | Avisos falsos por semana |
|---|---|---|---|---|
| 50% | 0,37 | 70% | 9% | 5,7 |
| 60% | 0,33 | 74% | 8% | 6,7 |
| 70% | 0,28 | 82% | 6% | 7,2 |
| 80% | 0,20 | 92% | 5% | 8,9 |

**Uso no aplicativo.** Em 2021 o alerta de chuva forte ficou ativo em 24% das horas e o de chuva moderada ou forte em 42%. Por isso o alerta deve ser apresentado como um nível de risco, e não como uma notificação a cada hora.

## 11. Por que o modelo decide assim (SHAP)

Usamos **SHAP** para explicar cada previsão: para cada hora, ele divide a decisão do modelo entre as variáveis e mostra quanto cada uma aumentou ou reduziu o risco de chuva forte. Aplicamos ao modelo exatamente como ele é usado no aplicativo, explicando as horas de 2021.

| Grupo de variáveis | Peso no risco de chuva forte (todas as horas) | Peso nas horas antes de chuva forte |
|---|---|---|
| Umidade e saturação | 48% | 36% |
| Hora do dia e época do ano | 17% | 9% |
| Chuva recente | 14% | 46% |
| Pressão | 12% | 6% |
| Temperatura | 9% | 3% |

![Como ler: cada ponto é uma hora de 2021; à direita, a variável aumentou o risco de chuva forte; à esquerda, reduziu. A cor indica se o valor da variável era alto (vermelho) ou baixo (azul).](../ml/classification/results/shap/figuras/beeswarm_forte.png)

*Como ler: cada ponto é uma hora de 2021; à direita, a variável aumentou o risco de chuva forte; à esquerda, reduziu. A cor indica se o valor da variável era alto (vermelho) ou baixo (azul).*

- **Ar saturado de vapor é a condição de base:** ponto de orvalho e umidade altos são as variáveis de maior impacto médio (as de umidade somam 48% do impacto).
- **Durante um temporal, a chuva recente decide:** nas horas antes de chuva forte, ela passa a ser o grupo mais importante (46%).
- **Época do ano e hora do dia modulam o risco:** a quadra chuvosa (abril a julho) e a noite/madrugada aumentam a chance de chuva forte.
- **Muitos alarmes falsos são quase acertos:** na maioria deles choveu, só que menos de 10 mm em 3 horas.
- **O ponto fraco são as chuvas que começam de repente:** metade das chuvas fortes sem alerta não tinha chuva nas horas anteriores; a estação só via ar úmido.

O SHAP mostra as associações que o modelo aprendeu com os dados, não relações de causa e efeito.

Análise completa, com as 10 variáveis mais importantes e três horas de 2021 explicadas uma a uma, em `ml/classification/results/shap/relatorio_shap.md`.

## 12. Garantias de qualidade

- **Sem vazamento de informação do futuro:** recalculamos as variáveis usando só os dados até a hora da previsão e elas deram exatamente o mesmo valor; ao todo, 8 verificações automáticas.
- **Avaliação honesta:** os dados de 2021 não participaram de nenhuma escolha; foram usados uma única vez, no fim.
- **Reprodutível:** as versões das bibliotecas são fixas, e todo o projeto foi executado do zero, reproduzindo os mesmos números.

## 13. Limitações

- Uma única estação: o modelo não vê a chuva se aproximando de outras regiões.
- Cerca de um aviso falso por dia no alerta de chuva forte.
- Quatro anos de dados (2018–2021); 2021 teve mais chuva forte que os anos anteriores.
- Dados de vento ficaram de fora por terem muitos valores ausentes.
- Os dados são apenas meteorológicos, sem variáveis pessoais (como gênero ou raça). Como há uma única estação, o mesmo alerta vale para toda a cidade, o que pode ser impreciso para bairros mais distantes dela.

## Glossário

| Termo | Significado |
|---|---|
| Acurácia | Porcentagem de horas classificadas corretamente. Engana quando um dos casos é raro. |
| Detecção (recall) | Das chuvas que aconteceram, quantas o modelo avisou. |
| Precisão | Dos alertas dados, quantos se confirmaram. |
| F1 macro | Medida única que equilibra precisão e detecção nas quatro faixas, com o mesmo peso para cada faixa. |
| Limiar de decisão | Probabilidade mínima para o alerta tocar. Abaixar o limiar detecta mais chuvas e gera mais alarmes falsos. |
| Aviso falso | Alerta que não se confirmou; horas seguidas de alerta contam como um único aviso. |
| Vazamento de dados | Quando um modelo usa, sem querer, informação que não estaria disponível na hora da previsão. |
| Treino, validação e teste | Dados usados para aprender (2018–2019), para ajustar (2020) e para avaliar (2021). |
| Clusterização | Agrupar automaticamente registros parecidos, sem dizer ao algoritmo o que procurar. |
| Silhouette | Mede o quanto cada hora está mais perto do próprio grupo do que dos outros (de −1 a 1). |
| ARI | Concordância entre dois agrupamentos: 0 equivale ao acaso e 1 a grupos idênticos. |
| Overfitting | Quando o modelo vai muito bem nos dados de treino e mal em dados novos. |

## Detalhes e reprodução

| Conteúdo | Arquivo |
|---|---|
| Comparação dos 9 modelos | ml/classification/results/relatorio_comparacao.md |
| Erros por classe, desbalanceamento e balanceamento | ml/classification/results/relatorio_investigacao_erros.md |
| Limiar e alertas | ml/classification/results/limiar_forte/relatorio_limiar.md |
| Modelo final e variáveis exigidas | ml/classification/modelo_final/README.md |
| Verificação de vazamento | ml/classification/results/auditoria/relatorio_auditoria.md |
| Definição do que prever | reports/target_classificacao/relatorio.md |
| Comparação da clusterização | reports/comparacao_clustering/relatorio.md |
| Explicabilidade (SHAP) | ml/classification/results/shap/relatorio_shap.md |

Para reproduzir os resultados e este documento, na raiz do repositório: `pip install -r requirements.txt` e depois `python ml/classification/relatorio_resultados.py`.
