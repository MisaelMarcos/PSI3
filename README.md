# 🌧️ Previsão de chuva em Recife

Projeto Interdisciplinar para Sistemas de Informação 3 (PISI3) — BSI/UFRPE.

Usamos 4 anos de dados horários da estação meteorológica do INMET em Recife para **encontrar os padrões de clima da cidade** e **prever a chuva das próximas 3 horas**, com um alerta pensado para quem precisa decidir se sai de casa.

> 📄 **Comece por aqui:** [Resultados dos modelos e as decisões da equipe](docs/resultados_modelos.md) ([versão em PDF](docs/resultados_modelos.pdf)): o que prevemos, a comparação dos modelos, por que preferimos um alarme falso a deixar passar uma chuva forte e a nossa linha de raciocínio, passo a passo.

## 🎯 Pergunta do projeto

> Com o que a estação mede agora (pressão, temperatura, umidade e chuva recente), dá para avisar com 3 horas de antecedência que vem chuva forte?

## 📊 Dados

| | |
|---|---|
| Fonte | INMET, estação automática A301 (Recife) |
| Período | 03/01/2018 a 12/11/2021 |
| Registros | 33.371 horas |
| Arquivo | `dados/df_recife_datetime.csv` |

As variáveis usadas e o tratamento de cada uma estão em `ml/features.py` e `ml/outputs/auditoria_features.md`.

## 🔬 O que foi feito

| Etapa | O que responde | Onde está |
|---|---|---|
| Auditoria e EDA | Como é a chuva em Recife e o que vem antes dela? | `Notebooks/nova_eda_#1.ipynb`, `Notebooks/nova_eda_#2.ipynb` |
| Engenharia de features | Quais sinais da estação ajudam a prever? (33 features, todas com dados até a hora atual) | `ml/features.py`, `ml/outputs/` |
| PCA | Como reduzir as variáveis antes de agrupar? (6 componentes, 97,6% da variância) | `ml/pca_transformacao.py`, `Notebooks/pca.ipynb`, `reports/pca_recife/` |
| Clusterização | Existem "tipos de clima" que se repetem? | `ml/experimento_kmeans.py`, `ml/experimento_hdbscan_recife.py`, `ml/experimento_meanshift_recife.py`, `Notebooks/dbscan_recife.ipynb` |
| Comparação dos 4 algoritmos | Qual agrupamento é mais útil para o projeto? | `ml/experimento_comparacao_clustering.py`, `reports/comparacao_clustering/` |
| Definição do alvo | O que exatamente vamos prever e como separar treino e teste? | `ml/experimento_target.py`, `reports/target_classificacao/` |
| Classificação | Qual dos 9 modelos prevê melhor a chuva? | `ml/classification/` |
| Modelo final | Qual modelo vai para o app e com qual regra de alerta? | `ml/classification/modelo_final/` |
| Explicabilidade (SHAP) | Por que o modelo decide assim? | `ml/classification/shap_modelo_final.py`, `ml/classification/results/shap/` |
| Dashboard (Dash) | Como explorar os resultados e simular uma previsão? | `dashboard/app.py` |

### Clusterização e classificação são tarefas diferentes

| | Clusterização (não supervisionada) | Classificação (supervisionada) |
|---|---|---|
| Algoritmos | K-Means, DBSCAN, HDBSCAN, Mean Shift | Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost |
| Usa rótulo? | Não. Agrupa horas parecidas pelo estado do tempo; a chuva fica de fora e só serve para conferir os grupos depois | Sim. Aprende com exemplos em que já se sabe quanto choveu nas 3 horas seguintes |
| Responde | Quais "tipos de clima" se repetem em Recife? | Quanto vai chover nas próximas 3 horas? |

O K-Means **não** classifica: ele só descreve regimes do tempo. Os rótulos dos grupos não entram como variável dos classificadores.

### Validação out-of-time

Os dados foram separados **por ano**, nunca de forma aleatória. Horas vizinhas são quase iguais; misturá-las entre treino e teste daria resultados falsamente bons.

| Partição | Anos | Horas | Para que serve |
|---|---|---:|---|
| Treino | 2018 e 2019 | 16.974 | Ajustar os modelos (padronização e balanceamento também só aqui) |
| Validação | 2020 | 8.751 | Escolher hiperparâmetros, limiar dos alertas e o modelo final |
| Teste | 2021 | 7.436 | Avaliação final, usada uma única vez, depois de todas as escolhas |

No código: a divisão está em `PARTICOES` (`ml/experimento_target.py`) e é aplicada por `carregar_dados()` (`ml/classification/preprocessing.py`), que confere com `assert` que treino < validação < teste no tempo, sem sobreposição, e que nenhuma janela do alvo cruza a virada do ano. A escolha de hiperparâmetros (`ml/classification/evaluation.py`) treina em 2018–2019 e compara os candidatos só em 2020; o limiar (`limiar_forte.py`) também é escolhido em 2020.

## 📈 Principais resultados

**Tipos de clima (clusterização, sem usar a chuva).** O K-Means encontrou 5 regimes, de "fresco e muito úmido" a "muito quente e mais seco". Os dois regimes mais úmidos concentram 90% de toda a chuva da série, e o mais quente e seco só 1%, mesmo sem a chuva ter entrado no agrupamento.

| Algoritmo | Grupos | Horas sem grupo (ruído) |
|---|---:|---:|
| K-Means (K = 5) | 5 | 0% |
| DBSCAN | 4 | 10,1% |
| HDBSCAN | 6 | 5,5% |
| Mean Shift | 6 | 0% |

Na comparação dos 4 na mesma base (`reports/comparacao_clustering/`), o K-Means foi escolhido como agrupamento principal: maior Silhouette, cobre todas as horas e separa melhor as horas com chuva. O Mean Shift, sem receber o número de grupos, chega a regimes parecidos (ARI 0,63), o que confirma o resultado.

![Horas com chuva em cada tipo de clima](reports/comparacao_clustering/figuras/chuva_por_grupo.png)

*Cada círculo é um tipo de clima encontrado por uma técnica: quanto mais à esquerda, mais fresco; quanto mais alto, mais horas com chuva; o tamanho indica quantas horas o grupo tem.*

**Previsão (classificação).** O alvo é a chuva acumulada nas próximas 3 horas, em 4 classes: sem chuva, fraca, moderada e forte (≥ 10 mm). Treinamos em 2018–2019, ajustamos em 2020 e testamos em 2021, um ano que o modelo nunca viu. Dos 9 modelos testados, os de boosting têm o maior F1 macro, mas com a regra padrão ("a classe mais provável ganha") detectam só 9–14% das chuvas fortes. Pesos de classe deram o maior recall de chuva forte; SMOTE e SMOTENC (aplicados só no treino) aumentaram o overfitting. A solução foi um limiar de decisão escolhido na validação.

![Comparação dos 9 modelos](ml/classification/results/figures/comparativo_modelos.png)

*F1 macro em 2020 e 2021, detecção da chuva forte e tempo de treino de cada modelo.*

**Modelo final: Logistic Regression com dois níveis de alerta**, resultado no teste (2021):

| Alerta | Eventos detectados | Avisos falsos por semana |
|---|---:|---:|
| Chuva moderada ou forte (≥ 2,5 mm em 3 h) | 87% | 5,6 |
| Chuva forte (≥ 10 mm em 3 h) | 82% | 7,2 |

Chuva forte acontece em menos de 2% das horas e a estação mede um único ponto, então o alerta troca precisão por cobertura: é melhor avisar a mais do que deixar passar um temporal. Os detalhes, as limitações e a verificação de vazamento de dados estão em `ml/classification/modelo_final/README.md` e `ml/classification/results/`.

![Precisão × detecção da chuva forte](ml/classification/results/limiar_forte/curva_precisao_recall_forte.png)

*Cada linha é um modelo: quanto mais alta e mais à direita, melhor ele identifica o risco de chuva forte. A Logistic Regression (azul) fica acima dos demais na faixa que interessa ao alerta.*

**Por que o modelo decide assim (SHAP).** Umidade e vapor no ar são a base do risco (48% do impacto médio), mas nas horas que antecedem chuva forte o fator decisivo é a chuva recente (46%). A quadra chuvosa (abril a julho) e a noite/madrugada aumentam o risco. O ponto fraco são as chuvas que começam de repente, sem chuva nas horas anteriores.

![Contribuição de cada variável para o risco de chuva forte](ml/classification/results/shap/figuras/beeswarm_forte.png)

*Cada ponto é uma hora de 2021: à direita, a variável aumentou o risco de chuva forte; à esquerda, reduziu. A cor indica se o valor da variável era alto (vermelho) ou baixo (azul).*

## 📊 Dashboard

`python dashboard/app.py` abre em http://127.0.0.1:8050 um painel em Dash com os dados e resultados reais do repositório:

| Aba | O que mostra | Filtros e interação |
|---|---|---|
| Visão geral | Indicadores de chuva (horas com chuva, chuva forte, desempenho do alerta), chuva por mês e faixas de chuva por ano | Anos e meses |
| Análise exploratória | Variáveis antes de chuva forte, ciclo diário da chuva e correlação com a chuva das 3 horas seguintes | Variável e época do ano |
| Clusterização | Grupos no plano do PCA, chuva em cada grupo, comparação dos 4 algoritmos e perfil do K-Means com média ± desvio | Algoritmo |
| Classificação | Métricas dos 9 modelos, matriz de confusão, métricas por classe e o efeito do limiar do alerta | Métrica, modelo, partição e limiar |
| Explicabilidade e simulação | SHAP global e de uma hora real de 2021, contrafactuais (quanto cada variável precisaria mudar para inverter o alerta) e simulador | Hora de 2021 e controles das variáveis |

![Visão geral do dashboard](docs/prints/dashboard/01_visao_geral.png)

![Contrafactuais e simulador do dashboard](docs/prints/dashboard/11_contrafactuais_simulador.png)

Os prints de todas as abas do dashboard e das telas do app (previsão por bairro, alertas e simulação de chuva forte) ficam em [`docs/prints/`](docs/prints/).

## 🗂️ Estrutura

```text
dados/                    dados da estação (CSV horário) e bases derivadas
ml/                       pipeline em Python: leitura, features e experimentos de clusterização
├── classification/       treino, avaliação e comparação dos 9 classificadores
│   ├── modelo_final/     modelo congelado (JSON), métricas e features exigidas
│   ├── prever.py         previsão para a API e o dashboard
│   └── results/          métricas, matrizes de confusão, limiar, auditoria e SHAP
└── outputs/              auditoria das features
Notebooks/                análises exploratórias e notebooks de clusterização
reports/                  relatórios e figuras de cada experimento (prontos para o artigo)
docs/                     resultados e decisões do projeto (página, PDF e tabelas/figuras do artigo)
dashboard/                dashboard em Dash com os resultados reais (app.py)
```

`Notebooks/antigo/` e `ml/antigo/` guardam as primeiras versões das análises, mantidas como registro.

## 🚀 Como executar

```bash
git clone https://github.com/MisaelMarcos/PSI3
cd PSI3
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

Cada experimento gera seus resultados de novo com um comando, na raiz do repositório:

```bash
python ml/pca_transformacao.py                    # padronização + PCA usados na clusterização
python ml/experimento_kmeans.py                   # clusterização K-Means
python ml/experimento_meanshift_recife.py         # Mean Shift
python ml/experimento_comparacao_clustering.py    # comparação dos 4 algoritmos de clusterização
python ml/classification/train_baselines.py       # modelos da classificação (idem train_ensembles / train_boosting)
python ml/classification/comparison.py            # tabela comparativa dos 9 modelos
python ml/classification/modelo_final.py          # modelo final congelado
python ml/classification/shap_modelo_final.py     # explicabilidade (SHAP)
python ml/classification/relatorio_resultados.py  # documento de resultados (docs/)
python ml/artigo_figuras_tabelas.py               # tabelas e figuras do artigo (docs/artigo/)
python dashboard/app.py                           # dashboard em http://127.0.0.1:8050
python ml/classification/prever.py dados/df_recife_datetime.csv   # previsão para a última hora da base
```

## 📱 Como abrir o app

O aplicativo (React Native com Expo) fica no repositório [MisaelMarcos/DSI](https://github.com/MisaelMarcos/DSI) e usa o modelo final deste projeto. Dá para abrir tudo pelo terminal, no navegador, sem celular. Pré-requisitos: Python 3 e Node.js 18+.

Terminal 1, a API com o modelo de chuva (o modelo congelado já vem no repositório, não precisa treinar):

```bash
git clone https://github.com/MisaelMarcos/DSI
cd DSI/src/backend/ml
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python collect_inmet.py           # baixa a leitura mais recente da estação A301
python -m uvicorn api:app --port 8000
```

Terminal 2, o app:

```bash
cd DSI
npm install
npm run web                       # abre em http://localhost:8081
```

Crie uma conta na tela de cadastro e escolha um bairro. A tela inicial mostra a previsão das próximas 3 horas e o risco de alagamento do bairro, e a aba Alertas liga os avisos de chuva forte e de alagamento, define em quais horários eles podem tocar (Madrugada, Manhã, Tarde, Noite ou um intervalo próprio) e tem um simulador de chuva forte. Para abrir no celular, use `npx expo start --host lan` e escaneie o QR Code com o Expo Go (detalhes no README do DSI).

## 👥 Equipe

| Integrante | GitHub |
|---|---|
| Arthur Iarley Nascimento do Carmo | [@1arley](https://github.com/1arley) |
| Daniel Zacheu | [@daniel-zach](https://github.com/daniel-zach) |
| Lucas Ferreira Pinto | [@Lucasf-p](https://github.com/Lucasf-p) |
| Luís Gabriel Araújo do Nascimento | [@luisgabriel-ui](https://github.com/luisgabriel-ui) |
| Misael Marcos da Costa Gomes | [@MisaelMarcos](https://github.com/MisaelMarcos) |
| Wanderson Mendonça Correia | [@wanderscn](https://github.com/wanderscn) |

## 📚 Créditos

O repositório partiu do material-base da disciplina, do Prof. Gabriel Alves ([gaaj-ufrpe/pisi3-bsi-ufrpe](https://github.com/gaaj-ufrpe/pisi3-bsi-ufrpe)). Os exemplos de Streamlit desse material foram retirados daqui por não fazerem parte do projeto e continuam no repositório original. Dados meteorológicos: Instituto Nacional de Meteorologia (INMET).
