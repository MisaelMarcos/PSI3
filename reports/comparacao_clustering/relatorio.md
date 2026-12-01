# Comparação dos algoritmos de clusterização — K-Means, DBSCAN, HDBSCAN e Mean Shift

## Como a comparação foi feita

- **Mesma matriz para todos:** 33.371 horas, 8 variáveis (pressão, temperatura, ponto de orvalho, umidade, hora e mês em seno/cosseno), StandardScaler + PCA com 6 componentes (97,61% da variância), pela função `pca_transformacao.pipeline_pca()`.
- **Configuração escolhida por cada dupla**, sem reajuste: K-Means (`ml/experimento_kmeans.py`), DBSCAN (`Notebooks/dbscan_recife.ipynb (configuração C6)`), HDBSCAN (`ml/experimento_hdbscan_recife.py`) e Mean Shift (`ml/experimento_meanshift_recife.py`). Os números reproduzem exatamente os relatórios de cada um.
- **Mesmas métricas:** a função `_evaluate_partition` do HDBSCAN. Silhouette numa amostra fixa de 5.000 horas; Davies–Bouldin e Calinski–Harabasz na base inteira. Nos métodos de densidade, as métricas excluem o ruído.
- **A chuva não entrou em nenhum ajuste.** Ela é usada só como validação externa: um agrupamento útil para o projeto separa horas com e sem chuva. Na base inteira, 13,6% das horas têm chuva.
- **Concordância** entre dois métodos pelo ARI (1 = mesmos grupos; 0 = concordância de acaso).

## Tabela comparativa

| Algoritmo | Tipo | Parâmetros | Grupos | Ruído | Menor–maior grupo | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Horas com chuva por grupo | Chuva nos 2 grupos mais chuvosos | Tempo | ARI vs. K-Means |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K-Means | Particional (centroides) | K=5, n_init=10 | 5 | 0,0% | 16,7–22,8% | 0,2173 | 1,453 | 8.907 | 2,3–26,2% | 90% | 0,2 s | 1,00 |
| DBSCAN | Densidade fixa (eps global) | eps=0,66, min_samples=24 | 4 | 10,1% | 7,2–39,9% | 0,0222 | 2,131 | 3.272 | 6,5–23,8% | 69% | 0,5 s | 0,19 |
| HDBSCAN | Densidade hierárquica (variável) | min_cluster_size=25, min_samples=5, eom | 6 | 5,5% | 7,4–33,3% | 0,0083 | 3,775 | 2.915 | 5,8–23,4% | 67% | 5,3 s | 0,20 |
| Mean Shift | Densidade (busca de modas) | bandwidth=1,857 | 6 | 0,0% | 11,0–21,5% | 0,2142 | 1,388 | 8.185 | 1,4–26,5% | 88% | 7,5 s | 0,63 |

![Métricas](figuras/metricas_4_algoritmos.png)

## Quantidade de grupos e ruído

- K-Means e Mean Shift atribuem todas as horas a um grupo: 5 e 6 grupos, com tamanhos equilibrados (16,7–22,8% e 11,0–21,5%).
- DBSCAN e HDBSCAN deixam 10,1% e 5,5% das horas sem grupo e formam grupos muito desiguais. No DBSCAN, os dois maiores somam 75% das horas; no HDBSCAN, 63%.
- **O ruído não é aleatório:** as horas marcadas como ruído têm chuva em 21,8% (DBSCAN) e 23,7% (HDBSCAN) dos casos, contra 13,6% na base. Para os métodos de densidade, o tempo chuvoso aparece como condição atípica, longe dos núcleos densos de tempo estável.

## Métricas de avaliação

- **Separação:** K-Means (0,2173) e Mean Shift (0,2142) têm as maiores Silhouettes e os menores Davies–Bouldin. DBSCAN (0,0222) e HDBSCAN (0,0083) ficam perto de zero.
- **Todas as Silhouettes são baixas** (abaixo de 0,25): os regimes de tempo formam um contínuo, sem lacunas nítidas entre eles, como mostra o PCA (`Notebooks/pca.ipynb`). Por isso os métodos de densidade, que procuram regiões densas separadas por regiões vazias, encontram poucos núcleos grandes e muitos pontos de fronteira.
- **Validação com chuva:** K-Means e Mean Shift separam muito melhor as horas chuvosas. A proporção de horas com chuva vai de 2,3% a 26,2% entre os grupos do K-Means, e os dois grupos mais chuvosos concentram 90% de toda a chuva (Mean Shift: 88%). No DBSCAN e no HDBSCAN essa concentração cai para 69% e 67%.

![Chuva por grupo](figuras/chuva_por_grupo.png)

## Tempo de execução

K-Means: 0,2 s; DBSCAN: 0,5 s; HDBSCAN: 5,3 s; Mean Shift: 7,5 s (um ajuste com a configuração escolhida, nesta máquina). Todos são viáveis para 33 mil horas. O custo maior está na escolha de parâmetros: K de 2 a 20 no K-Means, 25 combinações no HDBSCAN e 9 bandwidths no Mean Shift.

## Concordância entre os métodos

![ARI](figuras/concordancia_ari.png)

Há dois "blocos": K-Means e Mean Shift concordam entre si (ARI 0,63), DBSCAN e HDBSCAN também (ARI 0,70), mas os blocos quase não concordam um com o outro (ARI entre 0,16 e 0,20). Os dois primeiros dividem o espaço em regiões de tamanho parecido; os dois últimos separam núcleos densos do resto.

![Grupos no PCA](figuras/grupos_pca_4_algoritmos.png)

## Características dos grupos

Grupos numerados pela temperatura média crescente, com os atributos originais.

### K-Means (K = 5)

| Grupo | Participação | Temp. | Umidade | Orvalho | Pressão | Horas com chuva | Parcela da chuva total |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 — Fresco e muito úmido | 21,6% | 22,7 °C | 89% | 20,8 °C | 1.015,0 mB | 26,2% | 37,0% |
| C1 — Morno e abafado | 22,8% | 25,1 °C | 88% | 22,9 °C | 1.011,9 mB | 23,5% | 53,2% |
| C2 — Morno e umidade intermediária | 18,7% | 25,4 °C | 79% | 21,4 °C | 1.011,9 mB | 7,0% | 6,6% |
| C3 — Quente e menos úmido | 16,7% | 27,3 °C | 67% | 20,5 °C | 1.014,4 mB | 4,7% | 2,1% |
| C4 — Muito quente e mais seco | 20,3% | 29,8 °C | 62% | 21,7 °C | 1.011,1 mB | 2,3% | 1,1% |

### Mean Shift

| Grupo | Participação | Temp. | Umidade | Orvalho | Pressão | Horas com chuva | Parcela da chuva total |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 21,5% | 22,7 °C | 90% | 20,8 °C | 1.014,8 mB | 26,5% | 38,2% |
| C1 | 20,8% | 24,5 °C | 89% | 22,6 °C | 1.011,7 mB | 23,7% | 49,9% |
| C2 | 17,3% | 25,9 °C | 76% | 21,4 °C | 1.012,1 mB | 5,0% | 4,4% |
| C3 | 16,0% | 26,8 °C | 70% | 20,7 °C | 1.014,7 mB | 7,4% | 4,2% |
| C4 | 13,5% | 29,3 °C | 68% | 22,6 °C | 1.011,0 mB | 5,6% | 3,0% |
| C5 | 11,0% | 29,7 °C | 59% | 20,7 °C | 1.011,9 mB | 1,4% | 0,3% |

### DBSCAN

| Grupo | Participação | Temp. | Umidade | Orvalho | Pressão | Horas com chuva | Parcela da chuva total |
|---|---:|---:|---:|---:|---:|---:|---:|
| ruído | 10,1% | 25,8 °C | 78% | 21,3 °C | 1.013,5 mB | 21,8% | 16,7% |
| C0 | 7,6% | 23,9 °C | 84% | 20,9 °C | 1.014,9 mB | 23,8% | 11,9% |
| C1 | 35,3% | 26,0 °C | 74% | 20,8 °C | 1.013,3 mB | 7,7% | 13,2% |
| C2 | 39,9% | 26,1 °C | 81% | 22,3 °C | 1.012,0 mB | 16,0% | 56,0% |
| C3 | 7,2% | 27,3 °C | 72% | 21,5 °C | 1.011,8 mB | 6,5% | 2,1% |

### HDBSCAN

| Grupo | Participação | Temp. | Umidade | Orvalho | Pressão | Horas com chuva | Parcela da chuva total |
|---|---:|---:|---:|---:|---:|---:|---:|
| ruído | 5,5% | 26,2 °C | 76% | 21,3 °C | 1.013,1 mB | 23,7% | 10,3% |
| C0 | 8,4% | 24,0 °C | 84% | 20,8 °C | 1.015,0 mB | 23,4% | 13,2% |
| C1 | 8,2% | 24,1 °C | 81% | 20,4 °C | 1.015,7 mB | 18,0% | 8,3% |
| C2 | 33,3% | 25,8 °C | 82% | 22,3 °C | 1.012,3 mB | 17,8% | 53,8% |
| C3 | 29,6% | 26,4 °C | 73% | 20,9 °C | 1.012,7 mB | 5,8% | 7,8% |
| C4 | 7,6% | 27,3 °C | 72% | 21,6 °C | 1.011,8 mB | 6,7% | 2,3% |
| C5 | 7,4% | 27,4 °C | 75% | 22,4 °C | 1.011,0 mB | 8,7% | 4,3% |

K-Means e Mean Shift descrevem o mesmo gradiente: de um regime fresco e muito úmido (≈ 22,7 °C, ≈ 89% de umidade, chuva em ≈ 26% das horas) a um regime quente e seco (≈ 30 °C, ≈ 60% de umidade, chuva em menos de 3% das horas). O Mean Shift divide a ponta quente em dois grupos, separando um regime com ponto de orvalho mais alto de outro mais seco. DBSCAN e HDBSCAN concentram a maior parte das horas em um ou dois grupos de condições médias e deixam como ruído ou grupos pequenos as condições menos frequentes.

## Vantagens e limitações de cada método

| Método | Vantagens | Limitações |
|---|---|---|
| **K-Means** | Rápido, cobre todas as horas, grupos equilibrados e fáceis de interpretar pelos centroides; maior Silhouette e a melhor separação das horas com chuva. | Exige escolher K (feito por Elbow, Silhouette e Davies–Bouldin); supõe grupos de formato aproximadamente esférico; força toda hora a pertencer a um grupo, mesmo as atípicas. |
| **DBSCAN** | Não exige K; identifica horas atípicas como ruído; encontra grupos de formato livre. | Um único `eps` para toda a base, numa nuvem de densidade variável; resultado sensível a `eps` e `min_samples`; aqui formou grupos muito desiguais, Silhouette perto de zero e 10,1% de ruído. |
| **HDBSCAN** | Não exige K nem `eps`; lida com densidade variável; dá a probabilidade de pertencer ao grupo e foi muito estável na subamostragem (`reports/hdbscan_recife`); bom para isolar condições atípicas. | Grupos muito desiguais; Silhouette perto de zero; parte do ruído (5,5%) são justamente as horas chuvosas, que interessam ao projeto. |
| **Mean Shift** | Não exige K: encontra sozinho o número de modas; cobre todas as horas; concorda com o K-Means e confirma os regimes. | O resultado depende muito do `bandwidth` (de 1 a 20 grupos na grade testada); o mais lento dos quatro; supõe núcleos de densidade bem definidos, o que a base não tem. |

## Abordagens mais relevantes para o trabalho

1. **K-Means (K = 5) como agrupamento principal do artigo e do dashboard.** Tem a melhor combinação de separação (maior Silhouette), cobertura total, grupos equilibrados e interpretáveis e, principalmente, a melhor separação das horas com chuva, sem usar a chuva no ajuste: os dois regimes úmidos concentram 90% da chuva.
2. **Mean Shift como confirmação independente.** Sem receber o número de grupos, chega a regimes muito parecidos (ARI 0,63 com o K-Means). Isso mostra que os regimes não são um artefato do K escolhido.
3. **HDBSCAN como análise complementar de condições atípicas.** O ruído dele concentra horas chuvosas, uma leitura útil para a discussão, e o método é estável. Não serve como partição principal, porque deixa grandes blocos misturados.
4. **DBSCAN como referência**, superado pelo HDBSCAN no mesmo papel: com `eps` global, separa pior e marca mais horas como ruído.

## Arquivos para o artigo

- `tabela_comparativa.csv`: a tabela acima, com todas as métricas.
- `perfis_grupos.csv`: perfil meteorológico e chuva de cada grupo de cada método.
- `concordancia_ari.csv`: ARI entre os 4 métodos.
- `registros_clusterizados.csv`: o grupo de cada hora em cada método (`-1` = ruído).
- `figuras/`: PNG (300 dpi) e PDF.

Para reproduzir, na raiz do repositório: `python ml/experimento_comparacao_clustering.py`.
