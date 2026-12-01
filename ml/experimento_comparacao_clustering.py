"""DIA 4 — Comparacao de K-Means, DBSCAN, HDBSCAN e Mean Shift (Recife, INMET A301).

Os quatro algoritmos rodam com a configuracao escolhida por cada dupla, sobre a MESMA matriz
(`pca_transformacao.pipeline_pca`: 8 features, StandardScaler + PCA >= 95%) e sao avaliados
pela MESMA funcao (`_evaluate_partition` do HDBSCAN, mesma amostra de Silhouette). A chuva nao
entra no ajuste: e usada so como validacao externa dos grupos.

Saidas em reports/comparacao_clustering/: tabela comparativa, perfis dos grupos, concordancia
(ARI) entre metodos, relatorio e figuras para o artigo.

Rodar na raiz do repositorio:  python ml/experimento_comparacao_clustering.py
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, MeanShift
from sklearn.metrics import adjusted_rand_score

from config import RANDOM_STATE
from experimento_hdbscan_recife import _canonical_labels, _evaluate_partition
from experimento_kmeans import CLUSTER_NAMES, K_FINAL, N_INIT, _integer, _number
from features import COLUNAS_ORIGINAIS_METEOROLOGICAS
from pca_transformacao import carregar_matriz

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "comparacao_clustering"
FIGURES_DIR = OUTPUT_DIR / "figuras"
SILHOUETTE_SAMPLE_SIZE = 5000  # mesma amostra (tamanho e semente) do HDBSCAN e do Mean Shift

_MS = json.loads((ROOT / "reports" / "meanshift_recife" / "reproducibilidade.json").read_text(encoding="utf-8"))
_HD = json.loads((ROOT / "reports" / "hdbscan_recife" / "reproducibilidade.json").read_text(encoding="utf-8"))["config_escolhida"]

ALGORITMOS = {
    "K-Means": {
        "tipo": "Particional (centroides)",
        "parametros": f"K={K_FINAL}, n_init={N_INIT}",
        "modelo": lambda: KMeans(n_clusters=K_FINAL, n_init=N_INIT, random_state=RANDOM_STATE),
        "origem": "ml/experimento_kmeans.py",
    },
    "DBSCAN": {
        "tipo": "Densidade fixa (eps global)",
        "parametros": "eps=0,66, min_samples=24",
        "modelo": lambda: DBSCAN(eps=0.66, min_samples=24, n_jobs=-1),
        "origem": "Notebooks/dbscan_recife.ipynb (configuração C6)",
    },
    "HDBSCAN": {
        "tipo": "Densidade hierárquica (variável)",
        "parametros": f"min_cluster_size={_HD['min_cluster_size']}, min_samples={_HD['min_samples']}, {_HD['method']}",
        "modelo": lambda: HDBSCAN(min_cluster_size=_HD["min_cluster_size"], min_samples=_HD["min_samples"],
                                  cluster_selection_method=_HD["method"], n_jobs=-1),
        "origem": "ml/experimento_hdbscan_recife.py",
    },
    "Mean Shift": {
        "tipo": "Densidade (busca de modas)",
        "parametros": f"bandwidth={_number(_MS['bandwidth_escolhido'], 3)}",
        "modelo": lambda: MeanShift(bandwidth=_MS["bandwidth_escolhido"], bin_seeding=True,
                                    min_bin_freq=_MS["min_bin_freq"], cluster_all=True, n_jobs=-1),
        "origem": "ml/experimento_meanshift_recife.py",
    },
}


def _save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _perfis(base: pd.DataFrame, rotulos: dict[str, np.ndarray]) -> pd.DataFrame:
    chuva = base["precip_mm_limpa"].to_numpy()
    linhas = []
    for alg, rot in rotulos.items():
        for c in sorted(np.unique(rot)):
            m = rot == c
            g = base.loc[m]
            linhas.append({
                "algoritmo": alg,
                "cluster": "ruído" if c == -1 else f"C{c}",
                "registros": int(m.sum()),
                "participacao_pct": m.mean() * 100,
                **{f"{col}_media": g[col].mean() for col in COLUNAS_ORIGINAIS_METEOROLOGICAS},
                "horas_com_chuva_pct": (chuva[m] > 0).mean() * 100,
                "parcela_da_chuva_total_pct": chuva[m].sum() / chuva.sum() * 100,
            })
    return pd.DataFrame(linhas)


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    base, features, X, pipe = carregar_matriz()
    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(X), size=min(SILHOUETTE_SAMPLE_SIZE, len(X)), replace=False)
    chuva = base["precip_mm_limpa"].to_numpy() > 0

    rotulos, linhas = {}, []
    for alg, cfg in ALGORITMOS.items():
        t0 = time.perf_counter()
        rot = cfg["modelo"]().fit_predict(X)
        tempo = time.perf_counter() - t0
        rot = _canonical_labels(rot, base)  # 0..k-1 por temperatura media crescente; -1 = ruido
        rotulos[alg] = rot
        ev = _evaluate_partition(X, rot, sample_idx)
        validos = rot != -1
        taxa = pd.Series(chuva[validos]).groupby(rot[validos]).mean() * 100
        volume = pd.Series(base["precip_mm_limpa"].to_numpy()[validos]).groupby(rot[validos]).sum()
        linhas.append({
            "algoritmo": alg, "tipo": cfg["tipo"], "parametros": cfg["parametros"], "origem": cfg["origem"],
            "tempo_s": tempo,
            **{k: v for k, v in ev.items() if k not in ("prob_media_nao_ruido", "alta_confianca_pct")},
            "chuva_pct_min_cluster": taxa.min(), "chuva_pct_max_cluster": taxa.max(),
            "chuva_2_grupos_mais_chuvosos_pct": volume.sort_values().iloc[-2:].sum() / base["precip_mm_limpa"].sum() * 100,
        })
        print(f"   {alg:<11} k={ev['n_clusters']} ruido={ev['ruido_pct']:5.2f}% sil={ev['silhouette_nao_ruido']:.4f} "
              f"DBI={ev['davies_bouldin_nao_ruido']:.3f} chuva {taxa.min():.1f}-{taxa.max():.1f}% ({tempo:.1f}s)")

    tabela = pd.DataFrame(linhas)
    nomes = list(ALGORITMOS)
    ari = pd.DataFrame([[adjusted_rand_score(rotulos[a], rotulos[b]) for b in nomes] for a in nomes], index=nomes, columns=nomes)
    tabela["ari_vs_kmeans"] = [ari.loc[a, "K-Means"] for a in tabela["algoritmo"]]
    perfis = _perfis(base, rotulos)

    tabela.to_csv(OUTPUT_DIR / "tabela_comparativa.csv", index=False, float_format="%.6f")
    perfis.to_csv(OUTPUT_DIR / "perfis_grupos.csv", index=False, float_format="%.4f")
    ari.to_csv(OUTPUT_DIR / "concordancia_ari.csv", float_format="%.4f")
    reg = base[["datetime_utc"]].astype(str).copy()
    for alg in nomes:
        reg[f"cluster_{alg.lower().replace(' ', '_').replace('-', '')}"] = rotulos[alg]
    reg.to_csv(OUTPUT_DIR / "registros_clusterizados.csv", index=False)

    _figuras(X, base, tabela, perfis, ari, rotulos)
    (OUTPUT_DIR / "relatorio.md").write_text(_relatorio(tabela, perfis, ari, pipe, base), encoding="utf-8")
    print(tabela[["algoritmo", "n_clusters", "ruido_pct", "silhouette_nao_ruido", "davies_bouldin_nao_ruido",
                  "calinski_harabasz_nao_ruido", "tempo_s", "chuva_pct_min_cluster", "chuva_pct_max_cluster",
                  "chuva_2_grupos_mais_chuvosos_pct", "ari_vs_kmeans"]].round(3).to_string(index=False))
    print(ari.round(3))


def _figuras(X, base, tabela, perfis, ari, rotulos) -> None:
    amostra = np.random.default_rng(RANDOM_STATE).choice(len(X), size=min(8000, len(X)), replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
    for ax, (alg, rot) in zip(axes.flat, rotulos.items()):
        ra = rot[amostra]
        cores = sns.color_palette("colorblind", max(int(ra.max()) + 1, 6))
        for c in np.unique(ra):
            m = ra == c
            ax.scatter(X[amostra][m, 0], X[amostra][m, 1], s=3, alpha=0.5,
                       color="#bdbdbd" if c == -1 else cores[int(c)], label="ruído" if c == -1 else f"C{c}")
        linha = tabela.set_index("algoritmo").loc[alg]
        ax.set(title=f"{alg} — {int(linha.n_clusters)} grupos, {_number(linha.ruido_pct, 1)}% ruído")
        ax.legend(markerscale=4, fontsize=7, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("PC1")
    for ax in axes[:, 0]:
        ax.set_ylabel("PC2")
    fig.suptitle("Os 4 algoritmos no plano PC1 × PC2 (mesma amostra de 8.000 horas)", y=1.0)
    fig.tight_layout()
    _save_figure(fig, "grupos_pca_4_algoritmos")

    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    paineis = [("silhouette_nao_ruido", "Silhouette (maior é melhor)"), ("davies_bouldin_nao_ruido", "Davies–Bouldin (menor é melhor)"),
               ("ruido_pct", "Horas sem grupo — ruído (%)"), ("tempo_s", "Tempo de execução (s)")]
    cores = sns.color_palette("colorblind", 4)
    for ax, (col, titulo) in zip(axes, paineis):
        ax.bar(tabela["algoritmo"], tabela[col], color=cores)
        ax.set(title=titulo)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save_figure(fig, "metricas_4_algoritmos")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(ari, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "ARI"})
    ax.set(title="Concordância entre os métodos (ARI)")
    fig.tight_layout()
    _save_figure(fig, "concordancia_ari")

    p = perfis[perfis["cluster"] != "ruído"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (alg, g) in enumerate(p.groupby("algoritmo", sort=False)):
        ax.scatter(g["temp_c_media"], g["horas_com_chuva_pct"], s=g["participacao_pct"] * 25, alpha=0.65,
                   color=cores[list(ALGORITMOS).index(alg)], label=alg, edgecolor="black", linewidth=0.4)
    ax.set(title="Validação externa: temperatura média × horas com chuva de cada grupo (tamanho = participação)",
           xlabel="Temperatura média do grupo (°C)", ylabel="Horas com chuva no grupo (%)")
    ax.legend(markerscale=0.5)
    fig.tight_layout()
    _save_figure(fig, "chuva_por_grupo")


def _relatorio(tabela, perfis, ari, pipe, base) -> str:
    t = tabela.set_index("algoritmo")
    n = lambda v, c=3: _number(float(v), c)  # noqa: E731
    media_chuva = (base["precip_mm_limpa"] > 0).mean() * 100
    pca = pipe.named_steps["pca"]

    tab = "\n".join(
        f"| {a} | {r.tipo} | {r.parametros} | {int(r.n_clusters)} | {n(r.ruido_pct, 1)}% | {n(r.menor_cluster_pct, 1)}–{n(r.maior_cluster_pct, 1)}% | "
        f"{n(r.silhouette_nao_ruido, 4)} | {n(r.davies_bouldin_nao_ruido)} | {_integer(int(round(r.calinski_harabasz_nao_ruido)))} | "
        f"{n(r.chuva_pct_min_cluster, 1)}–{n(r.chuva_pct_max_cluster, 1)}% | {n(r.chuva_2_grupos_mais_chuvosos_pct, 0)}% | "
        f"{n(r.tempo_s, 1)} s | {n(r.ari_vs_kmeans, 2)} |"
        for a, r in t.iterrows()
    )

    def perfil(alg: str) -> str:
        p = perfis[perfis["algoritmo"] == alg]
        nomes = CLUSTER_NAMES if alg == "K-Means" else {}
        return "\n".join(
            f"| {r.cluster}{(' — ' + nomes[int(r.cluster[1:])]) if nomes and r.cluster != 'ruído' else ''} | "
            f"{n(r.participacao_pct, 1)}% | {n(r.temp_c_media, 1)} °C | {n(r.umid_pct_media, 0)}% | {n(r.temp_orvalho_c_media, 1)} °C | "
            f"{n(r.pressao_mb_media, 1)} mB | {n(r.horas_com_chuva_pct, 1)}% | {n(r.parcela_da_chuva_total_pct, 1)}% |"
            for r in p.itertuples()
        )

    cab = ("| Grupo | Participação | Temp. | Umidade | Orvalho | Pressão | Horas com chuva | Parcela da chuva total |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|")
    ruido = perfis[perfis["cluster"] == "ruído"].set_index("algoritmo")
    maior = {a: perfis[(perfis["algoritmo"] == a) & (perfis["cluster"] != "ruído")]["participacao_pct"].nlargest(2).to_list()
             for a in ("DBSCAN", "HDBSCAN")}

    return f"""# Comparação dos algoritmos de clusterização — K-Means, DBSCAN, HDBSCAN e Mean Shift

## Como a comparação foi feita

- **Mesma matriz para todos:** {_integer(len(base))} horas, 8 variáveis (pressão, temperatura, ponto de orvalho, umidade, hora e mês em seno/cosseno), StandardScaler + PCA com {pca.n_components_} componentes ({n(pca.explained_variance_ratio_.sum() * 100, 2)}% da variância), pela função `pca_transformacao.pipeline_pca()`.
- **Configuração escolhida por cada dupla**, sem reajuste: K-Means (`{t.loc['K-Means', 'origem']}`), DBSCAN (`{t.loc['DBSCAN', 'origem']}`), HDBSCAN (`{t.loc['HDBSCAN', 'origem']}`) e Mean Shift (`{t.loc['Mean Shift', 'origem']}`). Os números reproduzem exatamente os relatórios de cada um.
- **Mesmas métricas:** a função `_evaluate_partition` do HDBSCAN. Silhouette numa amostra fixa de {_integer(SILHOUETTE_SAMPLE_SIZE)} horas; Davies–Bouldin e Calinski–Harabasz na base inteira. Nos métodos de densidade, as métricas excluem o ruído.
- **A chuva não entrou em nenhum ajuste.** Ela é usada só como validação externa: um agrupamento útil para o projeto separa horas com e sem chuva. Na base inteira, {n(media_chuva, 1)}% das horas têm chuva.
- **Concordância** entre dois métodos pelo ARI (1 = mesmos grupos; 0 = concordância de acaso).

## Tabela comparativa

| Algoritmo | Tipo | Parâmetros | Grupos | Ruído | Menor–maior grupo | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Horas com chuva por grupo | Chuva nos 2 grupos mais chuvosos | Tempo | ARI vs. K-Means |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{tab}

![Métricas](figuras/metricas_4_algoritmos.png)

## Quantidade de grupos e ruído

- K-Means e Mean Shift atribuem todas as horas a um grupo: 5 e 6 grupos, com tamanhos equilibrados ({n(t.loc['K-Means', 'menor_cluster_pct'], 1)}–{n(t.loc['K-Means', 'maior_cluster_pct'], 1)}% e {n(t.loc['Mean Shift', 'menor_cluster_pct'], 1)}–{n(t.loc['Mean Shift', 'maior_cluster_pct'], 1)}%).
- DBSCAN e HDBSCAN deixam {n(t.loc['DBSCAN', 'ruido_pct'], 1)}% e {n(t.loc['HDBSCAN', 'ruido_pct'], 1)}% das horas sem grupo e formam grupos muito desiguais. No DBSCAN, os dois maiores somam {n(sum(maior['DBSCAN']), 0)}% das horas; no HDBSCAN, {n(sum(maior['HDBSCAN']), 0)}%.
- **O ruído não é aleatório:** as horas marcadas como ruído têm chuva em {n(ruido.loc['DBSCAN', 'horas_com_chuva_pct'], 1)}% (DBSCAN) e {n(ruido.loc['HDBSCAN', 'horas_com_chuva_pct'], 1)}% (HDBSCAN) dos casos, contra {n(media_chuva, 1)}% na base. Para os métodos de densidade, o tempo chuvoso aparece como condição atípica, longe dos núcleos densos de tempo estável.

## Métricas de avaliação

- **Separação:** K-Means ({n(t.loc['K-Means', 'silhouette_nao_ruido'], 4)}) e Mean Shift ({n(t.loc['Mean Shift', 'silhouette_nao_ruido'], 4)}) têm as maiores Silhouettes e os menores Davies–Bouldin. DBSCAN ({n(t.loc['DBSCAN', 'silhouette_nao_ruido'], 4)}) e HDBSCAN ({n(t.loc['HDBSCAN', 'silhouette_nao_ruido'], 4)}) ficam perto de zero.
- **Todas as Silhouettes são baixas** (abaixo de 0,25): os regimes de tempo formam um contínuo, sem lacunas nítidas entre eles, como mostra o PCA (`Notebooks/pca.ipynb`). Por isso os métodos de densidade, que procuram regiões densas separadas por regiões vazias, encontram poucos núcleos grandes e muitos pontos de fronteira.
- **Validação com chuva:** K-Means e Mean Shift separam muito melhor as horas chuvosas. A proporção de horas com chuva vai de {n(t.loc['K-Means', 'chuva_pct_min_cluster'], 1)}% a {n(t.loc['K-Means', 'chuva_pct_max_cluster'], 1)}% entre os grupos do K-Means, e os dois grupos mais chuvosos concentram {n(t.loc['K-Means', 'chuva_2_grupos_mais_chuvosos_pct'], 0)}% de toda a chuva (Mean Shift: {n(t.loc['Mean Shift', 'chuva_2_grupos_mais_chuvosos_pct'], 0)}%). No DBSCAN e no HDBSCAN essa concentração cai para {n(t.loc['DBSCAN', 'chuva_2_grupos_mais_chuvosos_pct'], 0)}% e {n(t.loc['HDBSCAN', 'chuva_2_grupos_mais_chuvosos_pct'], 0)}%.

![Chuva por grupo](figuras/chuva_por_grupo.png)

## Tempo de execução

K-Means: {n(t.loc['K-Means', 'tempo_s'], 1)} s; DBSCAN: {n(t.loc['DBSCAN', 'tempo_s'], 1)} s; HDBSCAN: {n(t.loc['HDBSCAN', 'tempo_s'], 1)} s; Mean Shift: {n(t.loc['Mean Shift', 'tempo_s'], 1)} s (um ajuste com a configuração escolhida, nesta máquina). Todos são viáveis para 33 mil horas. O custo maior está na escolha de parâmetros: K de 2 a 20 no K-Means, 25 combinações no HDBSCAN e 9 bandwidths no Mean Shift.

## Concordância entre os métodos

![ARI](figuras/concordancia_ari.png)

Há dois "blocos": K-Means e Mean Shift concordam entre si (ARI {n(ari.loc['K-Means', 'Mean Shift'], 2)}), DBSCAN e HDBSCAN também (ARI {n(ari.loc['DBSCAN', 'HDBSCAN'], 2)}), mas os blocos quase não concordam um com o outro (ARI entre {n(min(ari.loc['K-Means', 'DBSCAN'], ari.loc['K-Means', 'HDBSCAN'], ari.loc['Mean Shift', 'DBSCAN'], ari.loc['Mean Shift', 'HDBSCAN']), 2)} e {n(max(ari.loc['K-Means', 'DBSCAN'], ari.loc['K-Means', 'HDBSCAN'], ari.loc['Mean Shift', 'DBSCAN'], ari.loc['Mean Shift', 'HDBSCAN']), 2)}). Os dois primeiros dividem o espaço em regiões de tamanho parecido; os dois últimos separam núcleos densos do resto.

![Grupos no PCA](figuras/grupos_pca_4_algoritmos.png)

## Características dos grupos

Grupos numerados pela temperatura média crescente, com os atributos originais.

### K-Means (K = 5)

{cab}
{perfil('K-Means')}

### Mean Shift

{cab}
{perfil('Mean Shift')}

### DBSCAN

{cab}
{perfil('DBSCAN')}

### HDBSCAN

{cab}
{perfil('HDBSCAN')}

K-Means e Mean Shift descrevem o mesmo gradiente: de um regime fresco e muito úmido (≈ 22,7 °C, ≈ 89% de umidade, chuva em ≈ 26% das horas) a um regime quente e seco (≈ 30 °C, ≈ 60% de umidade, chuva em menos de 3% das horas). O Mean Shift divide a ponta quente em dois grupos, separando um regime com ponto de orvalho mais alto de outro mais seco. DBSCAN e HDBSCAN concentram a maior parte das horas em um ou dois grupos de condições médias e deixam como ruído ou grupos pequenos as condições menos frequentes.

## Vantagens e limitações de cada método

| Método | Vantagens | Limitações |
|---|---|---|
| **K-Means** | Rápido, cobre todas as horas, grupos equilibrados e fáceis de interpretar pelos centroides; maior Silhouette e a melhor separação das horas com chuva. | Exige escolher K (feito por Elbow, Silhouette e Davies–Bouldin); supõe grupos de formato aproximadamente esférico; força toda hora a pertencer a um grupo, mesmo as atípicas. |
| **DBSCAN** | Não exige K; identifica horas atípicas como ruído; encontra grupos de formato livre. | Um único `eps` para toda a base, numa nuvem de densidade variável; resultado sensível a `eps` e `min_samples`; aqui formou grupos muito desiguais, Silhouette perto de zero e {n(t.loc['DBSCAN', 'ruido_pct'], 1)}% de ruído. |
| **HDBSCAN** | Não exige K nem `eps`; lida com densidade variável; dá a probabilidade de pertencer ao grupo e foi muito estável na subamostragem (`reports/hdbscan_recife`); bom para isolar condições atípicas. | Grupos muito desiguais; Silhouette perto de zero; parte do ruído ({n(t.loc['HDBSCAN', 'ruido_pct'], 1)}%) são justamente as horas chuvosas, que interessam ao projeto. |
| **Mean Shift** | Não exige K: encontra sozinho o número de modas; cobre todas as horas; concorda com o K-Means e confirma os regimes. | O resultado depende muito do `bandwidth` (de 1 a 20 grupos na grade testada); o mais lento dos quatro; supõe núcleos de densidade bem definidos, o que a base não tem. |

## Abordagens mais relevantes para o trabalho

1. **K-Means (K = 5) como agrupamento principal do artigo e do dashboard.** Tem a melhor combinação de separação (maior Silhouette), cobertura total, grupos equilibrados e interpretáveis e, principalmente, a melhor separação das horas com chuva, sem usar a chuva no ajuste: os dois regimes úmidos concentram {n(t.loc['K-Means', 'chuva_2_grupos_mais_chuvosos_pct'], 0)}% da chuva.
2. **Mean Shift como confirmação independente.** Sem receber o número de grupos, chega a regimes muito parecidos (ARI {n(ari.loc['K-Means', 'Mean Shift'], 2)} com o K-Means). Isso mostra que os regimes não são um artefato do K escolhido.
3. **HDBSCAN como análise complementar de condições atípicas.** O ruído dele concentra horas chuvosas, uma leitura útil para a discussão, e o método é estável. Não serve como partição principal, porque deixa grandes blocos misturados.
4. **DBSCAN como referência**, superado pelo HDBSCAN no mesmo papel: com `eps` global, separa pior e marca mais horas como ruído.

## Arquivos para o artigo

- `tabela_comparativa.csv`: a tabela acima, com todas as métricas.
- `perfis_grupos.csv`: perfil meteorológico e chuva de cada grupo de cada método.
- `concordancia_ari.csv`: ARI entre os 4 métodos.
- `registros_clusterizados.csv`: o grupo de cada hora em cada método (`-1` = ruído).
- `figuras/`: PNG (300 dpi) e PDF.

Para reproduzir, na raiz do repositório: `python ml/experimento_comparacao_clustering.py`.
"""


if __name__ == "__main__":
    main()
