"""DIA 3 — Pipeline de transformacao da clusterizacao: StandardScaler + PCA (>= 95%).

E a mesma transformacao usada por K-Means, DBSCAN, HDBSCAN e Mean Shift: as 8 features de
clustering (sem chuva, sem vento) padronizadas e projetadas nos componentes que retem pelo
menos 95% da variancia. Este script salva o dataset transformado e a documentacao do PCA:

- dados/df_recife_pca.csv              (datetime_utc + PC1..PCn)
- reports/pca_recife/variancia.csv     (variancia por componente e acumulada)
- reports/pca_recife/cargas.csv        (peso de cada variavel em cada componente)
- reports/pca_recife/reproducibilidade.json

Rodar na raiz do repositorio:  python ml/pca_transformacao.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RAW_CSV
from features import features_kmeans_disponiveis, preparar_base, validar_sem_leakage

ROOT = Path(__file__).resolve().parents[1]
DATASET_PCA = ROOT / "dados" / "df_recife_pca.csv"
OUTPUT_DIR = ROOT / "reports" / "pca_recife"
PCA_VARIANCE = 0.95


def pipeline_pca() -> Pipeline:
    """StandardScaler + PCA com o menor numero de componentes que retem >= 95% da variancia."""
    return Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full"))])


def carregar_matriz() -> tuple[pd.DataFrame, list[str], np.ndarray, Pipeline]:
    """Base de Recife, features de clustering e matriz transformada (ajustada na base inteira)."""
    base = preparar_base(caminho=RAW_CSV, usar_open_meteo=False, filtrar_anos=False)
    features = features_kmeans_disponiveis(base)
    validar_sem_leakage(features, modo="clustering")
    pipe = pipeline_pca()
    X = pipe.fit_transform(base[features].to_numpy(dtype=float))
    return base, features, X, pipe


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base, features, X, pipe = carregar_matriz()
    pca = pipe.named_steps["pca"]
    nomes = [f"PC{i}" for i in range(1, pca.n_components_ + 1)]
    assert pca.explained_variance_ratio_.sum() >= PCA_VARIANCE

    transformado = pd.DataFrame(X, columns=nomes)
    transformado.insert(0, "datetime_utc", base["datetime_utc"].astype(str).to_numpy())
    transformado.to_csv(DATASET_PCA, index=False, float_format="%.6f")

    pd.DataFrame({
        "componente": nomes,
        "variancia_pct": pca.explained_variance_ratio_ * 100,
        "acumulada_pct": np.cumsum(pca.explained_variance_ratio_) * 100,
    }).to_csv(OUTPUT_DIR / "variancia.csv", index=False, float_format="%.4f")
    pd.DataFrame(pca.components_.T, index=features, columns=nomes).rename_axis("feature").to_csv(
        OUTPUT_DIR / "cargas.csv", float_format="%.4f")

    meta = {
        "dataset_entrada": str(RAW_CSV.relative_to(ROOT)).replace("\\", "/"),
        # Quebras de linha normalizadas: o Git no Windows (autocrlf) troca LF por CRLF.
        "sha256_csv": hashlib.sha256(RAW_CSV.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "registros": len(base),
        "features": features,
        "transformacao": "StandardScaler -> PCA(n_components=0.95, svd_solver='full')",
        "componentes": int(pca.n_components_),
        "variancia_retida_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 4),
        "dataset_saida": str(DATASET_PCA.relative_to(ROOT)).replace("\\", "/"),
        "usado_por": ["ml/experimento_kmeans.py", "Notebooks/dbscan_recife.ipynb", "ml/experimento_hdbscan_recife.py",
                      "ml/experimento_meanshift_recife.py", "ml/experimento_comparacao_clustering.py"],
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "comando_reproducao": "python ml/pca_transformacao.py",
    }
    (OUTPUT_DIR / "reproducibilidade.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PCA: {pca.n_components_} componentes, {meta['variancia_retida_pct']:.2f}% da variancia; "
          f"{len(base):,} registros salvos em {DATASET_PCA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
