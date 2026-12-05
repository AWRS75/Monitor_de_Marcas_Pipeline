# =============================================================================
# PIPELINE DE MONITORAMENTO DE MARCA - FONTE: YOUTUBE DATA API V3
# =============================================================================
import os
import re
import time
import hashlib
import logging
import urllib.robotparser

import pandas as pd
import numpy as np
import janitor
import nltk
import spacy
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SALT = os.getenv("HASH_SALT", "salt_academico_2026")
PASTA_SAIDA = "outputs"
os.makedirs(PASTA_SAIDA, exist_ok=True)

nltk.download("stopwords", quiet=True)
STOPWORDS_PT = set(stopwords.words("portuguese"))

try:
    NLP = spacy.load("pt_core_news_sm")
except OSError:
    NLP = None


# =============================================================================
# ETAPA 2: COLETA AUTOMATIZADA (YOUTUBE)
# =============================================================================
def verificar_robots_txt(url_base="https://www.youtube.com"):
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{url_base}/robots.txt")
    try:
        rp.read()
        logger.info(f"[ROBOTS.TXT] Permitido: {rp.can_fetch('*', url_base)}")
    except Exception as e:
        logger.warning(f"[ROBOTS.TXT] Não foi possível verificar: {e}")


def coletar_youtube(termo_busca: str, max_videos: int = 5, max_coments: int = 50) -> pd.DataFrame:
    verificar_robots_txt()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        logger.error("Chave YOUTUBE_API_KEY ausente no .env. Usando dados demo.")
        return _dados_demo()

    # cache_discovery=False remove o aviso do oauth2client
    youtube = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
    registros = []

    try:
        search_response = youtube.search().list(
            q=termo_busca,
            part="id,snippet",
            maxResults=max_videos,
            type="video",
            relevanceLanguage="pt"
        ).execute()

        itens = search_response.get("items", [])
        logger.info(f"Vídeos retornados na busca: {len(itens)}")

        for item in itens:
            id_info = item.get("id", {})
            vid = id_info.get("videoId") if isinstance(id_info, dict) else None
            if not vid:
                logger.warning(f"Item sem videoId ignorado: {id_info}")
                continue

            try:
                coments = youtube.commentThreads().list(
                    part="snippet",
                    videoId=vid,
                    maxResults=max_coments,
                    textFormat="plainText"
                ).execute()

                for c in coments.get("items", []):
                    snippet = c.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                    registros.append({
                        "autor_original": snippet.get("authorDisplayName", "Anônimo"),
                        "texto": snippet.get("textDisplay", ""),
                        "data": pd.to_datetime(snippet.get("publishedAt"), errors="coerce"),
                        "fonte": f"YouTube/{vid}",
                        "score": snippet.get("likeCount", 0),
                        "num_comentarios": c.get("snippet", {}).get("totalReplyCount", 0)
                    })

                time.sleep(1)  # Rate limiting

            except HttpError as e:
                if e.resp.status == 403:
                    logger.warning(f"[HTTP 403] Comentários desativados ou acesso negado no vídeo {vid}.")
                elif e.resp.status == 429:
                    logger.error("[HTTP 429] Limite de requisições atingido. Aguardando 60s...")
                    time.sleep(60)
                else:
                    logger.error(f"[HTTP {e.resp.status}] Erro no vídeo {vid}: {e}")

        logger.info(f"Total de comentários coletados no YouTube: {len(registros)}")
        return pd.DataFrame(registros)

    except HttpError as e:
        logger.error(f"Erro HTTP na busca da API ({e.resp.status}): {e}")
        return _dados_demo()
    except Exception as e:
        logger.error(f"Erro inesperado na API: {e}")
        return _dados_demo()


def _dados_demo():
    logger.warning("Usando dataset de demonstração (fallback).")
    textos = [
        "Adorei o app!",
        "Atendimento péssimo.",
        "App travando.",
        "Melhor banco!",
        "Cobrança indevida."
    ]
    return pd.DataFrame({
        "autor_original": [f"user_{i}" for i in range(5)],
        "texto": textos,
        "data": pd.date_range("2026-01-01", periods=5),
        "fonte": "demo",
        "score": 10,
        "num_comentarios": 0
    })


# =============================================================================
# ETAPA 3 E 4: LGPD E LIMPEZA (DORIAN PYLE + PYJANITOR)
# =============================================================================
def anonimizar(n):
    return hashlib.sha256((str(n) + SALT).encode("utf-8")).hexdigest()[:16] if pd.notna(n) and str(n).strip() else "anonimo"


def sanitizar(t):
    if not isinstance(t, str):
        return ""
    padroes = {
        "EMAIL": r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        "TELEFONE": r"\b\(?\d{2}\)?\s?\d{4,5}[-\s]?\d{4}\b",
        "CPF": r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"
    }
    for rotulo, padrao in padroes.items():
        t = re.sub(padrao, f"[{rotulo}_REMOVIDO]", t)
    return t


def limpar_dados(df):
    df = df.copy()
    df["autor_hash"] = df["autor_original"].apply(anonimizar)
    df = df.drop(columns=["autor_original"])  # Remove PII original (LGPD)

    df["texto_sanitizado"] = df["texto"].apply(sanitizar)
    # Diferenciação Dorian Pyle: empty ("") -> missing (NaN) no texto primário
    df["texto_sanitizado"] = df["texto_sanitizado"].replace(r"^\s*$", np.nan, regex=True)
    df["texto_ausente"] = df["texto_sanitizado"].isna()
    df = df.dropna(subset=["texto_sanitizado"])

    df = df.clean_names()  # pyjanitor -> snake_case

    for col in df.columns:
        if df[col].isna().any():
            df[f"{col}_na"] = df[col].isna().astype(int)
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())

    df = df.drop_duplicates(subset=["autor_hash", "texto_sanitizado"], keep="first")
    return df.reset_index(drop=True)


# =============================================================================
# ETAPA 5: PLN E TF-IDF
# =============================================================================
def normalizar(t):
    if not isinstance(t, str) or not t.strip():
        return ""
    if NLP:
        doc = NLP(t.lower())
        return " ".join(
            tok.lemma_ for tok in doc
            if tok.is_alpha and tok.lemma_ not in STOPWORDS_PT and len(tok.lemma_) > 2
        )
    return " ".join(
        tok for tok in re.findall(r"\b[a-záàâãéêíóôõúç]{3,}\b", t.lower())
        if tok not in STOPWORDS_PT
    )


def vetorizar(df):
    textos_validos = df["texto_normalizado"].fillna("").astype(str)
    textos_validos = textos_validos[textos_validos.str.strip() != ""]

    if textos_validos.empty:
        return None, pd.DataFrame(columns=["termo", "peso_tfidf"])

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    matriz = vec.fit_transform(textos_validos)
    pesos = np.asarray(matriz.mean(axis=0)).ravel()
    df_top = (
        pd.DataFrame({"termo": vec.get_feature_names_out(), "peso_tfidf": pesos})
        .sort_values("peso_tfidf", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    return matriz, df_top


# =============================================================================
# ETAPA 6: SENTIMENTO E GRÁFICOS
# =============================================================================
def sentimento(t):
    if not isinstance(t, str) or not t.strip():
        return "neutro"
    t = t.lower()
    pos = ["bom", "ótimo", "excelente", "rápido", "gostei", "adorei", "recomendo", "parabéns", "satisfeito", "eficiente", "melhor"]
    neg = ["péssimo", "ruim", "travando", "erro", "absurdo", "raiva", "difícil", "burocracia", "abusiva", "instável", "caiu", "problema", "indevida"]
    p = sum(1 for w in pos if w in t)
    n = sum(1 for w in neg if w in t)
    return "positivo" if p > n else ("negativo" if n > p else "neutro")


def gerar_graficos(df, df_top):
    # 1. Top 20 termos TF-IDF
    if not df_top.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df_top, x="peso_tfidf", y="termo", hue="termo", palette="viridis", legend=False)
        plt.title("Top 20 termos TF-IDF - YouTube")
        plt.tight_layout()
        plt.savefig(f"{PASTA_SAIDA}/tfidf_top_termos.png", dpi=150)
        plt.close()

    # 2. Distribuição de Sentimentos
    contagem = df["sentimento"].value_counts()
    plt.figure(figsize=(7, 5))
    sns.barplot(x=contagem.index, y=contagem.values, hue=contagem.index, palette="viridis", legend=False)
    plt.title("Distribuição de Sentimentos")
    plt.ylabel("Quantidade de Comentários")
    plt.tight_layout()
    plt.savefig(f"{PASTA_SAIDA}/distribuicao_sentimentos.png", dpi=150)
    plt.close()

    # 3. Surtos de Menções por Data
    if "data" in df.columns and df["data"].notna().any():
        surtos = pd.to_datetime(df["data"]).dt.date.value_counts().sort_index()
        plt.figure(figsize=(10, 4))
        surtos.plot(kind="line", marker="o", color="#820AD1")
        plt.title("Evolução Diária de Menções (Surtos)")
        plt.xlabel("Data")
        plt.ylabel("Volume de Comentários")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"{PASTA_SAIDA}/surtos_mencoes.png", dpi=150)
        plt.close()


def main():
    logger.info("=== INÍCIO (YOUTUBE) ===")
    df = coletar_youtube("Nubank", max_videos=5, max_coments=50)
    if df.empty:
        df = _dados_demo()

    df = limpar_dados(df)
    df["texto_normalizado"] = df["texto_sanitizado"].apply(normalizar)
    _, df_top = vetorizar(df)
    df["sentimento"] = df["texto_sanitizado"].apply(sentimento)

    gerar_graficos(df, df_top)
    df.to_csv(f"{PASTA_SAIDA}/resultados.csv", index=False)
    df_top.to_csv(f"{PASTA_SAIDA}/top_tfidf.csv", index=False)
    logger.info(f"=== CONCLUÍDO | {len(df)} registros salvos em '{PASTA_SAIDA}/' ===")


if __name__ == "__main__":
    main()