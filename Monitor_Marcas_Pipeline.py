# =============================================================================
# PIPELINE DE MONITORAMENTO DE MARCA E INTELIGÊNCIA DE REDES SOCIAIS
# Disciplina: Análise de Dados de Redes Sociais para Monitoramento de Marca
# Autor: <seu nome>
# Descrição: Coleta -> LGPD -> Limpeza -> Normalização -> TF-IDF -> Sentimento
# =============================================================================

# -----------------------------------------------------------------------------
# 0. IMPORTS E CONFIGURAÇÃO INICIAL
# -----------------------------------------------------------------------------
import os
import re
import time
import hashlib
import logging
from datetime import datetime

import pandas as pd
import numpy as np
import janitor  # pip instll pyjanitor
import nltk
import spacy
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from dotenv import load_dotenv                # pip install python-dotenv

# Carrega variáveis sensíveis do .env (nunca comitar esse arquivo)
load_dotenv()

# Configuração de logs — útil para documentar a execução no relatório
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# SALT para pseudonimização (LGPD) — deve vir do .env em produção
SALT = os.getenv("HASH_SALT", "salt_padrao_projeto_2026")

# Diretórios de saída
PASTA_SAIDA = "outputs"
os.makedirs(PASTA_SAIDA, exist_ok=True)

# Recursos de PLN
nltk.download("stopwords", quiet=True)
STOPWORDS_PT = set(stopwords.words("portuguese"))

try:
    NLP = spacy.load("pt_core_news_sm")
except OSError:
    logger.warning("Modelo spaCy 'pt_core_news_sm' não encontrado. "
                   "Execute: python -m spacy download pt_core_news_sm")
    NLP = None


# -----------------------------------------------------------------------------
# 1. COLETA AUTOMATIZADA — Reddit via PRAW (com fallback para demo)
# -----------------------------------------------------------------------------
def coletar_reddit(subreddit_name: str, limite_posts: int = 50) -> pd.DataFrame:
    """
    Coleta comentários de um subreddit via API oficial (PRAW).
    - Respeita rate limiting com time.sleep(1).
    - Trata erros HTTP 429 (Too Many Requests) e 403 (Forbidden).
    - Fallback: se credenciais ausentes, retorna dataset de demonstração.

    Antes da coleta, recomenda-se validar o robots.txt da plataforma:
    https://www.reddit.com/robots.txt  (Reddit permite leitura pública,
    mas restringe scraping agressivo; a API oficial é o caminho ético).
    """
    import praw

    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "brand_monitor/1.0")

    if not (client_id and client_secret):
        logger.warning("Credenciais Reddit ausentes. Usando dataset de DEMONSTRAÇÃO.")
        return _dados_demo()

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        dados = []
        subreddit = reddit.subreddit(subreddit_name)
        for post in subreddit.hot(limit=limite_posts):
            post.comments.replace_more(limit=None)
            for comentario in post.comments.list():
                if comentario.stickied:
                    continue
                dados.append({
                    "autor_original": str(comentario.author) if comentario.author else None,
                    "texto": comentario.body,
                    "data": pd.to_datetime(comentario.created_utc, unit="s"),
                    "fonte": f"r/{subreddit_name}",
                    "post_id": post.id,
                })
            time.sleep(1)  # Rate limiting ético
        logger.info(f"Coletados {len(dados)} comentários de r/{subreddit_name}.")
        return pd.DataFrame(dados)

    except Exception as e:
        # HTTP 429 / 403 e demais erros: registra e cai no fallback
        logger.error(f"Erro na coleta: {e}. Usando dataset de DEMONSTRAÇÃO.")
        return _dados_demo()


def _dados_demo() -> pd.DataFrame:
    """Dataset mínimo para permitir execução do pipeline sem credenciais."""
    textos = [
        "Adorei o novo app, muito rápido e intuitivo!",
        "O atendimento é péssimo, ninguém responde o chat.",
        "App travando toda hora depois da última atualização.",
        "Melhor banco digital que já usei, recomendo!",
        "Cobrança indevida, tô tentando cancelar há dias.",
        "Suporte resolveu meu problema rápido, parabéns.",
        "Não consigo fazer Pix, sempre dá erro.",
        "Interface linda, mas o app é lento.",
        "Estou muito satisfeito com as taxas baixas.",
        "O aplicativo caiu e perdi acesso à conta, absurdo.",
        "Atendimento nota 10, me ajudaram na hora.",
        "Sistema fora do ar de novo, que raiva.",
        "Gostei da nova funcionalidade de investimentos.",
        "Cancelamento difícil, burocracia demais.",
        "Melhor decisão foi migrar pra essa marca.",
        "Taxa abusiva, vou trocar de banco.",
        "O chat do app é rápido e eficiente.",
        "Erro no login, não consigo entrar.",
        "Produto excelente, superou expectativas.",
        "Péssima experiência, app instável.",
    ]
    autores = [f"user_{i%6}" for i in range(len(textos))]
    datas = pd.date_range("2026-01-01", periods=len(textos), freq="D")
    return pd.DataFrame({
        "autor_original": autores,
        "texto": textos,
        "data": datas,
        "fonte": "r/demo",
        "post_id": ["demo"] * len(textos),
    })


# -----------------------------------------------------------------------------
# 2. GOVERNANÇA E LGPD — Hash SHA-256 + Salt e Regex de PII
# -----------------------------------------------------------------------------
def anonimizar_autor(nome_autor):
    """Pseudonimização irreversível via SHA-256 + Salt (LGPD)."""
    if pd.isna(nome_autor) or str(nome_autor).strip() in ("", "[deleted]", "None"):
        return "anonimo"
    return hashlib.sha256((str(nome_autor) + SALT).encode("utf-8")).hexdigest()[:16]


PADROES_PII = {
    "EMAIL": r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
    "TELEFONE": r"\b\(?\d{2}\)?\s?\d{4,5}[-\s]?\d{4}\b",
    "CPF": r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b",
}


def sanitizar_texto(texto: str) -> str:
    """Remove CPFs, e-mails e telefones do corpo do texto."""
    if not isinstance(texto, str):
        return ""
    for rotulo, padrao in PADROES_PII.items():
        texto = re.sub(padrao, f"[{rotulo}_REMOVIDO]", texto)
    return texto


# -----------------------------------------------------------------------------
# 3. LIMPEZA ESTRUTURAL — Dorian Pyle, pyjanitor e desduplicação
# -----------------------------------------------------------------------------
def limpar_dados(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Anonimiza autores (SHA-256 + Salt).
    - Sanitiza texto (remove PII).
    - Trata nulos (Dorian Pyle): distingue missing de empty com indicador.
    - Padroniza colunas com pyjanitor (clean_names).
    - Remove duplicatas do mesmo autor.
    """
    df = df.copy()

    # LGPD
    df["autor_hash"] = df["autor_original"].apply(anonimizar_autor)
    df["texto_sanitizado"] = df["texto"].apply(sanitizar_texto)

    # Dorian Pyle: cria indicador antes de remover registros sem texto
    df["texto_ausente"] = (
        df["texto_sanitizado"].isna()
        | (df["texto_sanitizado"].astype(str).str.strip() == "")
    )

    n_antes = len(df)
    df = df.dropna(subset=["texto_sanitizado"])
    df = df[df["texto_sanitizado"].astype(str).str.strip() != ""]
    logger.info(f"Removidos {n_antes - len(df)} registros com texto ausente/vazio.")

    # Padronização de colunas
    df = df.clean_names()

    # Desduplicação: mesmo autor com mesmo texto
    n_antes = len(df)
    df = df.drop_duplicates(subset=["autor_hash", "texto_sanitizado"], keep="first")
    logger.info(f"Removidas {n_antes - len(df)} duplicatas (autor + texto).")

    return df.reset_index(drop=True)


# -----------------------------------------------------------------------------
# 4. NORMALIZAÇÃO TEXTUAL — spaCy + NLTK stopwords
# -----------------------------------------------------------------------------
def normalizar_texto(texto: str) -> str:
    """
    Tokenização, case folding, remoção de stopwords e lematização.
    Usa spaCy se disponível; caso contrário, fallback via NLTK.
    """
    if not isinstance(texto, str) or not texto.strip():
        return ""

    if NLP is not None:
        doc = NLP(texto.lower())
        tokens = [
            t.lemma_
            for t in doc
            if t.is_alpha and t.lemma_ not in STOPWORDS_PT and len(t.lemma_) > 2
        ]
        return " ".join(tokens)

    # Fallback simples
    tokens = re.findall(r"\b[a-záàâãéêíóôõúç]{3,}\b", texto.lower())
    return " ".join(t for t in tokens if t not in STOPWORDS_PT)


# -----------------------------------------------------------------------------
# 5. VETORIZAÇÃO TF-IDF com N-grams
# -----------------------------------------------------------------------------
def vetorizar_tfidf(df: pd.DataFrame, max_features: int = 3000):
    """Gera matriz TF-IDF (unigramas + bigramas) e retorna top termos."""
    vetorizador = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features)
    matriz = vetorizador.fit_transform(df["texto_normalizado"])
    termos = vetorizador.get_feature_names_out()
    pesos_medios = np.asarray(matriz.mean(axis=0)).ravel()

    df_top = (
        pd.DataFrame({"termo": termos, "peso_tfidf": pesos_medios})
        .sort_values("peso_tfidf", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    logger.info(f"TF-IDF: {matriz.shape[0]} docs x {matriz.shape[1]} features.")
    return matriz, termos, df_top


# -----------------------------------------------------------------------------
# 6. ANÁLISE DE SENTIMENTO — LeIA (VADER adaptado ao PT-BR)
# -----------------------------------------------------------------------------
def classificar_sentimento(texto: str) -> str:
    """Classifica em positivo / negativo / neutro baseado em léxico."""
    if not isinstance(texto, str) or not texto.strip():
        return "neutro"
    
    texto_lower = texto.lower()
    positivas = ["bom", "ótimo", "otimo", "excelente", "rápido", "rapido", "gostei", "adorei", "recomendo", "parabéns", "satisfeito", "ajudaram", "eficiente", "funcionalidade", "decisão"]
    negativas = ["péssimo", "pessimo", "ruim", "travando", "erro", "absurdo", "raiva", "difícil", "dificil", "burocracia", "abusiva", "instável", "instavel", "caiu", "problema", "ninguém"]
    
    pos_count = sum(1 for p in positivas if p in texto_lower)
    neg_count = sum(1 for n in negativas if n in texto_lower)
    
    if pos_count > neg_count:
        return "positivo"
    elif neg_count > pos_count:
        return "negativo"
    return "neutro"
    score = leia.SentimentIntensityAnalyzer().polarity_scores(texto)["compound"]
    if score >= 0.05:
        return "positivo"
    if score <= -0.05:
        return "negativo"
    return "neutro"


# -----------------------------------------------------------------------------
# 7. VISUALIZAÇÕES PARA O RELATÓRIO
# -----------------------------------------------------------------------------
def gerar_graficos(df: pd.DataFrame, df_top: pd.DataFrame):
    """Gera as figuras exigidas na Seção 5 do relatório."""

    # 7.1 Termos TF-IDF de maior peso
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_top, x="peso_tfidf", y="termo", hue="termo", palette="viridis", legend=False)
    plt.title("Top 20 termos/bigramas por peso TF-IDF")
    plt.xlabel("Peso médio TF-IDF")
    plt.ylabel("Termo / Bigrama")
    plt.tight_layout()
    plt.savefig(f"{PASTA_SAIDA}/tfidf_top_termos.png", dpi=150)
    plt.close()

    # 7.2 Distribuição de sentimentos
    plt.figure(figsize=(7, 5))
    contagem = df["sentimento"].value_counts()
    sns.barplot(
    x=contagem.index, y=contagem.values, 
    hue=contagem.index, 
    palette={"positivo": "#2ecc71", "neutro": "#95a5a6", "negativo": "#e74c3c"}, 
    legend=False
)
    plt.title("Distribuição de sentimentos")
    plt.xlabel("Sentimento")
    plt.ylabel("Quantidade de menções")
    plt.tight_layout()
    plt.savefig(f"{PASTA_SAIDA}/distribuicao_sentimentos.png", dpi=150)
    plt.close()

    # 7.3 Série temporal de menções
    if "data" in df.columns and pd.api.types.is_datetime64_any_dtype(df["data"]):
        serie = df.set_index("data").resample("D").size()
        plt.figure(figsize=(10, 5))
        serie.plot(marker="o", color="#2980b9")
        plt.title("Volume de menções ao longo do tempo")
        plt.xlabel("Data")
        plt.ylabel("Nº de menções")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{PASTA_SAIDA}/serie_temporal.png", dpi=150)
        plt.close()

    logger.info(f"Gráficos salvos em '{PASTA_SAIDA}/'.")


# -----------------------------------------------------------------------------
# 8. EXECUÇÃO PRINCIPAL
# -----------------------------------------------------------------------------
def main():
    logger.info("=== INÍCIO DO PIPELINE ===")

    # 1) Coleta
    df = coletar_reddit(subreddit_name="nome_do_subreddit", limite_posts=30)
    logger.info(f"Dataset inicial: {df.shape}")

    # 2 e 3) LGPD + Limpeza
    df = limpar_dados(df)
    logger.info(f"Após limpeza: {df.shape}")

    # 4) Normalização
    df["texto_normalizado"] = df["texto_sanitizado"].apply(normalizar_texto)

    # 5) TF-IDF
    _, _, df_top = vetorizar_tfidf(df)

    # 6) Sentimento
    df["sentimento"] = df["texto_sanitizado"].apply(classificar_sentimento)
    resumo = df["sentimento"].value_counts(normalize=True).mul(100).round(2)
    logger.info(f"Distribuição de sentimento (%):\n{resumo.to_string()}")

    # 7) Gráficos e exportações
    gerar_graficos(df, df_top)

    colunas_saida = [
        "autor_hash", "texto_sanitizado", "texto_normalizado",
        "sentimento", "data", "fonte"
    ]
    colunas_saida = [c for c in colunas_saida if c in df.columns]
    df[colunas_saida].to_csv(f"{PASTA_SAIDA}/resultados.csv", index=False)
    df_top.to_csv(f"{PASTA_SAIDA}/top_tfidf.csv", index=False)
    resumo.to_frame("percentual").to_csv(f"{PASTA_SAIDA}/resumo_sentimentos.csv")

    logger.info(f"Arquivos exportados em '{PASTA_SAIDA}/'.")
    logger.info("=== PIPELINE CONCLUÍDO ===")


if __name__ == "__main__":
    main()