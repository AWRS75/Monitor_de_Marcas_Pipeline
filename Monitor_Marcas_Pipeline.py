# =============================================================================
# PIPELINE END-TO-END DE MONITORAMENTO DE MARCA + DASHBOARDS AUTOMATIZADOS
# Fonte: YouTube Data API v3 | Conformidade: LGPD | PLN: spaCy/NLTK + TF-IDF
# =============================================================================
import os
import re
import time
import json
import zipfile
import hashlib
import logging
import urllib.robotparser
from datetime import datetime

import pandas as pd
import numpy as np
import janitor
import nltk
import spacy
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# =============================================================================
# CONFIGURAÇÕES INICIAIS
# =============================================================================
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MARCA = "Nubank"
ALUNO = "Alexandre Wilfred (AWRS75)"
SALT = os.getenv("HASH_SALT", "salt_academico_2026")
PASTA_SAIDA = "outputs"
os.makedirs(PASTA_SAIDA, exist_ok=True)

nltk.download("stopwords", quiet=True)
nltk.download("rslp", quiet=True)
STOPWORDS_PT = set(stopwords.words("portuguese")) | {
    "pra", "pro", "tá", "né", "vcs", "vc", "aqui", "ainda", "sobre",
    "vai", "vou", "ter", "fazer", "ser", "por", "para", "com", "que",
    "uma", "uns", "umas", "dos", "das", "nos", "nas", "pelo", "pela"
}
STEMMER_PT = RSLPStemmer()

try:
    NLP = spacy.load("pt_core_news_sm")
    METODO_PLN = "spaCy (Lemmatization)"
except OSError:
    NLP = None
    METODO_PLN = "NLTK (RSLPStemmer)"


# =============================================================================
# ETAPA 2: COLETA AUTOMATIZADA E ETIQUETA DE RASPAGEM (YOUTUBE API V3)
# =============================================================================
def verificar_robots_txt(url_base: str = "https://www.youtube.com") -> bool:
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{url_base}/robots.txt")
    try:
        rp.read()
        permitido = rp.can_fetch("*", url_base)
        logger.info(f"[ROBOTS.TXT] Permitido: {permitido}")
        return permitido
    except Exception as e:
        logger.warning(f"[ROBOTS.TXT] Não foi possível verificar: {e}")
        return True


def coletar_youtube(termo_busca: str, max_videos: int = 8, max_coments: int = 50) -> pd.DataFrame:
    verificar_robots_txt()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        logger.error("Chave YOUTUBE_API_KEY ausente no .env. Usando dataset de demonstração.")
        return _dados_demo()

    youtube = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
    registros = []

    try:
        search_response = youtube.search().list(
            q=termo_busca,
            part="id,snippet",
            maxResults=max_videos,
            type="video",
            relevanceLanguage="pt",
            order="relevance"
        ).execute()

        itens = search_response.get("items", [])
        logger.info(f"Vídeos encontrados para '{termo_busca}': {len(itens)}")

        for item in itens:
            id_info = item.get("id", {})
            vid = id_info.get("videoId") if isinstance(id_info, dict) else None
            titulo_video = item.get("snippet", {}).get("title", "Sem título")
            if not vid:
                continue

            try:
                coments = youtube.commentThreads().list(
                    part="snippet",
                    videoId=vid,
                    maxResults=max_coments,
                    textFormat="plainText",
                    order="relevance"
                ).execute()

                for c in coments.get("items", []):
                    snippet = c.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                    registros.append({
                        "Autor Original": snippet.get("authorDisplayName", "Anônimo"),
                        "Texto": snippet.get("textDisplay", ""),
                        "Data": pd.to_datetime(snippet.get("publishedAt"), errors="coerce"),
                        "Fonte": f"YouTube/{vid}",
                        "Video Titulo": titulo_video,
                        "Score": snippet.get("likeCount", 0),
                        "Num Comentarios": c.get("snippet", {}).get("totalReplyCount", 0)
                    })

                time.sleep(1.0)  # Rate Limiting ético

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
        logger.error(f"Erro HTTP na busca ({e.resp.status}): {e}")
        return _dados_demo()
    except Exception as e:
        logger.error(f"Erro inesperado na API: {e}")
        return _dados_demo()


def _dados_demo() -> pd.DataFrame:
    logger.warning("Ativando dataset de demonstração (fallback).")
    dados = [
        ("user_1", "Adorei a caixinha do Nubank, rendimento ótimo e app muito fácil!", "2026-11-28", 45, 4),
        ("user_2", "Atendimento péssimo no chat, minha conta bloqueada sem motivo. CPF 123.456.789-00", "2026-11-29", 82, 19),
        ("user_3", "App fora do ar e travando na hora do pix! Contato: teste@email.com", "2026-11-30", 120, 31),
        ("user_3", "App fora do ar e travando na hora do pix! Contato: teste@email.com", "2026-11-30", 120, 31),
        ("user_4", "Não gostei do limite do cartão, nunca aumenta mesmo pagando em dia.", "2026-11-30", 64, 12),
        ("user_5", "Melhor banco digital que já usei, recomendo demais o cartão ultravioleta.", "2026-12-01", 39, 5),
        ("user_6", "   ", "2026-12-01", np.nan, 0),
        ("user_7", "Qual o rendimento do CDI hoje nas caixinhas? Alguém sabe? (11) 98765-4321", "2026-12-02", 12, 3),
        ("user_8", "Cobrança indevida na fatura e suporte lento para resolver o problema.", "2026-12-02", 55, 9),
    ]
    return pd.DataFrame(
        dados,
        columns=["Autor Original", "Texto", "Data", "Score", "Num Comentarios"]
    ).assign(
        Data=lambda d: pd.to_datetime(d["Data"]),
        Fonte="demo/YouTube",
        **{"Video Titulo": "Análise Nubank 2026"}
    )


# =============================================================================
# ETAPA 3 E 4: GOVERNANÇA LGPD, DORIAN PYLE E PYJANITOR
# =============================================================================
def anonimizar(nome) -> str:
    if pd.isna(nome) or not str(nome).strip():
        return "anonimo"
    return hashlib.sha256((str(nome) + SALT).encode("utf-8")).hexdigest()[:16]


def sanitizar_pii(texto: str) -> tuple[str, int]:
    if not isinstance(texto, str):
        return "", 0
    padroes = {
        "EMAIL": r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        "TELEFONE": r"\b\(?\d{2}\)?\s?9?\d{4}[-\s]?\d{4}\b",
        "CPF": r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"
    }
    total_mascarado = 0
    for rotulo, padrao in padroes.items():
        texto, n = re.subn(padrao, f"[{rotulo}_REMOVIDO]", texto)
        total_mascarado += n
    return texto, total_mascarado


def limpar_dados(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    metricas = {"total_bruto": len(df)}

    df = df.clean_names()  # pyjanitor -> snake_case

    # LGPD: Hash SHA-256 + Salt e Regex PII
    df["autor_hash"] = df["autor_original"].apply(anonimizar)
    df = df.drop(columns=["autor_original"])

    resultados_pii = df["texto"].apply(sanitizar_pii)
    df["texto_sanitizado"] = resultados_pii.apply(lambda x: x[0])
    metricas["pii_mascarados"] = int(resultados_pii.apply(lambda x: x[1]).sum())
    df = df.drop(columns=["texto"])

    # Dorian Pyle: Empty -> Missing
    df["texto_sanitizado"] = df["texto_sanitizado"].replace(r"^\s*$", np.nan, regex=True)
    antes_nulos = len(df)
    df = df.dropna(subset=["texto_sanitizado"]).copy()
    metricas["removidos_nulos_vazios"] = antes_nulos - len(df)

    for col in ["score", "num_comentarios"]:
        if col in df.columns:
            df[f"{col}_na"] = df[col].isna().astype(int)
            mediana = df[col].median() if not df[col].isna().all() else 0
            df[col] = df[col].fillna(mediana)

    antes_dup = len(df)
    df = df.drop_duplicates(subset=["autor_hash", "texto_sanitizado"], keep="first").reset_index(drop=True)
    metricas["removidos_duplicatas"] = antes_dup - len(df)
    metricas["total_final"] = len(df)

    return df, metricas


# =============================================================================
# ETAPA 5: NORMALIZAÇÃO TEXTUAL (PLN) E MATRIZ TF-IDF
# =============================================================================
def normalizar(texto: str) -> str:
    if not isinstance(texto, str) or not texto.strip():
        return ""
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\S+", " ", texto)
    texto = re.sub(r"\[.*?_removido\]", " ", texto)

    if NLP:
        doc = NLP(texto)
        tokens = []
        for tok in doc:
            if not tok.is_alpha or tok.is_stop:
                continue
            orig = tok.text.lower()
            if orig in STOPWORDS_PT or len(orig) <= 2:
                continue
            # Filtra lemas compostos gerados pelo spaCy PT (ex.: "de o", "em o")
            for parte in tok.lemma_.lower().split():
                if parte.isalpha() and len(parte) > 2 and parte not in STOPWORDS_PT:
                    tokens.append(parte)
    else:
        palavras = re.findall(r"\b[a-záàâãéêíóôõúç]{3,}\b", texto)
        tokens = [STEMMER_PT.stem(p) for p in palavras if p not in STOPWORDS_PT]

    return " ".join(tokens)


def vetorizar(df: pd.DataFrame) -> tuple:
    textos_validos = df["texto_normalizado"].fillna("").astype(str)
    textos_validos = textos_validos[textos_validos.str.strip() != ""]

    if textos_validos.empty:
        return None, pd.DataFrame(columns=["termo", "peso_tfidf", "tipo"])

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=1)
    matriz = vec.fit_transform(textos_validos)
    pesos = np.asarray(matriz.mean(axis=0)).ravel()

    df_top = (
        pd.DataFrame({"termo": vec.get_feature_names_out(), "peso_tfidf": pesos})
        .sort_values("peso_tfidf", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    df_top["tipo"] = df_top["termo"].apply(lambda x: "Bigrama" if " " in x else "Unigrama")
    return matriz, df_top


# =============================================================================
# ETAPA 6: SENTIMENTO COM NEGAÇÃO, DETECÇÃO DE SURTOS E RECOMENDAÇÕES
# =============================================================================
LEXICO_POS = {
    "bom", "boa", "ótimo", "ótima", "excelente", "rápido", "rápida", "gostei", "adorei",
    "recomendo", "parabéns", "satisfeito", "eficiente", "melhor", "fácil", "top", "amo",
    "maravilhoso", "perfeito", "rendimento", "prático", "seguro", "ajuda", "resolveu"
}
LEXICO_NEG = {
    "péssimo", "péssima", "ruim", "travando", "erro", "absurdo", "raiva", "difícil",
    "burocracia", "abusiva", "instável", "caiu", "problema", "indevida", "bloqueada",
    "bloqueado", "lento", "demora", "demorou", "fora", "golpe", "lixo", "horrível",
    "cancelar", "vergonha", "falha", "pior", "reclame", "juros", "negado"
}
NEGACOES = {"não", "nao", "nunca", "nem", "jamais", "nada"}


def analisar_sentimento(texto: str) -> tuple[str, float]:
    if not isinstance(texto, str) or not texto.strip():
        return "neutro", 0.0

    palavras = re.findall(r"\b[a-záàâãéêíóôõúç]+\b", texto.lower())
    score = 0
    for i, w in enumerate(palavras):
        janela_anterior = set(palavras[max(0, i - 2):i])
        tem_negacao = bool(janela_anterior & NEGACOES)

        if w in LEXICO_POS:
            score += -1 if tem_negacao else 1
        elif w in LEXICO_NEG:
            score += 1 if tem_negacao else -1

    polaridade = round(max(-1.0, min(1.0, score / 3.0)), 2)
    if score > 0:
        return "positivo", polaridade
    elif score < 0:
        return "negativo", polaridade
    return "neutro", 0.0


def detectar_surtos(df: pd.DataFrame) -> pd.DataFrame:
    if "data" not in df.columns or df["data"].isna().all():
        return pd.DataFrame(columns=["dia", "volume", "limiar", "surto"])

    surtos = (
        pd.to_datetime(df["data"], errors="coerce")
        .dropna()
        .dt.date.value_counts()
        .sort_index()
        .rename_axis("dia")
        .reset_index(name="volume")
    )
    media = surtos["volume"].mean()
    desvio = surtos["volume"].std() if len(surtos) > 1 else 0.0
    limiar = round(media + 1.5 * (0.0 if pd.isna(desvio) else desvio), 2)
    surtos["limiar"] = limiar
    surtos["surto"] = surtos["volume"] > limiar
    return surtos


def gerar_recomendacoes(df: pd.DataFrame, df_top: pd.DataFrame, df_surtos: pd.DataFrame) -> list[str]:
    taxa_neg = (df["sentimento"] == "negativo").mean() * 100
    top_termos = ", ".join(df_top["termo"].head(3).tolist()) if not df_top.empty else "principais termos"
    qtd_surtos = int(df_surtos["surto"].sum()) if not df_surtos.empty else 0

    return [
        f"Priorizar planos de ação sobre os tópicos de maior peso semântico ({top_termos}), alinhando produto e comunicação aos pontos de maior recorrência espontânea.",
        f"Atuar na redução da taxa de negatividade atual ({taxa_neg:.1f}%) revisando fluxos críticos de atendimento e transparência operacional nos comentários de maior engajamento negativo.",
        f"Implementar alerta automatizado de crise baseado no limiar estatístico de surtos ({qtd_surtos} pico(s) detectado(s) no período), permitindo resposta rápida em canais públicos."
    ]


# =============================================================================
# SCRIPT JS DE DOWNLOAD AUTOMÁTICO (SEM PRECISAR ATUALIZAR A PÁGINA)
# =============================================================================
JS_DOWNLOAD_AUTO = """
<script>
async function baixarArquivo(url, nomeArquivo, botao) {
    const htmlOriginal = botao.innerHTML;
    botao.disabled = true;
    botao.innerHTML = 'Baixando...';
    try {
        const resp = await fetch(url + '?t=' + Date.now(), { cache: 'no-store' });
        if (!resp.ok) throw new Error('Arquivo não encontrado (' + resp.status + ')');
        const blob = await resp.blob();
        const blobUrl = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.style.display = 'none';
        a.href = blobUrl;
        a.download = nomeArquivo;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(blobUrl), 3000);
    } catch (err) {
        alert('Erro ao baixar ' + nomeArquivo + ': ' + err.message);
    } finally {
        setTimeout(() => {
            botao.disabled = false;
            botao.innerHTML = htmlOriginal;
        }, 400);
    }
}
</script>
"""


# =============================================================================
# VISUALIZAÇÕES ESTÁTICAS, PACOTE ZIP E DASHBOARDS AUTOMATIZADOS
# =============================================================================
def gerar_graficos_estaticos(df: pd.DataFrame, df_top: pd.DataFrame, df_surtos: pd.DataFrame):
    sns.set_theme(style="whitegrid")

    if not df_top.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df_top.head(15), x="peso_tfidf", y="termo", hue="tipo", palette={"Unigrama": "#820AD1", "Bigrama": "#00BFA5"})
        plt.title(f"Top 15 Termos e Bigramas (TF-IDF) - {MARCA}")
        plt.xlabel("Peso Médio TF-IDF")
        plt.ylabel("Termo / N-gram")
        plt.tight_layout()
        plt.savefig(f"{PASTA_SAIDA}/tfidf_top_termos.png", dpi=150)
        plt.close()

    ordem = ["positivo", "neutro", "negativo"]
    contagem = df["sentimento"].value_counts().reindex(ordem, fill_value=0)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=contagem.index, y=contagem.values, hue=contagem.index, palette={"positivo": "#2E7D32", "neutro": "#78909C", "negativo": "#C62828"}, legend=False)
    plt.title(f"Distribuição de Sentimentos - {MARCA}")
    plt.ylabel("Quantidade de Comentários")
    plt.tight_layout()
    plt.savefig(f"{PASTA_SAIDA}/distribuicao_sentimentos.png", dpi=150)
    plt.close()

    if not df_surtos.empty:
        plt.figure(figsize=(10, 4))
        plt.plot(df_surtos["dia"].astype(str), df_surtos["volume"], marker="o", color="#820AD1", linewidth=2, label="Menções/dia")
        plt.axhline(df_surtos["limiar"].iloc[0], color="#C62828", linestyle="--", label=f"Limiar de Surto ({df_surtos['limiar'].iloc[0]})")
        plt.title(f"Evolução Diária de Menções e Detecção de Surtos - {MARCA}")
        plt.xticks(rotation=45)
        plt.ylabel("Volume de Comentários")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{PASTA_SAIDA}/surtos_mencoes.png", dpi=150)
        plt.close()


def gerar_pacote_zip():
    """Compacta todos os relatórios e gráficos em um único ZIP para download em 1 clique."""
    arquivos = [
        "resultados_lgpd.csv",
        "top_tfidf.csv",
        "resumo_executivo.txt",
        "tfidf_top_termos.png",
        "distribuicao_sentimentos.png",
        "surtos_mencoes.png"
    ]
    caminho_zip = f"{PASTA_SAIDA}/pacote_completo_relatorios.zip"
    with zipfile.ZipFile(caminho_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for arq in arquivos:
            caminho = os.path.join(PASTA_SAIDA, arq)
            if os.path.exists(caminho):
                zf.write(caminho, arcname=arq)
    logger.info(f"Pacote ZIP salvo em: {caminho_zip}")


def gerar_index_principal(kpis: dict):
    """Gera automaticamente o index.html completo com KPIs reais e downloads sem refresh."""
    ts = int(time.time())
    html_index = f"""<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard - Monitoramento de Marca ({MARCA})</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {{ background-color: #f4f6f9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }}
        .navbar {{ background-color: #820AD1; }}
        .card {{ border: none; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.08); transition: transform 0.25s; }}
        .card:hover {{ transform: translateY(-4px); }}
        .card-header {{ background-color: white; border-bottom: 2px solid #820AD1; font-weight: bold; color: #333; border-radius: 10px 10px 0 0 !important; }}
        .img-fluid {{ border-radius: 6px; }}
        .btn-download {{ background-color: #820AD1; color: white; border: none; border-radius: 20px; padding: 9px 18px; font-weight: 600; }}
        .btn-download:hover {{ background-color: #6200a3; color: white; }}
        .btn-zip {{ background-color: #198754; color: white; border: none; border-radius: 20px; padding: 9px 20px; font-weight: 600; }}
        .btn-zip:hover {{ background-color: #146c43; color: white; }}
        .btn-plotly {{ background-color: #161B22; color: #00D4AA; border: 1px solid #00D4AA; border-radius: 20px; padding: 8px 18px; font-weight: 600; text-decoration: none; }}
        .btn-plotly:hover {{ background-color: #00D4AA; color: #161B22; }}
    </style>
</head>
<body>
    <nav class="navbar navbar-dark mb-4">
        <div class="container-fluid px-4">
            <span class="navbar-brand mb-0 h1"><i class="bi bi-graph-up-arrow"></i> Dashboard de BI - Monitoramento de Marca ({MARCA})</span>
            <div class="d-flex align-items-center gap-3">
                <a href="outputs/dashboard_inteligente.html" target="_blank" class="btn btn-plotly btn-sm">
                    <i class="bi bi-stars"></i> Abrir Dashboard Interativo (Plotly)
                </a>
                <span class="navbar-text text-white">Aluno: {ALUNO}</span>
            </div>
        </div>
    </nav>

    <div class="container">
        <div class="row mb-4 text-center g-3">
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-primary text-uppercase">Total Analisado</h6>
                    <h2 class="fw-bold">{kpis['total']}</h2>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-success text-uppercase">Positivo</h6>
                    <h2 class="fw-bold text-success">{kpis['pos_pct']:.1f}%</h2>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-danger text-uppercase">Negativo</h6>
                    <h2 class="fw-bold text-danger">{kpis['neg_pct']:.1f}%</h2>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3">
                    <h6 class="text-secondary text-uppercase">Neutro</h6>
                    <h2 class="fw-bold text-secondary">{kpis['neu_pct']:.1f}%</h2>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-6 mb-4">
                <div class="card h-100">
                    <div class="card-header"><i class="bi bi-bar-chart-line"></i> Termos de Maior Peso (TF-IDF)</div>
                    <div class="card-body text-center">
                        <img src="outputs/tfidf_top_termos.png?t={ts}" class="img-fluid" alt="Gráfico TF-IDF">
                    </div>
                </div>
            </div>

            <div class="col-md-6 mb-4">
                <div class="card h-100">
                    <div class="card-header"><i class="bi bi-pie-chart"></i> Distribuição de Sentimentos</div>
                    <div class="card-body text-center">
                        <img src="outputs/distribuicao_sentimentos.png?t={ts}" class="img-fluid" alt="Gráfico de Sentimentos">
                    </div>
                </div>
            </div>

            <div class="col-md-12 mb-4">
                <div class="card">
                    <div class="card-header"><i class="bi bi-activity"></i> Surtos de Menções ao Longo do Tempo</div>
                    <div class="card-body text-center">
                        <img src="outputs/surtos_mencoes.png?t={ts}" class="img-fluid w-75" alt="Gráfico Surtos de Menções">
                    </div>
                </div>
            </div>
        </div>

        <div class="row mt-2 mb-5">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header"><i class="bi bi-download"></i> Downloads Automáticos (Clique em quantos quiser sem atualizar)</div>
                    <div class="card-body d-flex justify-content-center gap-2 flex-wrap">
                        <button type="button" class="btn btn-zip m-1" onclick="baixarArquivo('outputs/pacote_completo_relatorios.zip', 'pacote_completo_relatorios.zip', this)">
                            <i class="bi bi-file-earmark-zip"></i> Baixar Tudo (.ZIP)
                        </button>
                        <button type="button" class="btn btn-download m-1" onclick="baixarArquivo('outputs/resultados_lgpd.csv', 'resultados_lgpd.csv', this)">
                            <i class="bi bi-file-earmark-spreadsheet"></i> Resultados (LGPD CSV)
                        </button>
                        <button type="button" class="btn btn-download m-1" onclick="baixarArquivo('outputs/top_tfidf.csv', 'top_tfidf.csv', this)">
                            <i class="bi bi-file-earmark-spreadsheet"></i> Top TF-IDF (CSV)
                        </button>
                        <button type="button" class="btn btn-download m-1" onclick="baixarArquivo('outputs/resumo_executivo.txt', 'resumo_executivo.txt', this)">
                            <i class="bi bi-file-earmark-text"></i> Resumo Executivo (TXT)
                        </button>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <footer class="text-center py-3 bg-dark text-white">
        <p class="mb-0">Trabalho Final - Análise de Dados de Redes Sociais para Monitoramento de Marca | Faculdade Senac CE | Atualizado em {datetime.now().strftime('%d/%m/%Y %H:%M')}</p>
    </footer>
    {JS_DOWNLOAD_AUTO}
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_index)
    logger.info("Painel principal atualizado automaticamente em: index.html")


def gerar_dashboard_inteligente(df: pd.DataFrame, df_top: pd.DataFrame, df_surtos: pd.DataFrame, metricas: dict, kpis: dict, recomendacoes: list[str]):
    """Gera Dashboard Executivo Interativo (Plotly) com downloads automáticos sem refresh."""
    fig_tfidf = px.bar(
        df_top.head(15).iloc[::-1],
        x="peso_tfidf", y="termo", color="tipo", orientation="h",
        color_discrete_map={"Unigrama": "#820AD1", "Bigrama": "#00D4AA"},
        title="Top 15 Termos e Bigramas (Peso TF-IDF)"
    )
    fig_tfidf.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#161B22", margin=dict(l=10, r=10, t=45, b=10))

    fig_sent = go.Figure(data=[go.Pie(
        labels=["Positivo", "Neutro", "Negativo"],
        values=[
            int((df["sentimento"] == "positivo").sum()),
            int((df["sentimento"] == "neutro").sum()),
            int((df["sentimento"] == "negativo").sum())
        ],
        hole=0.55,
        marker=dict(colors=["#2ECC71", "#95A5A6", "#E74C3C"])
    )])
    fig_sent.update_layout(title="Distribuição de Polaridade", template="plotly_dark", paper_bgcolor="#161B22", margin=dict(l=10, r=10, t=45, b=10))

    fig_surtos = go.Figure()
    if not df_surtos.empty:
        fig_surtos.add_trace(go.Scatter(
            x=df_surtos["dia"].astype(str), y=df_surtos["volume"],
            mode="lines+markers", name="Volume Diário", line=dict(color="#A855F7", width=3)
        ))
        fig_surtos.add_hline(
            y=df_surtos["limiar"].iloc[0], line_dash="dash", line_color="#EF4444",
            annotation_text=f"Limiar de Surto ({df_surtos['limiar'].iloc[0]})"
        )
    fig_surtos.update_layout(title="Evolução Diária e Detecção de Surtos", template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#161B22", margin=dict(l=10, r=10, t=45, b=10))

    fig_eng = px.box(
        df, x="sentimento", y="score", color="sentimento",
        color_discrete_map={"positivo": "#2ECC71", "neutro": "#95A5A6", "negativo": "#E74C3C"},
        title="Engajamento (Likes) por Sentimento"
    )
    fig_eng.update_layout(template="plotly_dark", paper_bgcolor="#161B22", plot_bgcolor="#161B22", showlegend=False, margin=dict(l=10, r=10, t=45, b=10))

    criticos = df[df["sentimento"] == "negativo"].sort_values("score", ascending=False).head(5)
    linhas_criticos = "".join(
        f"<tr><td>{row['autor_hash']}</td><td>{str(row['texto_sanitizado'])[:140]}...</td><td>{int(row['score'])}</td></tr>"
        for _, row in criticos.iterrows()
    ) or "<tr><td colspan='3'>Nenhum comentário negativo crítico identificado.</td></tr>"

    lista_rec = "".join(f"<li>{r}</li>" for r in recomendacoes)

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<title>Dashboard Inteligente - Monitoramento {MARCA}</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0D1117; color: #E6EDF3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px 0; color: #C084FC; }}
  .sub {{ color: #8B949E; margin-bottom: 24px; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #161B22; border: 1px solid #30363D; border-radius: 12px; padding: 18px; }}
  .card .label {{ font-size: 12px; color: #8B949E; text-transform: uppercase; letter-spacing: 0.5px; }}
  .card .val {{ font-size: 28px; font-weight: 700; margin-top: 6px; color: #F0F6FC; }}
  .pos {{ color: #2ECC71 !important; }} .neg {{ color: #E74C3C !important; }} .purp {{ color: #C084FC !important; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-bottom: 24px; }}
  .panel {{ background: #161B22; border: 1px solid #30363D; border-radius: 12px; padding: 16px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ padding: 10px; border-bottom: 1px solid #30363D; text-align: left; }}
  th {{ color: #8B949E; }}
  ul {{ line-height: 1.7; padding-left: 20px; }}
  .downloads {{ display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; margin-top: 14px; }}
  .btn {{ padding: 10px 20px; border-radius: 22px; border: none; cursor: pointer; text-decoration: none; font-weight: 600; font-size: 14px; transition: opacity 0.2s; }}
  .btn:hover {{ opacity: 0.85; }}
  .btn-roxo {{ background: #820AD1; color: #FFFFFF; }}
  .btn-verde {{ background: #00D4AA; color: #0D1117; }}
  .btn-zip {{ background: #2ECC71; color: #0D1117; }}
  .btn-cinza {{ background: #30363D; color: #E6EDF3; display: inline-block; }}
</style>
</head>
<body>
  <h1>Dashboard Inteligente de Monitoramento de Marca — {MARCA}</h1>
  <div class="sub">Fonte: YouTube Data API v3 | PLN: {METODO_PLN} | Conformidade: LGPD (SHA-256 + Regex PII) | Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')}</div>

  <div class="kpis">
    <div class="card"><div class="label">Comentários Válidos</div><div class="val">{kpis['total']}</div></div>
    <div class="card"><div class="label">Net Sentiment (NSS)</div><div class="val {'pos' if kpis['net_sentiment'] >= 0 else 'neg'}">{kpis['net_sentiment']:+.1f}%</div></div>
    <div class="card"><div class="label">Sentimento Positivo</div><div class="val pos">{kpis['pos_pct']:.1f}%</div></div>
    <div class="card"><div class="label">Sentimento Negativo</div><div class="val neg">{kpis['neg_pct']:.1f}%</div></div>
    <div class="card"><div class="label">PII Mascarados (LGPD)</div><div class="val purp">{metricas['pii_mascarados']}</div></div>
    <div class="card"><div class="label">Duplicatas Removidas</div><div class="val">{metricas['removidos_duplicatas']}</div></div>
  </div>

  <div class="grid">
    <div class="panel">{fig_tfidf.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div class="panel">{fig_sent.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div class="panel">{fig_surtos.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div class="panel">{fig_eng.to_html(full_html=False, include_plotlyjs=False)}</div>
  </div>

  <div class="grid">
    <div class="panel">
      <h3>Alertas Críticos (Comentários Negativos com Maior Engajamento)</h3>
      <table>
        <thead><tr><th>Autor (Hash LGPD)</th><th>Comentário Sanitizado</th><th>Likes</th></tr></thead>
        <tbody>{linhas_criticos}</tbody>
      </table>
    </div>
    <div class="panel">
      <h3>Recomendações Estratégicas Automatizadas</h3>
      <ul>{lista_rec}</ul>
    </div>
  </div>

  <div class="panel" style="text-align: center;">
    <h3>Downloads Automáticos (Sem precisar atualizar a página)</h3>
    <div class="downloads">
      <button type="button" class="btn btn-zip" onclick="baixarArquivo('pacote_completo_relatorios.zip', 'pacote_completo_relatorios.zip', this)">Baixar Tudo (.ZIP)</button>
      <button type="button" class="btn btn-roxo" onclick="baixarArquivo('resultados_lgpd.csv', 'resultados_lgpd.csv', this)">Resultados (LGPD CSV)</button>
      <button type="button" class="btn btn-roxo" onclick="baixarArquivo('top_tfidf.csv', 'top_tfidf.csv', this)">Top TF-IDF (CSV)</button>
      <button type="button" class="btn btn-verde" onclick="baixarArquivo('resumo_executivo.txt', 'resumo_executivo.txt', this)">Resumo Executivo (TXT)</button>
      <a href="../index.html" class="btn btn-cinza">Voltar ao Painel Principal</a>
    </div>
  </div>
  {JS_DOWNLOAD_AUTO}
</body>
</html>"""

    caminho_html = f"{PASTA_SAIDA}/dashboard_inteligente.html"
    with open(caminho_html, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"Dashboard interativo salvo em: {caminho_html}")


def salvar_resumo_executivo(df: pd.DataFrame, df_top: pd.DataFrame, metricas: dict, recomendacoes: list[str]):
    dist = df["sentimento"].value_counts(normalize=True).mul(100).round(1)
    resumo = [
        f"=== RESUMO EXECUTIVO - MONITORAMENTO {MARCA.upper()} ===",
        f"Método PLN utilizado: {METODO_PLN}",
        f"Registros coletados (bruto): {metricas['total_bruto']}",
        f"Removidos (vazios/nulos): {metricas['removidos_nulos_vazios']}",
        f"Removidos (duplicatas): {metricas['removidos_duplicatas']}",
        f"PII mascarados via Regex (LGPD): {metricas['pii_mascarados']}",
        f"Registros finais analisados: {metricas['total_final']}",
        "\n--- DISTRIBUIÇÃO DE SENTIMENTOS ---",
        dist.to_string(),
        "\n--- TOP 10 TERMOS / BIGRAMAS (TF-IDF) ---",
        df_top.head(10).to_string(index=False),
        "\n--- RECOMENDAÇÕES GERENCIAIS ---",
        *[f"{i+1}. {r}" for i, r in enumerate(recomendacoes)]
    ]
    with open(f"{PASTA_SAIDA}/resumo_executivo.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(resumo))


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    logger.info(f"=== INÍCIO DO PIPELINE ({MARCA} - YOUTUBE) | PLN: {METODO_PLN} ===")
    df_bruto = coletar_youtube(MARCA, max_videos=8, max_coments=50)
    if df_bruto.empty:
        df_bruto = _dados_demo()

    df, metricas = limpar_dados(df_bruto)
    df["texto_normalizado"] = df["texto_sanitizado"].apply(normalizar)
    _, df_top = vetorizar(df)

    sentimentos = df["texto_sanitizado"].apply(analisar_sentimento)
    df["sentimento"] = sentimentos.apply(lambda x: x[0])
    df["polaridade_score"] = sentimentos.apply(lambda x: x[1])

    total = len(df)
    pos_pct = (df["sentimento"] == "positivo").mean() * 100 if total else 0.0
    neg_pct = (df["sentimento"] == "negativo").mean() * 100 if total else 0.0
    neu_pct = (df["sentimento"] == "neutro").mean() * 100 if total else 0.0
    kpis = {
        "total": total,
        "pos_pct": round(pos_pct, 1),
        "neg_pct": round(neg_pct, 1),
        "neu_pct": round(neu_pct, 1),
        "net_sentiment": round(pos_pct - neg_pct, 1)
    }

    df_surtos = detectar_surtos(df)
    recomendacoes = gerar_recomendacoes(df, df_top, df_surtos)

    # Exporta dados e gráficos
    df.to_csv(f"{PASTA_SAIDA}/resultados_lgpd.csv", index=False)
    df_top.to_csv(f"{PASTA_SAIDA}/top_tfidf.csv", index=False)
    with open(f"{PASTA_SAIDA}/metricas.json", "w", encoding="utf-8") as f:
        json.dump({**metricas, **kpis}, f, ensure_ascii=False, indent=2)

    salvar_resumo_executivo(df, df_top, metricas, recomendacoes)
    gerar_graficos_estaticos(df, df_top, df_surtos)
    gerar_pacote_zip()

    # Gera os dois dashboards já sincronizados com os números reais
    gerar_index_principal(kpis)
    gerar_dashboard_inteligente(df, df_top, df_surtos, metricas, kpis, recomendacoes)

    logger.info(f"=== CONCLUÍDO | {total} registros | Dashboards e ZIP prontos! ===")


if __name__ == "__main__":
    main()