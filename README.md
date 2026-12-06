# 📊 Monitor de Marcas Pipeline — Nubank (YouTube Data API v3)

Pipeline *end-to-end* em Python para coleta, anonimização (LGPD), processamento de linguagem natural (PLN), análise de sentimento, detecção de surtos de menções e visualização automatizada em dashboards de BI para monitoramento da marca **Nubank** no YouTube.

Projeto acadêmico desenvolvido para o **3º Semestre do Curso Superior de Tecnologia em Inteligência Artificial — Faculdade Senac CE**.

---

## 🛠️ Stack Tecnológica

- **Coleta de Dados:** YouTube Data API v3 (`google-api-python-client`), `urllib.robotparser` e *rate limiting* ético
- **Tratamento e Governança (LGPD):** Pandas, NumPy, `pyjanitor`, Hash **SHA-256 + Salt** para anonimização de autores e Regex para sanitização de PII (CPF, e-mail e telefone)
- **PLN e Modelagem:** spaCy (`pt_core_news_sm` com lematização), NLTK (`RSLPStemmer` como fallback) e Scikit-learn (`TfidfVectorizer` com unigramas e bigramas)
- **Análise e Visualização:** Matplotlib, Seaborn, Plotly e Bootstrap 5 (painel principal + dashboard interativo com downloads automáticos)

---

## 📁 Estrutura do Projeto

```text
Monitor_de_Marcas_Pipeline/
├── Monitor_Marcas_Pipeline.py   # Script principal do pipeline end-to-end
├── index.html                   # Painel principal de BI (gerado automaticamente)
├── requirements.txt             # Dependências do projeto
├── .gitignore                   # Proteção de credenciais (.env) e ambiente virtual
├── .env                         # Variáveis locais (não versionado)
└── outputs/                     # Relatórios, gráficos, ZIP e dashboard Plotly
    ├── dashboard_inteligente.html
    ├── pacote_completo_relatorios.zip
    ├── resultados_lgpd.csv
    ├── top_tfidf.csv
    ├── resumo_executivo.txt
    ├── metricas.json
    ├── tfidf_top_termos.png
    ├── distribuicao_sentimentos.png
    └── surtos_mencoes.png
```

---

## 🚀 Como Executar o Projeto

### 1. Clonar o repositório e criar o ambiente virtual
```bash
git clone [https://github.com/AWRS75/Monitor_de_Marcas_Pipeline.git](https://github.com/AWRS75/Monitor_de_Marcas_Pipeline.git)
cd Monitor_de_Marcas_Pipeline
python3 -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
```

### 2. Instalar as dependências
```bash
pip install -r requirements.txt
python -m spacy download pt_core_news_sm
```

### 3. Configurar as Credenciais
Crie um arquivo `.env` na raiz do projeto e adicione sua chave da API do Google Cloud (YouTube Data API v3) e o *salt* para anonimização LGPD:

```env
YOUTUBE_API_KEY=sua_chave_do_youtube_aqui
HASH_SALT=seu_salt_secreto_aqui
```

> **Segurança:** o arquivo `.env` está listado no `.gitignore` para evitar a exposição de credenciais no repositório.

### 4. Executar o Pipeline
```bash
python Monitor_Marcas_Pipeline.py
```

Os gráficos, arquivos CSV, resumo executivo, pacote `.zip`, `index.html` e `outputs/dashboard_inteligente.html` serão gerados automaticamente.

### 5. Visualizar o Dashboard
Inicie o servidor local para abrir os dashboards de BI:

```bash
python -m http.server 8000
```

Acesse `http://localhost:8000` no navegador.

---

## 👤 Autor

**Alexandre Wilfred (`AWRS75`)**  
Curso Superior de Tecnologia em Inteligência Artificial — 3º Semestre  
Faculdade Senac CE — Fortaleza, CE
