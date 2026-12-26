# Ingestão e Busca Semântica com LangChain e Postgres

Desafio do módulo **Introdução ao LangChain** do MBA em Engenharia de Software com IA (Full Cycle).

O software:

- **Ingestão:** lê o `document.pdf`, divide em chunks de 1000 caracteres com overlap de 150, gera os embeddings e grava os vetores no PostgreSQL com pgVector.
- **Busca:** CLI em que o usuário faz perguntas e recebe respostas baseadas apenas no conteúdo do PDF.

## Tecnologias

- Python + LangChain
- PostgreSQL + pgVector, executado com Docker Compose (`docker-compose.yml` fornecido no repositório do desafio)
- Pacotes: `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `GoogleGenerativeAIEmbeddings` / `OpenAIEmbeddings`, `PGVector`, `similarity_search_with_score(query, k=10)`

## Modelos escolhidos

O desafio não fixa modelos. Consultei a documentação oficial de cada provedor e escolhi os mais leves e baratos disponíveis. O provedor é definido pela variável `PROVIDER` no `.env`.

| Provedor | Embeddings | LLM | Custo |
|---|---|---|---|
| `gemini` (padrão) | `models/gemini-embedding-001` (3072 dimensões) | `gemini-3.5-flash-lite` | Gratuito no Free Tier |
| `openai` | `text-embedding-3-small` (1536 dimensões) | `gpt-6-luna` | Pago |

Fontes: [modelos Gemini](https://aistudio.google.com/docs/models), [embeddings Gemini](https://aistudio.google.com/docs/embeddings), [modelos OpenAI](https://developers.openai.com/api/docs/models).

## Pré-requisitos

- Python 3.10+
- Docker e Docker Compose
- API Key do Google, gerada em https://aistudio.google.com/api-keys (gratuita), **ou** API Key da OpenAI, gerada em https://platform.openai.com/api-keys (requer crédito)

## Clonar o repositório

```bash
git clone <url-deste-repositorio>
cd mba-ia-desafio-ingestao-busca
```

## VirtualEnv para Python

Crie e ative um ambiente virtual e instale as dependências:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Variáveis de ambiente

```bash
cp .env.example .env              # Windows: copy .env.example .env
```

Edite o `.env` e preencha `GOOGLE_API_KEY` com a sua API Key. Para usar OpenAI, defina `PROVIDER=openai` e preencha `OPENAI_API_KEY`. O `.env` está no `.gitignore` e não deve ser versionado; nenhuma chave acompanha este repositório.

| Variável | Descrição |
|---|---|
| `PROVIDER` | `gemini` ou `openai` |
| `GOOGLE_API_KEY` | API Key do Google AI Studio |
| `GOOGLE_EMBEDDING_MODEL` | Modelo de embeddings do Gemini |
| `GOOGLE_LLM_MODEL` | Modelo de LLM do Gemini |
| `OPENAI_API_KEY` | API Key da OpenAI |
| `OPENAI_EMBEDDING_MODEL` | Modelo de embeddings da OpenAI |
| `OPENAI_LLM_MODEL` | Modelo de LLM da OpenAI |
| `DATABASE_URL` | Conexão com o Postgres (`postgresql+psycopg://postgres:postgres@localhost:5432/rag`) |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection no pgVector |
| `PDF_PATH` | Caminho do PDF (`document.pdf`) |

## Ordem de execução

### 1. Subir o banco de dados

```bash
docker compose up -d
```

### 2. Executar a ingestão do PDF

```bash
python src/ingest.py
```

Saída esperada:

```
Collection not found
  20/67 chunks gravados
  40/67 chunks gravados
  60/67 chunks gravados
  67/67 chunks gravados
Ingestão concluída: 34 páginas, 67 chunks.
```

### 3. Rodar o chat

```bash
python src/chat.py
```

Digite `sair` (ou Ctrl+C) para encerrar.

## Exemplo de uso

Execução real com o `document.pdf` do desafio:

```
Faça sua pergunta:

PERGUNTA: Qual o faturamento da empresa Alfa Energia S.A.?
RESPOSTA: R$ 722.875.391,46
---

PERGUNTA: Em que ano foi fundada a Aliança Esportes ME?
RESPOSTA: 2002
---

PERGUNTA: Qual é a capital da França?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
---

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
---
```

## Como funciona

**Ingestão (`src/ingest.py`)**
1. Carrega o `document.pdf` com `PyPDFLoader`.
2. Divide o texto em chunks de 1000 caracteres com overlap de 150 (`RecursiveCharacterTextSplitter`).
3. Gera o embedding de cada chunk e grava no PostgreSQL com pgVector (`PGVector`).

**Busca (`src/search.py` + `src/chat.py`)**
1. Vetoriza a pergunta do usuário.
2. Busca os 10 chunks mais relevantes com `similarity_search_with_score(pergunta, k=10)`.
3. Monta o prompt definido no desafio com os chunks concatenados como CONTEXTO e chama a LLM.
4. Exibe a resposta no terminal.

## Como parar

```bash
# 1. Saia do chat digitando "sair" (ou Ctrl+C)
# 2. Pare o banco de dados (use "down -v" para apagar também os dados)
docker compose down
# 3. Desative o ambiente virtual
deactivate
```

## Estrutura do projeto

```
├── docker-compose.yml    # Postgres + pgVector
├── requirements.txt      # Dependências
├── .env.example          # Template das variáveis de ambiente
├── src/
│   ├── ingest.py         # Lê o PDF, gera chunks (1000/150) e embeddings, grava no pgVector
│   ├── search.py         # Prompt, escolha do provedor, busca k=10 e chamada à LLM
│   ├── chat.py           # CLI para interação com o usuário
├── document.pdf          # PDF para ingestão
└── README.md             # Instruções de execução
```

## Observações

- A ingestão recria a collection a cada execução, então rodar `python src/ingest.py` de novo não duplica chunks. Na primeira execução, o `langchain_postgres` imprime `Collection not found`, o que é esperado com o banco vazio.
- A busca recupera os 10 chunks mais relevantes (k=10, conforme o desafio). Perguntas sobre um fato específico (faturamento ou ano de fundação de uma empresa) são respondidas corretamente. Perguntas que exigem varrer o PDF inteiro, como "liste todas as empresas fundadas em 1931", podem vir incompletas, pois só parte dos chunks entra no contexto.
- A ingestão envia os chunks em lotes de 20 (variável opcional `INGEST_BATCH_SIZE`). Se receber erro 429 (limite do Free Tier do Gemini: 30 mil tokens por minuto para embeddings), aguarda 60 segundos e tenta de novo.
- **Troca do modelo de embeddings:** cada modelo gera vetores com dimensão diferente. Ao trocar de modelo, rode `python src/ingest.py` novamente (a collection é recriada) ou apague o volume com `docker compose down -v` e refaça a ingestão.

## Solução de problemas

- `connection refused`: confirme que o Docker está rodando e que o container está saudável (`docker compose ps`).
- `Variáveis de ambiente ausentes: ...`: preencha as variáveis indicadas no `.env`.
- Erro 429 no Gemini durante o chat: limite do Free Tier atingido. Aguarde um minuto e tente de novo.
- Caracteres estranhos no terminal do Windows: execute `$env:PYTHONUTF8=1` antes dos scripts.
