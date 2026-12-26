import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_postgres import PGVector

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PROMPT_TEMPLATE = """CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)


# ---------------------------------------------------------------------------
# Provedor (Gemini ou OpenAI), escolhido pela variável PROVIDER do .env
# ---------------------------------------------------------------------------
COMMON_VARS = ["DATABASE_URL", "PG_VECTOR_COLLECTION_NAME"]

PROVIDER_VARS = {
    "gemini": ["GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "GOOGLE_LLM_MODEL"],
    "openai": ["OPENAI_API_KEY", "OPENAI_EMBEDDING_MODEL", "OPENAI_LLM_MODEL"],
}


def get_provider() -> str:
    provider = os.getenv("PROVIDER", "gemini").strip().lower()
    if provider not in PROVIDER_VARS:
        sys.exit(f"PROVIDER inválido: '{provider}'. Use 'gemini' ou 'openai'.")
    return provider


def check_env(extra=()):
    required = COMMON_VARS + PROVIDER_VARS[get_provider()] + list(extra)
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        sys.exit(f"Variáveis de ambiente ausentes: {', '.join(missing)}")


def get_embeddings():
    if get_provider() == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=os.environ["GOOGLE_EMBEDDING_MODEL"])

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=os.environ["OPENAI_EMBEDDING_MODEL"])


def get_llm():
    if get_provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=os.environ["GOOGLE_LLM_MODEL"], temperature=0)

    from langchain_openai import ChatOpenAI

    # Sem temperature: modelos de raciocínio da OpenAI não aceitam o parâmetro.
    return ChatOpenAI(model=os.environ["OPENAI_LLM_MODEL"])


def get_vector_store(**kwargs) -> PGVector:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=os.environ["PG_VECTOR_COLLECTION_NAME"],
        connection=os.environ["DATABASE_URL"],
        use_jsonb=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Busca
# ---------------------------------------------------------------------------
def _to_text(content) -> str:
    """Alguns modelos devolvem o conteúdo como lista de partes em vez de string."""
    if isinstance(content, str):
        return content.strip()
    parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
    return "".join(parts).strip()


def build_chain():
    """Cria o vector store e a chain (prompt | LLM) e devolve uma função de busca."""
    check_env()
    store = get_vector_store()
    chain = prompt | get_llm()

    def search(question: str) -> str:
        # 1. vetoriza a pergunta e busca os 10 chunks mais relevantes
        results = store.similarity_search_with_score(question, k=10)
        # 2. concatena os resultados como CONTEXTO
        contexto = "\n\n".join(doc.page_content for doc, _score in results)
        # 3. monta o prompt e chama a LLM
        response = chain.invoke({"contexto": contexto, "pergunta": question})
        # 4. retorna a resposta
        return _to_text(response.content)

    return search


_search = None


def search_prompt(question: str) -> str:
    """Responde a pergunta com base no conteúdo do PDF ingerido."""
    global _search
    if _search is None:
        _search = build_chain()
    return _search(question)
