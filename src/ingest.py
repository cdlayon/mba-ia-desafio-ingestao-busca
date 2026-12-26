import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from search import check_env, get_vector_store

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "20"))
RETRY_WAIT = 60  # segundos; a cota do Free Tier é por minuto


def ingest_pdf():
    check_env(extra=["PDF_PATH"])

    pdf_path = Path(os.environ["PDF_PATH"])
    if not pdf_path.is_absolute():
        pdf_path = ROOT / pdf_path
    if not pdf_path.exists():
        sys.exit(f"PDF não encontrado: {pdf_path}")

    docs = PyPDFLoader(str(pdf_path)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=False
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        sys.exit("Nenhum texto extraído do PDF.")

    # Remove metadados vazios/None, que alguns drivers não aceitam.
    for chunk in chunks:
        chunk.metadata = {k: v for k, v in chunk.metadata.items() if v not in (None, "")}

    # pre_delete_collection: ingestão idempotente, recria a collection a cada execução
    store = get_vector_store(pre_delete_collection=True)

    ids = [f"chunk-{i}" for i in range(len(chunks))]

    # Envia em lotes para respeitar o limite de tokens/minuto do Free Tier.
    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        add_with_retry(store, chunks[start:end], ids[start:end])
        print(f"  {end}/{total} chunks gravados")

    print(f"Ingestão concluída: {len(docs)} páginas, {total} chunks.")


def add_with_retry(store, batch, batch_ids, max_retries=6):
    for attempt in range(1, max_retries + 1):
        try:
            store.add_documents(batch, ids=batch_ids)
            return
        except Exception as exc:  # erro do provedor varia (Gemini/OpenAI)
            msg = str(exc)
            if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg and "rate" not in msg.lower():
                raise
            if attempt == max_retries:
                raise
            print(f"  Limite de requisições atingido, aguardando {RETRY_WAIT}s ({attempt}/{max_retries})...")
            time.sleep(RETRY_WAIT)


if __name__ == "__main__":
    ingest_pdf()
