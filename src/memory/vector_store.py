import time
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class EvictedMemoryStore:
    """
    CPU-ориентированная векторная память (FAISS + BAAI/bge-small-en-v1.5)
    для хранения вытесненных из KV-кэша токенов без расхода VRAM.
    """

    def __init__(
        self,
        tokenizer,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        text_chunk_size: int = 400,
        text_chunk_overlap: int = 60,
    ):
        self.tokenizer = tokenizer
        # Строго на CPU, чтобы оставить 100% свободной VRAM под Qwen2.5 и KV-кэш
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=text_chunk_size,
            chunk_overlap=text_chunk_overlap,
        )
        self.vector_store: FAISS | None = None
        self.indexed_chunks_count: int = 0
        self.eviction_step: int = 0

    def add_evicted_tokens(self, evicted_token_ids: list[int]) -> int:
        """Декодирует вытесненные токены, режет на чанки и добавляет в FAISS."""
        if not evicted_token_ids:
            return 0

        self.eviction_step += 1
        raw_text = self.tokenizer.decode(evicted_token_ids, skip_special_tokens=True).strip()
        if not raw_text:
            return 0

        chunks = self.splitter.split_text(raw_text)
        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "eviction_step": self.eviction_step,
                    "chunk_idx": i,
                },
            )
            for i, chunk in enumerate(chunks)
        ]

        if not docs:
            return 0

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
        else:
            self.vector_store.add_documents(docs)

        self.indexed_chunks_count += len(docs)
        return len(docs)

    def retrieve(self, query: str, top_k: int = 2) -> tuple[str, float]:
        """
        Ищет Top-K релевантных исторических фрагментов.
        Возвращает (объединенный_текст_контекста, latency_ms).
        """
        if self.vector_store is None:
            return "", 0.0

        t0 = time.perf_counter()
        results = self.vector_store.similarity_search(query, k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not results:
            return "", latency_ms

        formatted_chunks = [
            f"[Archived Memory #{doc.metadata.get('eviction_step', '?')}]: {doc.page_content}"
            for doc in results
        ]
        return "\n".join(formatted_chunks), latency_ms
