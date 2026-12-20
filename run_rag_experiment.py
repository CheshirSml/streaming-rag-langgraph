import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import gc
import math
import torch
import mlflow
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.cache.streaming_cache import StreamingKVCache
from src.memory.vector_store import EvictedMemoryStore
from src.graph.workflow import build_streaming_rag_graph

load_dotenv()


def build_needle_dataset(needle: str, filler_repeats: int = 120) -> str:
    """Формирует длинный поток текста (~4500+ токенов) с фактом в самом начале."""
    filler_paragraph = (
        "In distributed systems and neural network optimization, memory bandwidth "
        "often becomes the primary bottleneck during autoregressive decoding. "
        "Managing key-value states efficiently allows models to process long streams "
        "without exhausting GPU video memory. "
    )
    return f"IMPORTANT ARCHIVE RECORD: {needle}\n\n" + (filler_paragraph * filler_repeats)


def run_benchmark_suite(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    sink_size: int = 4,
    window_size: int = 1020,
    chunk_size: int = 256,
    top_k: int = 2,
    filler_repeats: int = 120,
    keep_ratio: float = 0.35,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU не обнаружена!"

    mlflow.set_experiment("EfficientML_StreamingLLM_RAG")
    mlflow.langchain.autolog()

    print(f"[Init] Загрузка LLM ({model_name}) на GPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        attn_implementation="eager",
    )
    model.eval()

    secret_fact = "The secret authorization passkey for Project Chronos is 'OMEGA-7492-BLUE'."
    question = "What is the exact secret authorization passkey for Project Chronos?"
    text_stream = build_needle_dataset(secret_fact, filler_repeats=filler_repeats)
    input_ids = tokenizer(text_stream, return_tensors="pt").input_ids.to(device)
    total_tokens = input_ids.shape[1]

    strategies = [
        ("RAG_2_LangGraph_FAISS_FIFO", "FIFO", 1.0),
        ("RAG_3_LangGraph_FAISS_AttentionGuided", "ATTENTION_GUIDED", keep_ratio),
    ]

    for run_name, strategy, ratio in strategies:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        print(f"\n{'='*65}")
        print(f"Запуск эксперимента: {run_name} (strategy={strategy}, keep_ratio={ratio})")
        print(f"{'='*65}")

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "model_name": model_name,
                "embedding_model": embedding_model,
                "dtype": "bfloat16",
                "sink_size": sink_size,
                "window_size": window_size,
                "max_cache_len": sink_size + window_size,
                "chunk_size": chunk_size,
                "rag_enabled": True,
                "eviction_strategy": strategy,
                "keep_ratio": ratio,
                "top_k": top_k,
                "total_stream_tokens": total_tokens,
            })

            memory_store = EvictedMemoryStore(
                tokenizer=tokenizer,
                embedding_model_name=embedding_model,
            )
            cache = StreamingKVCache(
                rotary_emb=model.model.rotary_emb,
                sink_size=sink_size,
                window_size=window_size,
            )

            app = build_streaming_rag_graph(
                model=model,
                tokenizer=tokenizer,
                cache=cache,
                memory_store=memory_store,
            )

            initial_state = {
                "input_ids": input_ids,
                "cursor": 0,
                "chunk_size": chunk_size,
                "evict_flush_threshold": 512,
                "eviction_strategy": strategy,
                "keep_ratio": ratio,
                "query": question,
                "top_k": top_k,
                "nlls": [],
                "stream_elapsed_sec": 0.0,
                "retrieval_latency_ms": 0.0,
                "retrieved_context": "",
                "answer": "",
            }

            final_state = app.invoke(initial_state, config={"recursion_limit": 500})

            tokens_per_sec = total_tokens / final_state["stream_elapsed_sec"]
            perplexity = math.exp(sum(final_state["nlls"]) / len(final_state["nlls"]))
            answer_text = final_state["answer"]
            needle_found = 1.0 if "OMEGA-7492-BLUE" in answer_text else 0.0
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            compression_ratio = (
                cache.total_evicted_tokens / max(1, cache.total_kept_for_rag_tokens)
            )

            print(f"Скорость: {tokens_per_sec:.1f} tok/s | Perplexity: {perplexity:.2f}")
            print(
                f"Вытеснено: {cache.total_evicted_tokens} ток. -> В RAG отправлено: {cache.total_kept_for_rag_tokens} ток. "
                f"(Сжатие: {compression_ratio:.2f}x | Чанков в FAISS: {memory_store.indexed_chunks_count})"
            )
            print(f"Задержка поиска FAISS: {final_state['retrieval_latency_ms']:.2f} мс")
            print(f"Извлеченный контекст:\n{final_state['retrieved_context']}\n")
            print(f"Ответ модели: {answer_text}")
            print(f"Ключ найден: {bool(needle_found)} | Пик VRAM: {peak_vram_gb:.2f} ГБ")

            mlflow.log_metrics({
                "peak_vram_gb": round(peak_vram_gb, 3),
                "stream_tokens_per_sec": round(tokens_per_sec, 2),
                "retrieval_latency_ms": round(final_state["retrieval_latency_ms"], 2),
                "perplexity": round(perplexity, 3),
                "evicted_tokens_count": cache.total_evicted_tokens,
                "rag_kept_tokens_count": cache.total_kept_for_rag_tokens,
                "rag_compression_ratio": round(compression_ratio, 2),
                "indexed_rag_chunks": memory_store.indexed_chunks_count,
                "needle_accuracy": needle_found,
            })
            mlflow.log_text(answer_text, f"answer_{strategy.lower()}.txt")
            mlflow.log_text(final_state["retrieved_context"], f"retrieved_{strategy.lower()}.txt")


if __name__ == "__main__":
    run_benchmark_suite()

