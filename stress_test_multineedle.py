"""
Phase 4 Stress Test: Multi-Needle Benchmark @ 30 000+ токенов.

Дизайн:
  - Поток >= 30 000 токенов из повторяющегося filler-параграфа.
  - 3 уникальные иглы (факта) на ~5% / ~35% / ~70% длины потока, каждая
    СТРОГО отделена от filler'а разделителями "\n\n" с обеих сторон, чтобы
    чанки текста не склеивали иглу с filler-абзацами.
  - Окно: sink_size=4 + window_size=1020 = 1024 токена (~30x меньше документа).
  - Каждый вопрос = полный прогон LangGraph-пайплайна (stream_ingest ->
    evict_to_rag -> retrieve_and_inject -> generate_response) с чистыми
    cache/FAISS (как в run_benchmark_suite, этап 3).

Запуск (Windows, venv проекта):
  python stress_test_multineedle.py \
      --run-name Stress_4_MultiNeedle_30k_FIFO_Control --strategy FIFO --keep-ratio 1.0
  python stress_test_multineedle.py \
      --run-name Stress_4_MultiNeedle_30k_AttentionGuided_v2 --strategy ATTENTION_GUIDED --keep-ratio 0.35
"""
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import gc
import math
import time
import torch
import mlflow
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.cache.streaming_cache import StreamingKVCache
from src.memory.vector_store import EvictedMemoryStore
from src.graph.workflow import build_streaming_rag_graph

load_dotenv()
# Прошлые раны лежат в sqlite mlflow.db; гарантируем тот же бэкенд, чтобы ран
# был виден в том же MLflow UI (в .env задан только HF_TOKEN).
if not os.getenv("MLFLOW_TRACKING_URI"):
    os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

NEEDLES = [
    "The launch authorization code for Project Aurora is 'SOLARIS-3381-RED'.",
    "The archival checksum for Repository Delta is 'MERIDIAN-1187-GREEN'.",
    "The emergency shutdown phrase for Station Vega is 'NADIR-9042-BLACK'.",
]
NEEDLE_KEYS = ["SOLARIS-3381-RED", "MERIDIAN-1187-GREEN", "NADIR-9042-BLACK"]
QUESTIONS = [
    "What is the launch authorization code for Project Aurora?",
    "What is the archival checksum for Repository Delta?",
    "What is the emergency shutdown phrase for Station Vega?",
]
NEEDLE_FRACS = (0.05, 0.35, 0.70)
TARGET_TOKENS = 30_500
MIN_TOKENS = 30_000

SINK_SIZE = 4
WINDOW_SIZE = 1020
CHUNK_SIZE = 256
EVICT_FLUSH_THRESHOLD = 512


def build_multineedle_stream(tokenizer):
    """Собирает поток >= 30k токенов с иглами на заданных долях длины.

    Каждая игла вставляется как ОТДЕЛЬНЫЙ абзац: "\n\n" + игла + "\n\n" —
    так RecursiveCharacterTextSplitter не склеивает текст иглы с filler'ом
    (дефект первой версии генератора, найденный на Stress_4 run 210dd997).
    """
    filler_paragraph = (
        "In distributed systems and neural network optimization, memory bandwidth "
        "often becomes the primary bottleneck during autoregressive decoding. "
        "Managing key-value states efficiently allows models to process long streams "
        "without exhausting GPU video memory. "
    )
    par_len = len(tokenizer(filler_paragraph, add_special_tokens=False).input_ids)
    # ~2 токена на каждый из двух разделителей "\n\n"
    needle_lens = [len(tokenizer(n, add_special_tokens=False).input_ids) + 4 for n in NEEDLES]

    body_budget = TARGET_TOKENS - sum(needle_lens)
    n_pars = body_budget // par_len + 1
    targets = [int(f * TARGET_TOKENS) for f in NEEDLE_FRACS]

    segments: list[str] = []
    used_tokens = 0
    needle_idx = 0
    for _ in range(n_pars):
        if needle_idx < len(NEEDLES) and used_tokens + par_len >= targets[needle_idx]:
            segments.append("\n\n" + NEEDLES[needle_idx] + "\n\n")
            used_tokens += needle_lens[needle_idx]
            needle_idx += 1
        segments.append(filler_paragraph)
        used_tokens += par_len
    while needle_idx < len(NEEDLES):
        segments.append("\n\n" + NEEDLES[needle_idx] + "\n\n")
        used_tokens += needle_lens[needle_idx]
        needle_idx += 1

    stream_text = "".join(segments)

    # Оценка бюджета по одиночным параграфам расходится с реальной токенизацией
    # связного текста (~2-3%). Добиваем чистым filler'ом до гарантированных 30k
    # (хвост потока — filler, позиции уже вставленных игл не меняются).
    measured = len(tokenizer(stream_text).input_ids)
    if measured < MIN_TOKENS:
        deficit = MIN_TOKENS - measured
        extra_pars = deficit // par_len + 2
        segments.extend([filler_paragraph] * extra_pars)
        stream_text = "".join(segments)

    # Точные токен-позиции игл через offset mapping fast-токенизатора
    enc = tokenizer(stream_text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    positions = []
    for needle in NEEDLES:
        char_start = stream_text.find(needle)
        assert char_start >= 0, f"Игла не найдена в потоке: {needle[:40]}..."
        positions.append(sum(1 for (s, e) in offsets if e <= char_start))

    return stream_text, positions


def run_stress_suite(run_name: str, strategy: str, keep_ratio: float, top_k: int = 3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU не обнаружена!"

    mlflow.set_experiment("EfficientML_StreamingLLM_RAG")
    mlflow.langchain.autolog()

    print(f"[Init] Стратегия={strategy} keep_ratio={keep_ratio} top_k={top_k}", flush=True)
    print("[Init] Загрузка LLM (Qwen2.5-3B-Instruct, bfloat16, cuda)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        attn_implementation="eager",
    )
    model.eval()

    print("[Init] Сборка multi-needle потока...", flush=True)
    stream_text, needle_positions = build_multineedle_stream(tokenizer)
    input_ids = tokenizer(stream_text, return_tensors="pt").input_ids.to(device)
    total_tokens = input_ids.shape[1]
    assert total_tokens >= MIN_TOKENS, f"Поток короче {MIN_TOKENS} токенов: {total_tokens}"
    pct = [round(p / total_tokens * 100, 1) for p in needle_positions]
    print(f"[Init] Поток: {total_tokens} токенов | Иглы на позициях "
          f"{needle_positions} токенов ({pct}%) | Окно: {SINK_SIZE + WINDOW_SIZE} "
          f"(x{total_tokens / (SINK_SIZE + WINDOW_SIZE):.0f} меньше документа)", flush=True)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model_name": MODEL_NAME,
            "embedding_model": EMBEDDING_MODEL,
            "dtype": "bfloat16",
            "sink_size": SINK_SIZE,
            "window_size": WINDOW_SIZE,
            "max_cache_len": SINK_SIZE + WINDOW_SIZE,
            "chunk_size": CHUNK_SIZE,
            "rag_enabled": True,
            "eviction_strategy": strategy,
            "keep_ratio": keep_ratio,
            "top_k": top_k,
            "total_stream_tokens": total_tokens,
            "stress_test": "multi_needle",
            "num_needles": len(NEEDLES),
            "needle_positions_tokens": str(needle_positions),
            "needle_positions_pct": str([round(p / total_tokens, 3) for p in needle_positions]),
            "evict_flush_threshold": EVICT_FLUSH_THRESHOLD,
            # Константы гибридной salience (актуальны для ATTENTION_GUIDED)
            "salience_metric": (
                "hybrid_nll_lr_attention" if strategy == "ATTENTION_GUIDED" else "none"
            ),
            "nll_weight": 0.6,
            "attn_weight": 0.4,
            "local_dist_threshold": 16,
            "sub_block_size": 64,
        })

        found: list[float] = []
        stream_speeds, retrieval_lats, vram_peaks, ppls = [], [], [], []

        for qi, (question, key) in enumerate(zip(QUESTIONS, NEEDLE_KEYS)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            print(f"\n===== Вопрос {qi + 1}/3 | игла на {needle_positions[qi]} ток. | {question}", flush=True)

            try:
                memory_store = EvictedMemoryStore(
                    tokenizer=tokenizer,
                    embedding_model_name=EMBEDDING_MODEL,
                )
                cache = StreamingKVCache(
                    rotary_emb=model.model.rotary_emb,
                    sink_size=SINK_SIZE,
                    window_size=WINDOW_SIZE,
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
                    "chunk_size": CHUNK_SIZE,
                    "evict_flush_threshold": EVICT_FLUSH_THRESHOLD,
                    "eviction_strategy": strategy,
                    "keep_ratio": keep_ratio,
                    "query": question,
                    "top_k": top_k,
                    "nlls": [],
                    "stream_elapsed_sec": 0.0,
                    "retrieval_latency_ms": 0.0,
                    "retrieved_context": "",
                    "answer": "",
                }

                t0 = time.perf_counter()
                final_state = app.invoke(initial_state, config={"recursion_limit": 500})
                wall_sec = time.perf_counter() - t0

                answer_text = final_state["answer"]
                needle_ok = key in answer_text
                found.append(1.0 if needle_ok else 0.0)

                peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
                tps = (
                    total_tokens / final_state["stream_elapsed_sec"]
                    if final_state["stream_elapsed_sec"] > 0 else 0.0
                )
                ppl = math.exp(sum(final_state["nlls"]) / len(final_state["nlls"]))
                comp = cache.total_evicted_tokens / max(1, cache.total_kept_for_rag_tokens)

                stream_speeds.append(tps)
                retrieval_lats.append(final_state["retrieval_latency_ms"])
                vram_peaks.append(peak_vram)
                ppls.append(ppl)

                status = "[OK]   НАЙДЕНА" if needle_ok else "[MISS] НЕ НАЙДЕНА"
                print(f"  Игла '{key}': {status}", flush=True)
                print(f"  Ответ: {answer_text[:200]}", flush=True)
                print(f"  FAISS: {memory_store.indexed_chunks_count} чанков | "
                      f"вытеснено {cache.total_evicted_tokens} -> в RAG {cache.total_kept_for_rag_tokens} "
                      f"(сжатие {comp:.2f}x) | поиск {final_state['retrieval_latency_ms']:.1f} мс", flush=True)
                print(f"  Стрим: {tps:.1f} tok/s | PPL: {ppl:.2f} | "
                      f"Пик VRAM: {peak_vram:.3f} GiB | wall: {wall_sec:.1f}s", flush=True)

                mlflow.log_metrics({
                    "needle_found": found[-1],
                    "peak_vram_gb": round(peak_vram, 3),
                    "stream_tokens_per_sec": round(tps, 2),
                    "retrieval_latency_ms": round(final_state["retrieval_latency_ms"], 2),
                    "perplexity": round(ppl, 3),
                    "rag_compression_ratio": round(comp, 2),
                    "indexed_rag_chunks": memory_store.indexed_chunks_count,
                }, step=qi)
                mlflow.log_text(answer_text, f"answer_q{qi + 1}.txt")
                mlflow.log_text(final_state["retrieved_context"], f"retrieved_q{qi + 1}.txt")

            except Exception as exc:  # вопрос не должен валить весь стресс-тест
                found.append(0.0)
                vram_peaks.append(torch.cuda.max_memory_allocated() / (1024 ** 3))
                err = f"{type(exc).__name__}: {exc}"
                print(f"  [ERROR] Вопрос {qi + 1} упал: {err}", flush=True)
                mlflow.log_metrics({"needle_found": 0.0}, step=qi)
                mlflow.log_text(err, f"error_q{qi + 1}.txt")

        accuracy = sum(found) / len(found)
        mlflow.log_metrics({
            "needle_accuracy": accuracy,
            "needles_found_count": sum(found),
            "peak_vram_gb_max": round(max(vram_peaks), 3),
            "stream_tokens_per_sec_mean": round(sum(stream_speeds) / len(stream_speeds), 2),
            "retrieval_latency_ms_mean": round(sum(retrieval_lats) / len(retrieval_lats), 2),
            "perplexity_mean": round(sum(ppls) / len(ppls), 3) if ppls else 0.0,
        })

        print("\n================ ИТОГ СТРЕСС-ТЕСТА ================", flush=True)
        print(f"Run: {run_name} | Стратегия: {strategy} | keep_ratio={keep_ratio}", flush=True)
        print(f"Найдено игл: {int(sum(found))}/3 | needle_accuracy={accuracy:.2f}", flush=True)
        print(f"Пик VRAM (макс по вопросам): {max(vram_peaks):.3f} GiB", flush=True)
        print(f"Средняя скорость стрима: {sum(stream_speeds) / len(stream_speeds):.1f} tok/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Multi-Needle 30k stress test")
    parser.add_argument(
        "--run-name",
        default="Stress_4_MultiNeedle_30k_AttentionGuided",
        help="Имя рана в MLflow",
    )
    parser.add_argument(
        "--strategy",
        default="ATTENTION_GUIDED",
        choices=["FIFO", "ATTENTION_GUIDED"],
        help="Стратегия вытеснения",
    )
    parser.add_argument("--keep-ratio", type=float, default=0.35, help="Доля выживших блоков для AG")
    parser.add_argument("--top-k", type=int, default=3, help="Сколько чанков доставать из FAISS")
    args = parser.parse_args()

    run_stress_suite(
        run_name=args.run_name,
        strategy=args.strategy,
        keep_ratio=args.keep_ratio,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
