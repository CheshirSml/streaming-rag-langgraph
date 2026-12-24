"""
Interactive Gradio demo: Retrieval-Augmented StreamingLLM
(StreamingLLM + LangGraph + Hybrid Salience FAISS) on RTX 3050 8 GB.

Запуск:            python app.py            -> http://127.0.0.1:7860
Headless смоук:    python app.py --smoke-test

Дизайн:
  - Модели (Qwen2.5-3B-Instruct bfloat16 на cuda, bge-small-en-v1.5 на cpu)
    загружаются ОДИН раз при старте (глобальный синглтон) — смена стратегии
    и повторные запросы не перезагружают веса и не дают всплесков VRAM.
  - Перед каждым прогоном: gc.collect() + torch.cuda.empty_cache() +
    reset_peak_memory_stats() -> стабильный пик ~6.3 GiB.
  - Ограничение: пик VRAM < 7.0 GiB (бюджет 8.0 GiB с запасом под ОС/DWM).
"""
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import gc
import math
import time
from typing import Any

import torch
import gradio as gr
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.cache.streaming_cache import StreamingKVCache
from src.memory.vector_store import EvictedMemoryStore
from src.graph.workflow import build_streaming_rag_graph

load_dotenv()

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SINK_SIZE = 4
CHUNK_SIZE = 256
EVICT_FLUSH_THRESHOLD = 512
VRAM_BUDGET_GB = 8.0
VRAM_LIMIT_GB = 7.0

STRATEGY_PURE = "Pure StreamingLLM (No RAG — Baseline)"
STRATEGY_FIFO = "StreamingLLM + FAISS (FIFO Eviction)"
STRATEGY_HYBRID = "StreamingLLM + FAISS (Hybrid Salience: Attention + NLL)"

DEFAULT_QUESTION = "What is the launch authorization code for Project Aurora?"

# ---------------------------------------------------------------------------
# Глобальный синглтон моделей (загрузка один раз при старте приложения)
# ---------------------------------------------------------------------------
# Типизированы как Any: transformers возвращает обёртки (TokenizersBackend /
# _BaseModelWithGenerate), конкретный тип зависит от бэкенда токенизатора.
_TOKENIZER: Any = None
_MODEL: Any = None


def load_models_once():
    """Ленивый глобальный синглтон: повторные вызовы не перезагружают веса."""
    global _TOKENIZER, _MODEL
    if _MODEL is not None:
        return _TOKENIZER, _MODEL

    print(f"[app] Загрузка {MODEL_NAME} (bfloat16, cuda)...", flush=True)
    _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        attn_implementation="eager",
    )
    _MODEL.eval()
    print(
        f"[app] Модель готова. VRAM после загрузки: "
        f"{torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB",
        flush=True,
    )
    return _TOKENIZER, _MODEL


class _NoRAGMemoryStore:
    """Заглушка для режима Pure StreamingLLM: не индексирует и не ищет.

    Пайплайн LangGraph остаётся тем же (evict_to_rag/retrieve_and_inject
    формально выполняются), но store ничего не возвращает -> инъекции в
    KV-кэш нет и модель демонстрирует чистую амнезию StreamingLLM.
    """

    indexed_chunks_count = 0

    def add_evicted_tokens(self, evicted_token_ids: list[int]) -> int:
        return 0

    def retrieve(self, query: str, top_k: int = 3) -> tuple[str, float]:
        return "", 0.0


# ---------------------------------------------------------------------------
# Демо-поток: ~5 000+ токенов с 4 фактами на разных глубинах потока
# ---------------------------------------------------------------------------
_SAMPLE_FILLER = (
    "In distributed systems and neural network optimization, memory bandwidth "
    "often becomes the primary bottleneck during autoregressive decoding. "
    "Managing key-value states efficiently allows models to process long streams "
    "without exhausting GPU video memory. "
)
_SAMPLE_FACTS = [
    "The launch authorization code for Project Aurora is 'SOLARIS-3381-RED'.",
    "The archival checksum for Repository Delta is 'MERIDIAN-1187-GREEN'.",
    "The emergency shutdown phrase for Station Vega is 'NADIR-9042-BLACK'.",
    "The maintenance cipher for Outpost Helix is 'ZENITH-2255-WHITE'.",
]
_SAMPLE_FACT_FRACS = (0.05, 0.30, 0.55, 0.80)


def build_sample_stream(filler_repeats: int = 150) -> str:
    """~150 filler-параграфов (~5 000+ токенов) с фактами на 5/30/55/80% глубины.

    Каждый факт — отдельный абзац (\n\n с обеих сторон), чтобы чанки FAISS
    не склеивали факт с filler-текстом.
    """
    insert_at = {
        int(frac * filler_repeats): fact
        for frac, fact in zip(_SAMPLE_FACT_FRACS, _SAMPLE_FACTS)
    }
    parts: list[str] = []
    for i in range(filler_repeats):
        fact = insert_at.get(i)
        if fact:
            parts.append("\n\n" + fact + "\n\n")
        parts.append(_SAMPLE_FILLER)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Пайплайн одного запроса
# ---------------------------------------------------------------------------
def run_stream(stream_text: str, question: str, strategy: str, window_size: float,
               keep_ratio: float, top_k: float):
    """Полный прогон потока через LangGraph-пайплайн и ответ на вопрос."""
    tokenizer, model = load_models_once()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    total_window = int(window_size)
    cache_window = max(SINK_SIZE + 1, total_window - SINK_SIZE)

    if strategy == STRATEGY_PURE:
        memory_store = _NoRAGMemoryStore()
        eviction_strategy, keep_ratio_eff = "FIFO", 1.0
    elif strategy == STRATEGY_FIFO:
        memory_store = EvictedMemoryStore(tokenizer=tokenizer, embedding_model_name=EMBEDDING_MODEL)
        eviction_strategy, keep_ratio_eff = "FIFO", 1.0
    else:  # STRATEGY_HYBRID
        memory_store = EvictedMemoryStore(tokenizer=tokenizer, embedding_model_name=EMBEDDING_MODEL)
        eviction_strategy, keep_ratio_eff = "ATTENTION_GUIDED", float(keep_ratio)

    cache = StreamingKVCache(
        rotary_emb=model.model.rotary_emb,
        sink_size=SINK_SIZE,
        window_size=cache_window,
    )
    app = build_streaming_rag_graph(
        model=model,
        tokenizer=tokenizer,
        cache=cache,
        memory_store=memory_store,
    )

    input_ids = tokenizer(stream_text, return_tensors="pt").input_ids.to("cuda")
    total_tokens = input_ids.shape[1]

    initial_state = {
        "input_ids": input_ids,
        "cursor": 0,
        "chunk_size": CHUNK_SIZE,
        "evict_flush_threshold": EVICT_FLUSH_THRESHOLD,
        "eviction_strategy": eviction_strategy,
        "keep_ratio": keep_ratio_eff,
        "query": question,
        "top_k": max(1, int(top_k)),
        "nlls": [],
        "stream_elapsed_sec": 0.0,
        "retrieval_latency_ms": 0.0,
        "retrieved_context": "",
        "answer": "",
    }

    t0 = time.perf_counter()
    final_state = app.invoke(initial_state, config={"recursion_limit": 2000})
    wall_sec = time.perf_counter() - t0

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tps = (
        total_tokens / final_state["stream_elapsed_sec"]
        if final_state["stream_elapsed_sec"] > 0 else 0.0
    )
    ppl = (
        math.exp(sum(final_state["nlls"]) / len(final_state["nlls"]))
        if final_state["nlls"] else 0.0
    )
    compression = cache.total_evicted_tokens / max(1, cache.total_kept_for_rag_tokens)

    telemetry = {
        "total_stream_tokens": total_tokens,
        "kv_window_size (incl. 4 sinks)": total_window,
        "evicted_tokens": cache.total_evicted_tokens,
        "retained_in_rag_tokens": cache.total_kept_for_rag_tokens,
        "rag_compression_ratio": f"{compression:.2f}x",
        "indexed_faisss_chunks": memory_store.indexed_chunks_count,
        "retrieval_latency_ms": round(final_state["retrieval_latency_ms"], 1),
        "stream_tokens_per_sec": round(tps, 1),
        "perplexity": round(ppl, 3),
        "wall_sec": round(wall_sec, 1),
        "peak_vram_gb": f"{peak_vram_gb:.2f} / {VRAM_BUDGET_GB:.2f}",
        "vram_within_budget": bool(peak_vram_gb < VRAM_LIMIT_GB),
    }
    return final_state["answer"], telemetry, final_state["retrieved_context"]


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def load_file_to_stream(file):
    """Загружает содержимое .txt/.md файла в поле потока."""
    if file is None:
        return gr.update()
    path = file if isinstance(file, str) else getattr(file, "name", None)
    if not path:
        return gr.update()
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def build_ui():
    with gr.Blocks(title="Retrieval-Augmented StreamingLLM") as demo:
        gr.Markdown(
            "# Retrieval-Augmented StreamingLLM (LangGraph + Hybrid Salience FAISS)\n"
            "Бесконечный поток при константном окне KV-кэша: вытесненные токены "
            "архивируются в FAISS (CPU) и реинжектируются в контекст перед ответом."
        )
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Вход и управление")
                stream_box = gr.Textbox(
                    label="Text Stream",
                    value=build_sample_stream(),
                    lines=12,
                    info="Готовый демо-поток ~5 000+ токенов с 4 фактами (5/30/55/80% глубины)",
                )
                file_up = gr.File(
                    label="Или загрузите документ (.txt / .md)",
                    file_types=[".txt", ".md"],
                )
                strategy_radio = gr.Radio(
                    choices=[STRATEGY_PURE, STRATEGY_FIFO, STRATEGY_HYBRID],
                    value=STRATEGY_HYBRID,
                    label="Eviction Strategy",
                )
                window_slider = gr.Slider(
                    minimum=512, maximum=2048, value=1024, step=64,
                    label="KV Window Size (всего, включая 4 attention sinks)",
                )
                keep_slider = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.35, step=0.05,
                    label="Keep Ratio (используется только в Hybrid Salience)",
                )
                topk_slider = gr.Slider(
                    minimum=1, maximum=5, value=3, step=1,
                    label="Top-K Retrieval (FAISS)",
                )
                question_box = gr.Textbox(label="Question", value=DEFAULT_QUESTION, lines=2)
                run_btn = gr.Button("Run Stream & Answer", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Телеметрия и результат")
                answer_box = gr.Textbox(label="Model Answer", lines=6, interactive=False)
                telemetry_json = gr.JSON(label="Telemetry Dashboard")
                with gr.Accordion("Retrieved Historical Chunks (FAISS)", open=False):
                    retrieved_box = gr.Textbox(
                        label="Archived Memory (инжектировано в KV-кэш)",
                        lines=8,
                        interactive=False,
                    )

        file_up.upload(fn=load_file_to_stream, inputs=file_up, outputs=stream_box)
        run_btn.click(
            fn=run_stream,
            inputs=[stream_box, question_box, strategy_radio, window_slider, keep_slider, topk_slider],
            outputs=[answer_box, telemetry_json, retrieved_box],
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description="StreamingLLM + RAG interactive demo")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Headless-проверка: launch -> запрос -> close")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()

    load_models_once()
    demo = build_ui()

    if args.smoke_test:
        demo.launch(server_name="127.0.0.1", server_port=args.server_port,
                    prevent_thread_lock=True, quiet=True)
        print("[smoke] UI запущен headless. Прогон тестовых запросов...", flush=True)

        answer, telemetry, retrieved = run_stream(
            build_sample_stream(), DEFAULT_QUESTION, STRATEGY_HYBRID, 1024, 0.35, 3,
        )
        print(f"[smoke][HYBRID] answer: {answer[:160]}", flush=True)
        print(f"[smoke][HYBRID] telemetry: {telemetry}", flush=True)

        answer_pure, telemetry_pure, _ = run_stream(
            build_sample_stream(), DEFAULT_QUESTION, STRATEGY_PURE, 1024, 0.35, 3,
        )
        print(f"[smoke][PURE]  answer: {answer_pure[:160]}", flush=True)
        print(f"[smoke][PURE]  telemetry: {telemetry_pure}", flush=True)

        peaks = [float(t["peak_vram_gb"].split(" /")[0]) for t in (telemetry, telemetry_pure)]
        assert max(peaks) < VRAM_LIMIT_GB, f"Peak VRAM {max(peaks):.2f} GiB >= {VRAM_LIMIT_GB} GiB"
        demo.close()
        print(f"[smoke] OK: launch -> query -> close cleanly | max peak VRAM {max(peaks):.2f} GiB", flush=True)
    else:
        demo.launch(server_name="127.0.0.1", server_port=args.server_port)


if __name__ == "__main__":
    main()
