import time
from typing import TypedDict, Literal
import torch
from langgraph.graph import StateGraph, END

from src.cache.streaming_cache import StreamingKVCache


class StreamingRAGState(TypedDict):
    """Состояние графа LangGraph для бесконечного потока с RAG-памятью."""
    input_ids: torch.Tensor
    cursor: int
    chunk_size: int
    evict_flush_threshold: int
    eviction_strategy: Literal["FIFO", "ATTENTION_GUIDED"]
    keep_ratio: float
    query: str
    top_k: int

    # Накапливаемые метрики и результаты
    nlls: list[float]
    stream_elapsed_sec: float
    retrieval_latency_ms: float
    retrieved_context: str
    answer: str


def build_streaming_rag_graph(
    model,
    tokenizer,
    cache: StreamingKVCache,
    memory_store,
):
    """Собирает и компилирует StateGraph на базе LangGraph.

    memory_store: EvictedMemoryStore (FIFO / Hybrid Salience) либо любой объект
    с тем же интерфейсом (indexed_chunks_count, add_evicted_tokens, retrieve) —
    например, no-op заглушка для режима Pure StreamingLLM в app.py.
    """
    device = next(model.parameters()).device

    # Контейнер для захвата attention weights только последнего слоя через hook
    latest_attn = {"weights": None}

    def last_layer_attn_hook(module, args, output):
        # В Qwen2Attention при output_attentions=True output — кортеж (attn_output, attn_weights)
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            latest_attn["weights"] = output[1]

    @torch.no_grad()
    def stream_ingest(state: StreamingRAGState) -> dict:
        t0 = time.perf_counter()
        input_ids = state["input_ids"]
        cursor = state["cursor"]
        chunk_size = state["chunk_size"]
        total_tokens = input_ids.shape[1]
        use_salience = state["eviction_strategy"] == "ATTENTION_GUIDED"

        chunk_ids = input_ids[:, cursor : cursor + chunk_size]
        cache_len = cache.get_seq_length()

        position_ids = torch.arange(
            cache_len, cache_len + chunk_ids.shape[1], device=device
        ).unsqueeze(0)

        hook_handle = None
        if use_salience:
            latest_attn["weights"] = None
            hook_handle = model.model.layers[-1].self_attn.register_forward_hook(
                last_layer_attn_hook
            )

        try:
            outputs = model(
                input_ids=chunk_ids,
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
                output_attentions=use_salience,
            )
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        nlls = list(state["nlls"])
        token_nlls: list[float] | None = None
        if chunk_ids.shape[1] > 1:
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = chunk_ids[:, 1:].contiguous()
            # Per-token surprise (NLL): тот же тензор логитов, нулевая доп. стоимость
            # относительно уже вычисляемого chunk-level loss
            per_token_nll = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            )
            chunk_mean_nll = per_token_nll.mean().item()
            nlls.append(chunk_mean_nll)
            # Токен 0 чанка предсказан предыдущим шагом стрима; даём ему нейтральное
            # среднее по чанку, чтобы трекер NLL остался выровнен с token_ids.
            token_nlls = [chunk_mean_nll] + per_token_nll.tolist()

        # Сначала добавляем новые токены в трекер, затем обновляем их attention-важность и вытесняем
        cache.track_tokens(chunk_ids, token_nlls=token_nlls)
        if use_salience:
            cache.update_salience_scores(latest_attn["weights"])
            latest_attn["weights"] = None
            # Освобождаем временные буферы внимания всех слоев из outputs
            del outputs

        cache.evict_kv_tensors()

        elapsed = state["stream_elapsed_sec"] + (time.perf_counter() - t0)
        new_cursor = min(cursor + chunk_size, total_tokens)

        return {
            "cursor": new_cursor,
            "nlls": nlls,
            "stream_elapsed_sec": elapsed,
        }

    def evict_to_rag(state: StreamingRAGState) -> dict:
        evicted_ids = cache.pop_evicted_tokens(
            strategy=state["eviction_strategy"],
            keep_ratio=state["keep_ratio"],
        )
        if evicted_ids:
            memory_store.add_evicted_tokens(evicted_ids)
        return {}

    @torch.no_grad()
    def retrieve_and_inject(state: StreamingRAGState) -> dict:
        query = state["query"]
        top_k = state["top_k"]

        retrieved_text, latency_ms = memory_store.retrieve(query=query, top_k=top_k)

        if retrieved_text:
            # Оборачиваем в ChatML system-блок, чтобы Qwen2.5-Instruct воспринимал
            # вшитые в KV-кэш токены как активный системный контекст диалога
            memory_prompt = (
                f"\n<|im_start|>system\n"
                f"Retrieved Historical Memory:\n{retrieved_text}<|im_end|>\n"
            )
            retrieved_ids = tokenizer(
                memory_prompt, return_tensors="pt", add_special_tokens=False
            ).input_ids.to(device)

            cache.inject_retrieved_context(model=model, retrieved_ids=retrieved_ids)

        return {
            "retrieved_context": retrieved_text,
            "retrieval_latency_ms": latency_ms,
        }

    @torch.no_grad()
    def generate_response(state: StreamingRAGState) -> dict:
        chat_prompt = (
            f"<|im_start|>user\n"
            f"Using the Retrieved Historical Memory in your context, answer the question concisely and verbatim.\n"
            f"Question: {state['query']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        q_ids = tokenizer(
            chat_prompt, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)

        generated_ids = []
        curr_input = q_ids

        for _ in range(60):
            cache_len = cache.get_seq_length()
            pos_ids = torch.arange(
                cache_len, cache_len + curr_input.shape[1], device=device
            ).unsqueeze(0)

            out = model(
                input_ids=curr_input,
                position_ids=pos_ids,
                cache=cache,
                use_cache=True,
            )
            cache.track_tokens(curr_input)
            cache.evict_kv_tensors()

            next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            if next_token.item() == tokenizer.eos_token_id:
                break
            generated_ids.append(next_token.item())
            curr_input = next_token

        answer_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return {"answer": answer_text}


    def route_after_ingest(
        state: StreamingRAGState,
    ) -> Literal["evict_to_rag", "stream_ingest", "retrieve_and_inject"]:
        stream_finished = state["cursor"] >= state["input_ids"].shape[1]
        buffered_count = len(cache.evicted_buffer_ids)

        if buffered_count >= state["evict_flush_threshold"] or (stream_finished and buffered_count > 0):
            return "evict_to_rag"
        if not stream_finished:
            return "stream_ingest"
        return "retrieve_and_inject"

    def route_after_evict(
        state: StreamingRAGState,
    ) -> Literal["stream_ingest", "retrieve_and_inject"]:
        if state["cursor"] < state["input_ids"].shape[1]:
            return "stream_ingest"
        return "retrieve_and_inject"

    workflow = StateGraph(StreamingRAGState)
    workflow.add_node("stream_ingest", stream_ingest)
    workflow.add_node("evict_to_rag", evict_to_rag)
    workflow.add_node("retrieve_and_inject", retrieve_and_inject)
    workflow.add_node("generate_response", generate_response)

    workflow.set_entry_point("stream_ingest")
    workflow.add_conditional_edges("stream_ingest", route_after_ingest)
    workflow.add_conditional_edges("evict_to_rag", route_after_evict)
    workflow.add_edge("retrieve_and_inject", "generate_response")
    workflow.add_edge("generate_response", END)

    return workflow.compile()

