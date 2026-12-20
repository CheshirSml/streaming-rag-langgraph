import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import math
import torch
import mlflow
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

load_dotenv()  # Подхватываем HF_TOKEN из .env


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Стандартный полуповорот для RoPE в Qwen2 / Llama."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_shift(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Сдвигает запеченные RoPE-позиции ключей k на заданный угол (cos, sin)."""
    # cos, sin: [1, seq_len, head_dim] -> [1, 1, seq_len, head_dim]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (k * cos) + (rotate_half(k) * sin)


class StreamingKVCache(DynamicCache):
    """
    Кастомный KV-кэш в стиле StreamingLLM (Attention Sinks + Sliding Window + RoPE Shift).
    """
    def __init__(self, rotary_emb, sink_size: int = 4, window_size: int = 1020):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.sink_size = sink_size
        self.window_size = window_size
        self.max_cache_len = sink_size + window_size
        self.token_ids_in_cache: list[int] = []
        self.evicted_chunks_ids: list[list[int]] = []

    def track_tokens(self, new_input_ids: torch.Tensor):
        """Отслеживает актуальные token_id в кэше и перехватывает вытесняемые."""
        new_ids = new_input_ids[0].tolist()
        self.token_ids_in_cache.extend(new_ids)

        if len(self.token_ids_in_cache) > self.max_cache_len:
            overflow = len(self.token_ids_in_cache) - self.max_cache_len
            evicted = self.token_ids_in_cache[self.sink_size : self.sink_size + overflow]
            self.evicted_chunks_ids.append(evicted)
            self.token_ids_in_cache = (
                self.token_ids_in_cache[: self.sink_size]
                + self.token_ids_in_cache[self.sink_size + overflow :]
            )

    def evict_kv_tensors(self):
        """Обрезает keys/values в VRAM и пересчитывает RoPE-позиции для сдвинутого окна."""
        for layer in self.layers:
            if layer.keys is None:
                continue
            seq_len = layer.keys.shape[-2]
            if seq_len > self.max_cache_len:
                shift = seq_len - self.max_cache_len

                sinks_k = layer.keys[:, :, : self.sink_size, :]
                recent_k = layer.keys[:, :, -self.window_size :, :]

                # Сдвигаем RoPE у оставшихся recent_k на `-shift` позиций назад,
                # чтобы их позиции снова стали [sink_size .. max_cache_len - 1]
                shift_positions = torch.full(
                    (1, self.window_size),
                    -shift,
                    device=recent_k.device,
                    dtype=torch.long,
                )
                cos, sin = self.rotary_emb(recent_k, shift_positions)
                recent_k_shifted = apply_rope_shift(recent_k, cos, sin)

                layer.keys = torch.cat([sinks_k, recent_k_shifted], dim=-2)

                sinks_v = layer.values[:, :, : self.sink_size, :]
                recent_v = layer.values[:, :, -self.window_size :, :]
                layer.values = torch.cat([sinks_v, recent_v], dim=-2)


def build_needle_dataset(needle: str, filler_repeats: int = 120) -> str:
    """Формирует длинный поток текста (~4500+ токенов) с фактом в самом начале."""
    filler_paragraph = (
        "In distributed systems and neural network optimization, memory bandwidth "
        "often becomes the primary bottleneck during autoregressive decoding. "
        "Managing key-value states efficiently allows models to process long streams "
        "without exhausting GPU video memory. "
    )
    return f"IMPORTANT ARCHIVE RECORD: {needle}\n\n" + (filler_paragraph * filler_repeats)


@torch.no_grad()
def run_baseline_experiment(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    sink_size: int = 4,
    window_size: int = 1020,
    chunk_size: int = 256,
    filler_repeats: int = 120,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "CUDA GPU не обнаружена! Проверьте установку PyTorch."

    mlflow.set_experiment("EfficientML_StreamingLLM_RAG")

    with mlflow.start_run(run_name="Baseline_1_Pure_StreamingLLM_RoPE_Fixed"):
        mlflow.log_params({
            "model_name": model_name,
            "dtype": "bfloat16",
            "sink_size": sink_size,
            "window_size": window_size,
            "max_cache_len": sink_size + window_size,
            "chunk_size": chunk_size,
            "rag_enabled": False,
        })

        print(f"[1/4] Загрузка модели {model_name} в bfloat16...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="cuda",
            use_kernels=False,
            attn_implementation="eager",
        )
        model.eval()

        torch.cuda.reset_peak_memory_stats()

        secret_fact = "The secret authorization passkey for Project Chronos is 'OMEGA-7492-BLUE'."
        question = "\n\nQuestion: What is the exact secret authorization passkey for Project Chronos?\nAnswer:"
        text_stream = build_needle_dataset(secret_fact, filler_repeats=filler_repeats)

        input_ids = tokenizer(text_stream, return_tensors="pt").input_ids.to(device)
        total_tokens = input_ids.shape[1]
        print(f"[2/4] Длина входного потока: {total_tokens} токенов (Окно кэша: {sink_size + window_size}).")
        mlflow.log_param("total_stream_tokens", total_tokens)

        cache = StreamingKVCache(
            rotary_emb=model.model.rotary_emb,
            sink_size=sink_size,
            window_size=window_size,
        )
        nlls = []

        start_time = time.perf_counter()

        # [3/4] Потоковый прогон текста по чанкам (Streaming Prefill)
        for start_idx in range(0, total_tokens, chunk_size):
            chunk_ids = input_ids[:, start_idx : start_idx + chunk_size]
            cache_len = cache.get_seq_length()

            position_ids = torch.arange(
                cache_len, cache_len + chunk_ids.shape[1], device=device
            ).unsqueeze(0)

            outputs = model(
                input_ids=chunk_ids,
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
            )

            if chunk_ids.shape[1] > 1:
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = chunk_ids[:, 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                nlls.append(loss.item())

            cache.track_tokens(chunk_ids)
            cache.evict_kv_tensors()

        stream_time = time.perf_counter() - start_time
        tokens_per_sec = total_tokens / stream_time
        perplexity = math.exp(sum(nlls) / len(nlls))
        evicted_total = sum(len(c) for c in cache.evicted_chunks_ids)

        print(f"[3/4] Поток обработан за {stream_time:.2f} сек ({tokens_per_sec:.1f} tok/s).")
        print(f"      Perplexity: {perplexity:.2f} | Вытеснено из кэша: {evicted_total} токенов.")

        # [4/4] Задаем вопрос по вытесненному началу текста (ожидаем осмысленный отказ без RAG)
        q_ids = tokenizer(question, return_tensors="pt").input_ids.to(device)
        generated_ids = []
        curr_input = q_ids

        for _ in range(45):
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
            generated_ids.append(next_token.item())
            curr_input = next_token

            if next_token.item() == tokenizer.eos_token_id:
                break

        answer_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        needle_found = 1.0 if "OMEGA-7492-BLUE" in answer_text else 0.0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        print(f"\n[4/4] Ответ модели без RAG: {answer_text}")
        print(f"      Ключ найден: {bool(needle_found)} | Пик VRAM: {peak_vram_gb:.2f} ГБ")

        mlflow.log_metrics({
            "peak_vram_gb": round(peak_vram_gb, 3),
            "stream_tokens_per_sec": round(tokens_per_sec, 2),
            "perplexity": round(perplexity, 3),
            "evicted_tokens_count": evicted_total,
            "needle_accuracy": needle_found,
        })
        mlflow.log_text(answer_text, "model_answer_baseline.txt")


if __name__ == "__main__":
    run_baseline_experiment()
