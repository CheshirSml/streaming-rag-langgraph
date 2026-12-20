import torch
from transformers.cache_utils import DynamicCache


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Стандартный полуповорот для RoPE в Qwen2 / Llama."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_shift(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Сдвигает запеченные RoPE-позиции ключей k на заданный угол (cos, sin)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (k * cos) + (rotate_half(k) * sin)


class StreamingKVCache(DynamicCache):
    """
    KV-кэш в стиле StreamingLLM (Attention Sinks + Sliding Window + RoPE Shift)
    с трекингом важности токенов (Attention Salience) для умного вытеснения в RAG.
    """

    def __init__(self, rotary_emb, sink_size: int = 4, window_size: int = 1020):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.sink_size = sink_size
        self.window_size = window_size
        self.max_cache_len = sink_size + window_size

        self.token_ids_in_cache: list[int] = []
        self.token_scores_in_cache: list[float] = []

        self.evicted_buffer_ids: list[int] = []
        self.evicted_buffer_scores: list[float] = []

        self.total_evicted_tokens: int = 0
        self.total_kept_for_rag_tokens: int = 0

    def update_salience_scores(self, attn_weights: torch.Tensor | None):
        """
        Обновляет оценки важности токенов в кэше на основе весов внимания последнего слоя.
        attn_weights: [batch, num_heads, q_len, kv_len]
        """
        if attn_weights is None or not self.token_scores_in_cache:
            return

        # Усредняем внимание по батчу, головам и запросам текущего чанка -> [kv_len]
        # Используем log-масштабирование, чтобы сгладить пики внимания на sink-токенах
        mean_attn = attn_weights.float().mean(dim=(0, 1, 2)).detach().cpu().tolist()
        usable_len = min(len(mean_attn), len(self.token_scores_in_cache))

        for i in range(usable_len):
            # Экспоненциальное скользящее среднее важности токена за время жизни в окне
            self.token_scores_in_cache[i] = 0.7 * self.token_scores_in_cache[i] + 0.3 * mean_attn[i]

    def track_tokens(self, new_input_ids: torch.Tensor):
        """Отслеживает актуальные token_id в кэше и перехватывает вытесняемые вместе со скорами."""
        new_ids = new_input_ids[0].tolist()
        self.token_ids_in_cache.extend(new_ids)
        # Инициализируем базовый скор для новых токенов
        self.token_scores_in_cache.extend([0.0] * len(new_ids))

        if len(self.token_ids_in_cache) > self.max_cache_len:
            overflow = len(self.token_ids_in_cache) - self.max_cache_len
            evicted_ids = self.token_ids_in_cache[self.sink_size : self.sink_size + overflow]
            evicted_scores = self.token_scores_in_cache[self.sink_size : self.sink_size + overflow]

            self.evicted_buffer_ids.extend(evicted_ids)
            self.evicted_buffer_scores.extend(evicted_scores)
            self.total_evicted_tokens += len(evicted_ids)

            self.token_ids_in_cache = (
                self.token_ids_in_cache[: self.sink_size]
                + self.token_ids_in_cache[self.sink_size + overflow :]
            )
            self.token_scores_in_cache = (
                self.token_scores_in_cache[: self.sink_size]
                + self.token_scores_in_cache[self.sink_size + overflow :]
            )

    def pop_evicted_tokens(
        self,
        strategy: str = "FIFO",
        keep_ratio: float = 0.35,
        sub_block_size: int = 64,
    ) -> list[int]:
        """
        Забирает вытесненные токены для отправки в FAISS.
        - FIFO: возвращает все вытесненные токены.
        - ATTENTION_GUIDED: разбивает буфер на блоки по `sub_block_size` и оставляет
          только топ `keep_ratio` блоков с наивысшим средним attention score.
        """
        if not self.evicted_buffer_ids:
            return []

        ids = list(self.evicted_buffer_ids)
        scores = list(self.evicted_buffer_scores)
        self.evicted_buffer_ids.clear()
        self.evicted_buffer_scores.clear()

        if strategy != "ATTENTION_GUIDED" or len(ids) <= sub_block_size:
            self.total_kept_for_rag_tokens += len(ids)
            return ids

        # Разбиваем вытесненный буфер на микроблоки и оцениваем их информативность
        blocks = []
        for start in range(0, len(ids), sub_block_size):
            block_ids = ids[start : start + sub_block_size]
            block_scores = scores[start : start + sub_block_size]
            avg_score = sum(block_scores) / max(1, len(block_scores))
            blocks.append((start, avg_score, block_ids))

        # Сортируем по важности, определяем порог топ-N блоков, но возвращаем в хронологическом порядке
        num_to_keep = max(1, int(len(blocks) * keep_ratio))
        top_starts = {
            b[0] for b in sorted(blocks, key=lambda x: x[1], reverse=True)[:num_to_keep]
        }

        filtered_ids: list[int] = []
        for start, _, block_ids in blocks:
            if start in top_starts:
                filtered_ids.extend(block_ids)

        self.total_kept_for_rag_tokens += len(filtered_ids)
        return filtered_ids

    def evict_kv_tensors(self):
        """Обрезает keys/values в VRAM до max_cache_len и сдвигает RoPE-позиции окна."""
        for layer in self.layers:
            if layer.keys is None:
                continue
            seq_len = layer.keys.shape[-2]
            if seq_len > self.max_cache_len:
                shift = seq_len - self.max_cache_len

                sinks_k = layer.keys[:, :, : self.sink_size, :]
                recent_k = layer.keys[:, :, -self.window_size :, :]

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

    @torch.no_grad()
    def inject_retrieved_context(self, model, retrieved_ids: torch.Tensor):
        """
        Вставляет KV-состояния найденных из RAG токенов в конец активного окна
        (непосредственно перед вопросом пользователя), сохраняя Attention Sinks
        и сдвигая старое окно влево с пересчетом RoPE.
        """
        if retrieved_ids.numel() == 0 or len(self.layers) == 0 or self.layers[0].keys is None:
            return

        max_rag_tokens = self.window_size // 2
        if retrieved_ids.shape[1] > max_rag_tokens:
            retrieved_ids = retrieved_ids[:, :max_rag_tokens]

        rag_len = retrieved_ids.shape[1]
        curr_seq_len = self.get_seq_length()
        target_keep_len = self.max_cache_len - rag_len

        # Если текущее окно + RAG превышают max_cache_len, освобождаем место слева (сразу после Sinks)
        if curr_seq_len > target_keep_len:
            overflow = curr_seq_len - target_keep_len
            keep_recent = max(0, target_keep_len - self.sink_size)

            for layer in self.layers:
                sinks_k = layer.keys[:, :, : self.sink_size, :]
                recent_k = layer.keys[:, :, -keep_recent:, :] if keep_recent > 0 else layer.keys[:, :, :0, :]

                if keep_recent > 0:
                    shift_positions = torch.full(
                        (1, keep_recent),
                        -overflow,
                        device=recent_k.device,
                        dtype=torch.long,
                    )
                    cos, sin = self.rotary_emb(recent_k, shift_positions)
                    recent_k = apply_rope_shift(recent_k, cos, sin)

                layer.keys = torch.cat([sinks_k, recent_k], dim=-2)

                sinks_v = layer.values[:, :, : self.sink_size, :]
                recent_v = layer.values[:, :, -keep_recent:, :] if keep_recent > 0 else layer.values[:, :, :0, :]
                layer.values = torch.cat([sinks_v, recent_v], dim=-2)

            self.token_ids_in_cache = (
                self.token_ids_in_cache[: self.sink_size]
                + (self.token_ids_in_cache[-keep_recent:] if keep_recent > 0 else [])
            )
            self.token_scores_in_cache = (
                self.token_scores_in_cache[: self.sink_size]
                + (self.token_scores_in_cache[-keep_recent:] if keep_recent > 0 else [])
            )

        # Прогоняем retrieved_ids в конец освобожденного окна на непрерывных позициях
        new_cache_len = self.get_seq_length()
        rag_pos_ids = torch.arange(
            new_cache_len,
            new_cache_len + rag_len,
            device=retrieved_ids.device,
        ).unsqueeze(0)

        model(
            input_ids=retrieved_ids,
            position_ids=rag_pos_ids,
            cache=self,
            use_cache=True,
        )
        self.token_ids_in_cache.extend(retrieved_ids[0].tolist())
        self.token_scores_in_cache.extend([1.0] * rag_len)


