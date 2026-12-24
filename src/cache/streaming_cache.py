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
    с гибридной оценкой важности токенов (Hybrid Salience):
      1) каузально-нормированное long-range attention последнего слоя (EMA);
      2) per-token surprise (cross-entropy/NLL при префилле).
    Фьюжн скоров выполняется в pop_evicted_tokens при ATTENTION_GUIDED-стратегии.
    """

    def __init__(
        self,
        rotary_emb,
        sink_size: int = 4,
        window_size: int = 1020,
        local_dist_threshold: int = 16,
    ):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.sink_size = sink_size
        self.window_size = window_size
        self.max_cache_len = sink_size + window_size
        # Дистанция (query_pos - key_pos) <= threshold считается локальной
        # диагональю и не учитывается в retrieval-внимании
        self.local_dist_threshold = local_dist_threshold

        # Три параллельных трекера, выровненных по индексам кэша
        self.token_ids_in_cache: list[int] = []
        self.token_scores_in_cache: list[float] = []  # EMA long-range attention
        self.token_nll_in_cache: list[float] = []     # per-token surprise (CE)

        # Буфер вытесненного (id + оба скора) до отправки в FAISS
        self.evicted_buffer_ids: list[int] = []
        self.evicted_buffer_scores: list[float] = []
        self.evicted_buffer_nlls: list[float] = []

        self.total_evicted_tokens: int = 0
        self.total_kept_for_rag_tokens: int = 0

    def update_salience_scores(self, attn_weights: torch.Tensor | None):
        """
        Обновляет EMA-скор важности на основе весов внимания последнего слоя.

        Отличия от наивного mean-attention:
          - Каузальная нормировка: каждый ключ j делится на РЕАЛЬНОЕ число
            запросов текущего шага, обратившихся к нему (снимает занижение
            ключей в начале prefill-чанка).
          - Локальная диагональ (дистанция <= local_dist_threshold) отброшена:
            остаётся только длинно-диапазонное retrieval-внимание.
          - Ключи, к которым на шаге не было ни одного long-range запроса,
            получают скор 0.0 (далее накапливают EMA на следующих шагах).

        attn_weights: [batch, num_heads, q_len, kv_len]
        """
        if attn_weights is None or not self.token_scores_in_cache:
            return

        attn = attn_weights.detach().float()  # [b, h, q, kv]
        batch, heads, q_len, kv_len = attn.shape
        kv_base = kv_len - q_len
        device = attn.device

        q_pos = torch.arange(kv_base, kv_len, device=device, dtype=torch.float32)
        k_pos = torch.arange(kv_len, device=device, dtype=torch.float32)
        dist = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)  # [q, kv]

        # Маска длинно-диапазонного (каузального) внимания
        long_range = (dist > self.local_dist_threshold).float()  # [q, kv]
        lr_counts = long_range.sum(dim=0)  # число long-range запросов к ключу j

        lr_sum = (attn * long_range).sum(dim=(0, 1, 2))  # [kv]
        denom = (lr_counts * batch * heads).clamp(min=1.0)
        lr_mean = torch.where(lr_counts > 0, lr_sum / denom, torch.zeros_like(lr_sum))

        new_scores = lr_mean.detach().cpu().tolist()
        usable_len = min(len(new_scores), len(self.token_scores_in_cache))
        for i in range(usable_len):
            # Экспоненциальное скользящее среднее важности за время жизни в окне
            self.token_scores_in_cache[i] = (
                0.7 * self.token_scores_in_cache[i] + 0.3 * new_scores[i]
            )

    def track_tokens(self, new_input_ids: torch.Tensor, token_nlls: list[float] | None = None):
        """Отслеживает token_ids, attention-скоры и per-token NLL; перехватывает вытесняемые.

        token_nlls: surprise-скоры длиной len(new_ids). Для чанков префилла это
        cross-entropy токенов 1..L-1 плюс нейтральное среднее для токена 0
        (его предсказание было в предыдущем шаге стрима).
        """
        new_ids = new_input_ids[0].tolist()
        self.token_ids_in_cache.extend(new_ids)
        self.token_scores_in_cache.extend([0.0] * len(new_ids))
        if token_nlls is not None and len(token_nlls) == len(new_ids):
            self.token_nll_in_cache.extend([float(x) for x in token_nlls])
        else:
            self.token_nll_in_cache.extend([0.0] * len(new_ids))

        if len(self.token_ids_in_cache) > self.max_cache_len:
            overflow = len(self.token_ids_in_cache) - self.max_cache_len
            lo = self.sink_size
            hi = self.sink_size + overflow

            self.evicted_buffer_ids.extend(self.token_ids_in_cache[lo:hi])
            self.evicted_buffer_scores.extend(self.token_scores_in_cache[lo:hi])
            self.evicted_buffer_nlls.extend(self.token_nll_in_cache[lo:hi])
            self.total_evicted_tokens += overflow

            self.token_ids_in_cache = (
                self.token_ids_in_cache[:lo] + self.token_ids_in_cache[hi:]
            )
            self.token_scores_in_cache = (
                self.token_scores_in_cache[:lo] + self.token_scores_in_cache[hi:]
            )
            self.token_nll_in_cache = (
                self.token_nll_in_cache[:lo] + self.token_nll_in_cache[hi:]
            )

    @staticmethod
    def _minmax(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            return [0.0] * len(values)
        return [(x - lo) / (hi - lo) for x in values]

    def pop_evicted_tokens(
        self,
        strategy: str = "FIFO",
        keep_ratio: float = 0.35,
        sub_block_size: int = 64,
        nll_weight: float = 0.6,
    ) -> list[int]:
        """
        Забирает вытесненные токены для отправки в FAISS.
        - FIFO: возвращает все вытесненные токены (сжатия нет).
        - ATTENTION_GUIDED: гибридный скор на уровне микроблоков sub_block_size:
              hybrid = (1 - nll_weight) * norm_attn + nll_weight * norm_nll,
          где norm_attn/norm_nll - min-max нормировка attention-EMA и surprise
          по всему вытесненному буферу. Оставляем топ keep_ratio блоков,
          возвращая выжившие в хронологическом порядке.
        """
        if not self.evicted_buffer_ids:
            return []

        ids = list(self.evicted_buffer_ids)
        scores = list(self.evicted_buffer_scores)
        nlls = list(self.evicted_buffer_nlls)
        self.evicted_buffer_ids.clear()
        self.evicted_buffer_scores.clear()
        self.evicted_buffer_nlls.clear()

        if strategy != "ATTENTION_GUIDED" or len(ids) <= sub_block_size:
            self.total_kept_for_rag_tokens += len(ids)
            return ids

        norm_attn = self._minmax(scores)
        norm_nll = self._minmax(nlls)
        hybrid = [
            (1.0 - nll_weight) * a + nll_weight * n
            for a, n in zip(norm_attn, norm_nll)
        ]

        # Разбиваем вытесненный буфер на микроблоки и оцениваем их информативность
        blocks = []
        for start in range(0, len(hybrid), sub_block_size):
            block_scores = hybrid[start : start + sub_block_size]
            avg_score = sum(block_scores) / max(1, len(block_scores))
            blocks.append((start, avg_score))

        # Сортируем по важности, определяем порог топ-N блоков, но возвращаем в хронологическом порядке
        num_to_keep = max(1, int(len(blocks) * keep_ratio))
        top_starts = {
            b[0] for b in sorted(blocks, key=lambda x: x[1], reverse=True)[:num_to_keep]
        }

        filtered_ids: list[int] = []
        for start, _avg in blocks:  # blocks уже в хронологии
            if start in top_starts:
                filtered_ids.extend(ids[start : start + sub_block_size])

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
            self.token_nll_in_cache = (
                self.token_nll_in_cache[: self.sink_size]
                + (self.token_nll_in_cache[-keep_recent:] if keep_recent > 0 else [])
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
        self.token_nll_in_cache.extend([0.0] * rag_len)
