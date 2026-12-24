# Retrieval-Augmented StreamingLLM with LangGraph

> **Project Context:** Implementation of **Project 6 (Retrieval-Augmented StreamingLLM)** from the [MIT EfficientML.ai](https://efficientml.ai) course.  
> **Goal:** Overcome the "middle-context amnesia" of StreamingLLM by offloading evicted KV-cache tokens into a vector store (FAISS) and dynamically retrieving relevant historical chunks back into the active attention window via a stateful **LangGraph** workflow.

---

## 🏆 Final Benchmark Results (30k-Token Multi-Needle Stress Test)

Three needle facts hidden at **5% / 35% / 70%** of a **30,047-token** stream, KV window **1024 tokens** (~30× smaller than the document), `Qwen2.5-3B-Instruct` in bfloat16, NVIDIA RTX 3050 (8 GB). All numbers are verified MLflow runs (experiment `EfficientML_StreamingLLM_RAG`).

| Architecture | Needle Accuracy | FAISS Chunks | Compression | Retrieval | Stream | Peak VRAM |
|---|---|---|---|---|---|---|
| Pure StreamingLLM (no RAG)¹ | `0.00 (0/3)` | — | — | — | 717 tok/s | 5.95 GB |
| + LangGraph FAISS (**FIFO**) | `1.00 (3/3)` | 569 | 1.00× | 16.1 ms | 1543 tok/s | 5.94 GB |
| + LangGraph FAISS (Attention-Guided v1, raw attn EMA) | `0.33 (1/3)` | 171 | 3.99× | 16.7 ms | 790 tok/s | 6.29 GB |
| + LangGraph FAISS (**Hybrid Salience v2** = causal long-range attention + per-token NLL) | **`1.00 (3/3)`** | **171** | **3.99×** | 16.8 ms | 1525 tok/s | **6.29 GB** |

**Takeaway:** Hybrid Salience keeps **full retrieval accuracy at 4× RAG memory compression** (171 vs 569 indexed chunks) within the 6.3 GB VRAM budget. Rare factual tokens (per-token NLL spikes of 6–10+) separate cleanly from highly predictable filler (~0.02) where raw mean attention cannot.

¹ *Pure StreamingLLM baseline measured on the 4.6k-token Phase 1 needle test (`Baseline_1_Pure_StreamingLLM_RoPE_Fixed`); at 30k the accuracy stays 0.00 by design — everything beyond the 1024-token window is evicted and unrecoverable without RAG.*

---

## 🤖 AI Assistant Context & Constraints (For Hermes / Coding Agents)

When assisting with code generation, refactoring, or debugging in this repository, strictly adhere to the following hardware, architectural, and tooling constraints:

1. **Target Hardware & OS:**
   - **OS:** Windows 10 Pro (use cross-platform `pathlib.Path` and avoid POSIX-only shell assumptions).
   - **GPU:** NVIDIA GeForce RTX 3050 (**8 GB VRAM** strict ceiling, CUDA 13.0).
   - **Memory Budget Rule:** Keep peak VRAM usage **under 7.0 GB** to leave ~1.0–1.5 GB headroom for Windows OS and PyTorch allocator spikes.
   - **Offloading Policy:** Run the primary LLM (`Qwen/Qwen2.5-3B-Instruct` in `torch.bfloat16`, ~6.2 GB VRAM) on `cuda`. Keep embedding models (`BAAI/bge-small-en-v1.5`) and `FAISS` vector indices on **CPU** to preserve VRAM for KV-cache and attention tensors.

2. **Core Tech Stack:**
   - **Inference & Cache:** PyTorch, HuggingFace `transformers` (`DynamicCache` subclassing with manual RoPE `position_ids` alignment).
   - **Orchestration:** `LangGraph` (`StateGraph` managing `stream_ingest` -> `evict_to_rag` -> `retrieve_and_inject` -> `generate_response`).
   - **Vector Store / Embeddings:** `langchain-huggingface`, `faiss-cpu`.
   - **Experiment Tracking:** `MLflow` — every runnable **experiment/benchmark** script must log hyperparameters, peak VRAM, tokens/sec, perplexity, and needle accuracy. The interactive demo (`app.py`) computes telemetry in-process without polluting MLflow.
   - **Demo UI:** `Gradio` (`app.py`), models loaded once as a global singleton.

3. **Key Architectural Invariants (Do Not Break):**
   - **Attention Sinks:** Always preserve the first `sink_size` (default `4`) tokens at the beginning of the KV-cache (`key_cache[:, :, :sink_size, :]`).
   - **Positional Embeddings (RoPE):** When evicting tokens or injecting retrieved RAG chunks into the active KV-cache, `position_ids` must remain contiguous (`0 .. current_cache_len - 1`) inside the attention window — never pass raw global stream offsets directly into RoPE after eviction.
   - **No Heavy Quantization on Local Baseline:** Prefer `bfloat16` on `Qwen2.5-3B-Instruct` over 4-bit `bitsandbytes` locally so raw attention weights remain cleanly accessible for attention-guided eviction.
   - **transformers >= 5.0 API:** `DynamicCache` stores tensors inside `self.layers[i].keys` and `self.layers[i].values` (not `key_cache/value_cache`), and the model forward expects `cache=cache` instead of `past_key_values=cache`.

---

## 🏗 System Architecture

```text
[Infinite Text Stream]
         │
         ▼
┌─────────────────────┐      Cache > (Sink + Window)      ┌───────────────────────┐
│  LangGraph Node 1:  │ ────────────────────────────────► │  LangGraph Node 2:    │
│  stream_ingest      │   (Evicted Token IDs Buffer)      │  evict_to_rag         │
│  (Qwen2.5-3B +      │                                   │  (Decode -> Chunk ->  │
│   StreamingKVCache) │                                   │   Embed -> FAISS CPU) │
└─────────────────────┘                                   └───────────────────────┘
         │                                                            │
    User Query                                                   Vector Index
         │                                                            │
         ▼                                                            ▼
┌─────────────────────┐      Top-K Historical Chunks      ┌───────────────────────┐
│  LangGraph Node 4:  │ ◄──────────────────────────────── │  LangGraph Node 3:    │
│  generate_response  │   (Hybrid Salience filtering)     │  retrieve_and_inject  │
└─────────────────────┘                                   └───────────────────────┘
```

**Hybrid Salience (eviction → FAISS filter):** evicted micro-blocks (64 tokens) are scored by
`hybrid = 0.4 · norm(long-range attention) + 0.6 · norm(per-token NLL)`; only the top `keep_ratio`
fraction is embedded and indexed, giving 4× memory compression at no accuracy loss.

---

## 📁 Repository Structure

```text
streaming-rag-langgraph/
├── src/
│   ├── cache/
│   │   └── streaming_cache.py    # StreamingKVCache: sinks + sliding window + RoPE shift,
│   │                             #   hybrid salience tracking, retrieved-context injection
│   ├── memory/
│   │   └── vector_store.py       # EvictedMemoryStore: CPU FAISS + bge-small-en-v1.5,
│   │                             #   decode → chunk → embed → index / top-K retrieval
│   ├── graph/
│   │   └── workflow.py           # LangGraph StateGraph: stream_ingest → evict_to_rag →
│   │                             #   retrieve_and_inject → generate_response (ChatML)
│   └── eval/                     # (reserved for a scaled multi-needle eval runner)
├── app.py                        # Interactive Gradio demo (live telemetry, 3 strategies)
├── baseline_streaming.py         # Phase 1 standalone script (Pure StreamingLLM + MLflow)
├── run_rag_experiment.py         # FIFO vs Attention-Guided comparison suite (4.6k needle)
├── stress_test_multineedle.py    # Phase 4: 30k-token 3-needle stress test (+ MLflow)
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Quickstart (Windows 10 / PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate.ps1

# 2. Install PyTorch with CUDA support first (CUDA 13.x wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Run Phase 1 Baseline (Pure StreamingLLM without RAG)
python baseline_streaming.py

# 5. Launch MLflow UI to inspect VRAM, throughput, and accuracy metrics
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Interactive Demo (`app.py`)

```powershell
python app.py            # opens http://127.0.0.1:7860
```

- **Left column:** pre-populated ~5,000+ token multi-fact sample stream (or upload `.txt`/`.md`), eviction strategy selector (`Pure StreamingLLM` / `FIFO` / `Hybrid Salience`), sliders for KV window size (512–2048), keep ratio (0.1–1.0) and top-K (1–5), question box.
- **Right column:** model answer, live telemetry dashboard (stream tokens vs window, evicted vs retained with compression ratio, FAISS chunks, retrieval latency, tok/s, perplexity, peak VRAM vs the 8 GB budget), and the exact FAISS chunks injected into the KV-cache.
- Models load **once** at startup (global singleton); every run resets peak VRAM stats and stays under the 7 GB ceiling.

### 30k Multi-Needle Stress Test (`stress_test_multineedle.py`)

```powershell
# Control baseline: FIFO, no compression (expected 3/3 needles, ~5.94 GB VRAM)
python stress_test_multineedle.py --run-name Stress_4_MultiNeedle_30k_FIFO_Control --strategy FIFO --keep-ratio 1.0

# Hybrid Salience validation (expected 3/3 needles, ~3.99x compression, ~6.29 GB VRAM)
python stress_test_multineedle.py --run-name Stress_4_MultiNeedle_30k_AttentionGuided_v2 --strategy ATTENTION_GUIDED --keep-ratio 0.35
```

---

## 🗺 Development Roadmap & Status

- [x] **Phase 1: Pure StreamingLLM Baseline (`baseline_streaming.py`)**
  - Custom `StreamingKVCache` (`sink_size=4`, `window_size=1020`) with Attention Sinks + Sliding Window + RoPE shift.
  - Constant VRAM footprint verified (5.95 GB on a 4.6k-token stream, window 1024) and "amnesia" confirmed: `needle_accuracy = 0.0` on evicted facts; RoPE fix dropped perplexity **128.36 → 1.079**.
- [x] **Phase 2: LangGraph + FAISS Eviction & Retrieval Pipeline**
  - `StreamingKVCache` refactored into `src/cache/`, CPU-side FAISS memory manager in `src/memory/`, cyclic `StateGraph` in `src/graph/` (conditional edges, FIFO flush threshold 512).
  - ChatML injection of retrieved chunks into the KV-cache made answers coherent; retrieval latency ~23 ms (bge-small on CPU).
- [x] **Phase 3: Attention-Guided Eviction Strategy**
  - Per-token salience (last-layer attention EMA) filters filler micro-blocks (64 tokens, `keep_ratio=0.35`) before FAISS indexing; FIFO vs Attention-Guided benchmarked in MLflow.
  - v2 upgrade — **Hybrid Salience** (`0.4 × causal long-range attention + 0.6 × per-token NLL`) — fixed the raw-attention failure mode (0.33 → 1.00 needle accuracy at 3.99× compression).
- [x] **Phase 4: Scaling Benchmarks & Interactive Demo**
  - 30k-token 3-needle stress test: FIFO control 3/3 @ 1.00× compression; Hybrid Salience v2 3/3 @ 3.99× compression, 6.29 GB peak VRAM.
  - Interactive Gradio demo (`app.py`) visualizing active KV-cache window vs RAG-retrieved tokens in real time.

---

## 📊 Tracked MLflow Metrics

Every experiment run logs the following standardized schema:
- **Params:** `model_name`, `dtype`, `sink_size`, `window_size`, `chunk_size`, `rag_enabled`, `eviction_strategy`, `keep_ratio`, `top_k`, `total_stream_tokens`, `needle_positions_*`.
- **Metrics:** `peak_vram_gb`, `stream_tokens_per_sec`, `retrieval_latency_ms`, `perplexity`, `evicted_tokens_count`, `rag_kept_tokens_count`, `rag_compression_ratio`, `indexed_rag_chunks`, `needle_found` (per needle), `needle_accuracy`, `needles_found_count`.
- **Artifacts:** model answers and the exact retrieved context per question (`answer_*.txt`, `retrieved_*.txt`).
