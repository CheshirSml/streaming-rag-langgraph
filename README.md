# Retrieval-Augmented StreamingLLM with LangGraph

> **Project Context:** Implementation of **Project 6 (Retrieval-Augmented StreamingLLM)** from the [MIT EfficientML.ai](https://efficientml.ai) course.  
> **Goal:** Overcome the "middle-context amnesia" of StreamingLLM by offloading evicted KV-cache tokens into a CPU-bound vector store (FAISS) and dynamically retrieving relevant historical chunks back into the active attention window via a stateful **LangGraph** workflow.

---

## 🏆 Final Benchmark Results (30k-Token Multi-Needle Stress Test)

Three needle facts hidden at **5% / 35% / 70%** of a **30,047-token** stream, KV window **1024 tokens** (~30× smaller than the document), `Qwen2.5-3B-Instruct` in bfloat16, NVIDIA RTX 3050 (8 GB). All numbers are verified MLflow runs (experiment `EfficientML_StreamingLLM_RAG`).

| Architecture | Needle Accuracy | FAISS Chunks | Compression | Retrieval | Stream | Peak VRAM |
|---|---|---|---|---|---|---|
| Pure StreamingLLM (no RAG)¹ | `0.00 (0/3)` | — | — | — | 717 tok/s | 5.95 GB |
| + LangGraph FAISS (**FIFO**) | `1.00 (3/3)` | 569 | 1.00× | 16.1 ms | 1543 tok/s | 5.94 GB |
| + LangGraph FAISS (Attention-Guided v1, raw attn EMA) | `0.33 (1/3)` | 171 | 3.99× | 16.7 ms | 790 tok/s | 6.29 GB |
| + LangGraph FAISS (**Hybrid Salience v2** = causal long-range attention + per-token NLL) | **`1.00 (3/3)`** | **171** | **3.99×** | 16.8 ms | 1525 tok/s | **6.29 GB** |

**Key Takeaway:** Hybrid Salience achieves **100% retrieval accuracy at 4× RAG memory compression** (171 vs. 569 indexed chunks) within a strict **6.3 GB VRAM** footprint. Rare factual tokens (per-token NLL spikes of `6.0–10.0+` paired with causal long-range attention) separate cleanly from predictable repetitive text (`~0.02`), solving the failure mode of raw mean attention..

¹ *Pure StreamingLLM baseline measured on the 4.6k-token Phase 1 needle test (`Baseline_1_Pure_StreamingLLM_RoPE_Fixed`); at 30k the accuracy remains `0.00` by design since all tokens beyond the 1024-token sliding window are permanently evicted.*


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

### How Hybrid Salience Works
1. **Attention Sinks + RoPE Shift:** Keeps the first `sink_size=4` tokens anchored and shifts surviving window keys backward via inverse Rotary Position Embeddings (`RoPE`) on every eviction step, keeping `position_ids` contiguous (`0 .. seq_len - 1`).
2. **Zero-Overhead Per-Token Surprise (NLL):** Extracts per-token cross-entropy loss (`reduction="none"`) from logits already computed during streaming prefill.
3. **Causal Long-Range Attention:** Uses a lightweight forward hook on the final attention layer, normalizing key attention scores by the exact number of causal queries that attended to each position while masking local diagonal attention (`distance <= 16`).
4. **Salience Fusion:** Scores evicted 64-token micro-blocks via `0.4 · norm(long_range_attn) + 0.6 · norm(token_nll)` and indexes only the top `keep_ratio` fraction into CPU FAISS (`BAAI/bge-small-en-v1.5`).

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

# 4. (Optional) Add your Hugging Face token to .env for faster model downloads
echo "HF_TOKEN=hf_your_token_here" > .env

# 5. Run Phase 1 Baseline (Pure StreamingLLM without RAG)
python baseline_streaming.py

# 6. Launch MLflow UI to inspect VRAM, throughput, and accuracy metrics
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Interactive Demo (`app.py`)

```powershell
python app.py            # opens http://127.0.0.1:7860
```

![alt text](<Retrieval-Augmented StreamingLLM — Gradio.png>)

- **Left column:** Pre-populated ~5,000+ token multi-fact sample stream (or upload `.txt`/`.md`), eviction strategy selector (`Pure StreamingLLM` / `FIFO` / `Hybrid Salience`), sliders for KV window size (`512–2048`), keep ratio (`0.1–1.0`), and top-K (`1–5`), plus a question box.
- **Right column:** Model answer, live telemetry dashboard (stream tokens vs. active KV window, evicted vs. retained tokens with compression ratio, FAISS chunk count, retrieval latency, `tok/s`, perplexity, and peak VRAM vs. the 8 GB budget), and the exact FAISS chunks injected into the KV-cache.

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
  - Constant VRAM footprint verified (`5.95 GB` on a 4.6k-token stream, window `1024`) and middle-context amnesia confirmed (`needle_accuracy = 0.0`); RoPE shift fix dropped perplexity from **128.36 → 1.08**.
- [x] **Phase 2: LangGraph + FAISS Eviction & Retrieval Pipeline**
  - Refactored `StreamingKVCache` into `src/cache/`, CPU-side FAISS memory manager in `src/memory/`, cyclic `StateGraph` in `src/graph/`.
  - ChatML injection of retrieved chunks into the active KV-cache restored coherent factual recall (`~23 ms` retrieval latency on CPU).
- [x] **Phase 3: Attention-Guided & Hybrid Salience Eviction**
  - Upgraded from raw attention EMA (`0.33` accuracy on 30k) to **Hybrid Salience** (`0.4 · causal long-range attention + 0.6 · per-token NLL`), achieving `1.00` needle accuracy at `3.99×` FAISS memory compression.
- [x] **Phase 4: Scaling Benchmarks & Interactive Demo**
  - Validated on a 30,047-token 3-needle benchmark (`6.29 GB` peak VRAM) and built an interactive Gradio telemetry app (`app.py`).

---

## ⚠️ Limitations & Future Work

- **Synthetic Filler Distribution:** The 30k multi-needle benchmark evaluates needle recall embedded within repetitive technical filler text, where NLL contrast is stark. Evaluating Hybrid Salience on natural heterogeneous corpora (e.g., **LongBench** or **NarrativeQA**) is the next logical validation step.
- **Dynamic Retrieval Triggers:** Currently, retrieval is triggered upon receiving a user query. Extending the LangGraph workflow to support autonomous mid-generation retrieval during long multi-step reasoning would further generalize the architecture

---

## 📊 Tracked MLflow Metrics

Every experiment run logs the following standardized schema:
- **Params:** `model_name`, `dtype`, `sink_size`, `window_size`, `chunk_size`, `rag_enabled`, `eviction_strategy`, `keep_ratio`, `top_k`, `total_stream_tokens`, `needle_positions_*`.
- **Metrics:** `peak_vram_gb`, `stream_tokens_per_sec`, `retrieval_latency_ms`, `perplexity`, `evicted_tokens_count`, `rag_kept_tokens_count`, `rag_compression_ratio`, `indexed_rag_chunks`, `needle_found` (per needle), `needle_accuracy`, `needles_found_count`.
- **Artifacts:** model answers and the exact retrieved context per question (`answer_*.txt`, `retrieved_*.txt`).
