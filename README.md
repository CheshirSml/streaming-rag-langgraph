# Retrieval-Augmented StreamingLLM with LangGraph

> **Project Context:** Implementation of **Project 6 (Retrieval-Augmented StreamingLLM)** from the [MIT EfficientML.ai](https://efficientml.ai) course.  
> **Goal:** Overcome the "middle-context amnesia" of StreamingLLM by offloading evicted KV-cache tokens into a vector store (FAISS) and dynamically retrieving relevant historical chunks back into the active attention window via a stateful **LangGraph** workflow.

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
   - **Experiment Tracking:** `MLflow` (every runnable experiment script must log hyperparameters, peak VRAM, tokens/sec, perplexity, and Needle-in-a-Haystack accuracy).

3. **Key Architectural Invariants (Do Not Break):**
   - **Attention Sinks:** Always preserve the first `sink_size` (default `4`) tokens at the beginning of the KV-cache (`key_cache[:, :, :sink_size, :]`).
   - **Positional Embeddings (RoPE):** When evicting tokens or injecting retrieved RAG chunks into the active KV-cache, `position_ids` must remain contiguous (`0 .. current_cache_len - 1`) inside the attention window—never pass raw global stream offsets directly into RoPE after eviction.
   - **No Heavy Quantization on Local Baseline:** Prefer `bfloat16` on `Qwen2.5-3B-Instruct` over 4-bit `bitsandbytes` locally so raw attention weights remain cleanly accessible for Phase 3 (Attention-Guided Eviction).

4. **Key Architectural Invariants (Do Not Break):**
   - **Attention Sinks:** Always preserve the first `sink_size` (default `4`) tokens at the beginning of the KV-cache (`key_cache[:, :, :sink_size, :]`).
   - **Positional Embeddings (RoPE):** When evicting tokens or injecting retrieved RAG chunks into the active KV-cache, `position_ids` must remain contiguous (`0 .. current_cache_len - 1`) inside the attention window—never pass raw global stream offsets directly into RoPE after eviction.
   - **No Heavy Quantization on Local Baseline:** Prefer `bfloat16` on `Qwen2.5-3B-Instruct` over 4-bit `bitsandbytes` locally so raw attention weights remain cleanly accessible for Phase 3 (Attention-Guided Eviction).
   - In transformers >= 5.0, DynamicCache stores tensors inside self.layers[i].keys and self.layers[i].values (not key_cache/value_cache), and model forward expects cache=cache instead of past_key_values=cache.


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
│  generate_response  │   (Injected post-Attention Sinks) │  retrieve_and_inject  │
└─────────────────────┘                                   └───────────────────────┘
```

---

## 📁 Repository Structure

```text
streaming-rag-langgraph/
├── configs/
│   └── default.yaml              # Model name, sink_size, window_size, chunk_size, top_k
├── src/
│   ├── cache/
│   │   └── streaming_cache.py    # StreamingKVCache (DynamicCache subclass + eviction tracking)
│   ├── memory/
│   │   └── vector_store.py       # CPU-bound FAISS + HuggingFaceEmbeddings wrapper
│   ├── graph/
│   │   └── workflow.py           # LangGraph StateGraph definition & conditional edges
│   └── eval/
│       └── needle_test.py        # Needle-in-a-Haystack & Perplexity benchmark runner
├── baseline_streaming.py         # Phase 1 standalone script (Pure StreamingLLM + MLflow)
├── app.py                        # Phase 4 interactive demo (Gradio/Streamlit)
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Quickstart (Windows 10 / PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate.ps1

# 2. Install PyTorch with CUDA support first
pip install torch torchvision --index-url https://pytorch.org

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Run Phase 1 Baseline (Pure StreamingLLM without RAG)
python baseline_streaming.py

# 5. Launch MLflow UI to inspect VRAM, throughput, and accuracy metrics
mlflow ui
```

---

## 🗺 Development Roadmap & Status

- [x] **Phase 1: Pure StreamingLLM Baseline (`baseline_streaming.py`)**
  - Custom `StreamingKVCache` (`sink_size=4`, `window_size=1020`).
  - Verify constant VRAM footprint (< 7 GB) on 6k+ token streams and confirm expected "amnesia" (`needle_accuracy = 0.0`) on evicted facts.
  - MLflow experiment logging (`EfficientML_StreamingLLM_RAG`).
- [ ] **Phase 2: LangGraph + FAISS Eviction & Retrieval Pipeline**
  - Refactor `StreamingKVCache` into `src/cache/streaming_cache.py`.
  - Implement CPU-side `FAISS` memory manager (`src/memory/vector_store.py`).
  - Build cyclic `StateGraph` in `src/graph/workflow.py` to offload evicted tokens and inject top-$K$ retrieved chunks right after Attention Sinks before answering queries.
- [ ] **Phase 3: Attention-Guided Eviction Strategy**
  - Extract attention scores prior to eviction to filter low-salience filler chunks vs. high-salience factual chunks.
  - Benchmark `FIFO Eviction` vs. `Attention-Guided Eviction` in MLflow.
- [ ] **Phase 4: Scaling Benchmarks & Visualization**
  - Scale tests to 32k–100k tokens (and optionally compare `Qwen2.5-7B-Instruct` on Cloud.ru).
  - Build interactive UI (`app.py`) visualizing active KV-cache tokens vs. RAG-retrieved tokens in real time.

---

## 📊 Tracked MLflow Metrics

Every experiment run logs the following standardized schema:
- **Params:** `model_name`, `dtype`, `sink_size`, `window_size`, `chunk_size`, `rag_enabled`, `eviction_strategy`, `top_k`.
- **Metrics:** `peak_vram_gb`, `stream_tokens_per_sec`, `retrieval_latency_ms`, `perplexity`, `evicted_tokens_count`, `needle_accuracy`.
