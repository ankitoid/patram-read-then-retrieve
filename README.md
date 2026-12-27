# Patram Read-Then-Retrieve

**Structure-Aware Indian Tender RAG with Visual Verification, Inline Citations, and Abstention**  
*Submission for Patram Innovision Hackathon by BharatGen — Track 2: Read, then retrieve*

---

## 1. Problem Statement

Indian government Notices Inviting e-Tenders (NITs) combine dense parameter tables, exact alphanumeric reference codes, Indian currency formatting, and image-only scanned PDFs. Standard text-extraction RAG pipelines (`pypdf`) return empty text on scanned notices and scramble table formatting, causing missed documents, invalid citations, and hallucinated figures.

This repository benchmarks a reproducible **"Read, then retrieve"** pipeline built around [bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B) against a `pypdf` + Hybrid RAG baseline using a single command (`python eval.py`).

---

## 2. Architecture

1. **Visual Page Parsing (`bharatgenai/Patram1.5-7B`):** Renders every PDF page at 150 DPI via PyMuPDF and parses page images directly into clean Markdown tables and headings with no external OCR engine.
2. **Hybrid Retrieval (BM25 + Dense RRF):** Combines lexical BM25 (`rank-bm25`, strong on exact tender IDs and amounts) with CPU dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) fused via Reciprocal Rank Fusion (`k = 60`).
3. **Visual Re-Verification, Citations & Abstention:** Passes top-3 retrieved excerpts plus the top-1 hit page image back to Patram 1.5, enforcing inline `[doc_id, p.N]` citations and explicit refusal (`ABSTAIN: Not found in documents.`) when evidence is missing.
4. **Hardware-Adaptive Inference:** Loads full `torch.bfloat16` on 20 GB+ CUDA GPUs, and automatically switches to **4-bit NF4 for the LLM + FP16 for `vision_tower` & multimodal projectors** on 15–16 GB T4 GPUs (preventing `LayerNorm` `uint8` quantization errors while preserving OCR fidelity).

---

## 3. Repository Structure

    patram-read-then-retrieve/
    ├── build_dataset.py        # Generates 6 synthetic NIT PDFs (2 scanned) + 20 Q&A pairs
    ├── eval.py                 # Single-command reproducible benchmark (Baseline vs. Patram 1.5)
    ├── requirements.txt        # Pinned dependencies (transformers==4.57.6)
    ├── data/
    │   ├── docs/               # 4 digital multi-column PDFs + 2 skewed scanned PDFs
    │   └── qa_eval.json        # 20 labeled questions (table, exact ID, scanned, unanswerable)
    └── results/
        └── eval_report.json    # Verified summary metrics and per-question logs

---

## 4. Quickstart (Reproduce in One Command)

    git clone https://github.com/ankitoid/patram-read-then-retrieve.git
    cd patram-read-then-retrieve
    pip install -r requirements.txt
    export HF_TOKEN="hf_your_read_token_here"
    python build_dataset.py
    python eval.py

All test PDFs are **100% synthetic** (zero Aadhaar, PAN, bank, or private personal data).

---

## 5. Verified Results (`python eval.py`)

*Hardware: Google Colab NVIDIA T4 (15.6 GB VRAM), 4-bit NF4 LLM + FP16 `vision_tower`, greedy decoding (`do_sample=False`).*

| Metric | Baseline (`pypdf` + Hybrid RAG) | Patram 1.5 (MD Parse + Visual Verify) |
|---|---|---|
| **Avg Parse Time (s/page)** | `0.002` | `16.182` |
| **Retrieval Recall@3** | `0.667` (10/15) | **`1.000` (15/15)** |
| **Retrieval MRR** | `0.667` | **`1.000` (Rank #1 on all 15)** |
| **Scanned PDF Accuracy (Q11–Q15)** | `0.000` (0/5) | **`1.000` (5/5)** |
| **Answer Accuracy (Q01–Q15)** | `0.600` (9/15) | **`0.800` (12/15)** |
| **Citation Validity (`[doc, p.N]`)** | `0.467` (7/15) | **`0.800` (12/15)** |
| **Abstention Accuracy (Q16–Q20)** | `1.000` (5/5) | **`1.000` (5/5)** |
| **Avg Query Latency (s)** | `1.52` | `5.93` |

---

## 6. Observed Failure Modes & Next Steps

Zero hallucinations occurred across all 20 queries (`results/eval_report.json`). The 3 Patram 1.5 misses on answerable questions exposed two actionable behaviors:

- **Over-conservative abstention (`Q05`, `Q08`):** Returned `ABSTAIN: Not found in documents.` despite Rank #1 retrieval, showing a precision-vs-recall tradeoff under 4-bit NF4 quantization with a strict refusal prompt.
- **Citation placeholder echo (`Q10`):** Echoed `[doc_id, p.1]` literally from the prompt rule instead of substituting `nit_smartcity_indore.pdf`.
- **Latency tradeoff:** Parsing averaged `16.18s/page` on a 4-bit T4 (amortized across queries via `cache/patram/parsed_pages.json`).

**Next Steps:** Replace the generic `[doc_id, p.N]` rule with a concrete 1-shot example + regex validator, benchmark full BF16 via vLLM on an L4/A100, and swap CPU embeddings for `bharatgenai/Param2-Embedding-1.4B` for bilingual Hindi-English RFPs.
