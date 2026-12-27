import gc, json, os, re, time
from pathlib import Path
import fitz, numpy as np, torch
from PIL import Image
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_ID = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")
HF_TOKEN = os.environ.get("HF_TOKEN") or True
PARSE_PROMPT = (
    "Convert this document page to clean Markdown. Preserve all headings, exact IDs, "
    "dates, currency figures, and keep tables as Markdown tables. Do not invent missing text."
)

def load_patram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        vram_gb = 0
    print(f"Detected GPU VRAM: {vram_gb:.1f} GB", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=HF_TOKEN)
    if vram_gb >= 20:
        target_dtype = torch.bfloat16
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=target_dtype,
            device_map="cuda:0", low_cpu_mem_usage=True, token=HF_TOKEN
        ).eval()
    else:
        print("Using 4-bit NF4 for LLM + FP16 for vision_tower (T4 GPU)...", flush=True)
        target_dtype = torch.float16
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=[
                "vision_tower", "projector", "multi_modal_projector",
                "mm_projector", "connector", "lm_head",
            ],
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, trust_remote_code=True, quantization_config=bnb,
            torch_dtype=target_dtype, device_map={"": 0},
            low_cpu_mem_usage=True, token=HF_TOKEN
        ).eval()
    return model, processor, target_dtype

def patram_generate(model, processor, target_dtype, images, prompt, max_new_tokens=512):
    def _run(imgs):
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"text": [text], "return_tensors": "pt"}
        if imgs:
            kwargs["images"] = imgs
        raw_inputs = processor(**kwargs)
        inputs = {
            k: (v.to(model.device, dtype=target_dtype) if torch.is_floating_point(v) else v.to(model.device))
            for k, v in raw_inputs.items()
        }
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

    try:
        return _run(images)
    except Exception:
        if not images:
            return _run([Image.new("RGB", (64, 64), color="white")])
        raise

def parse_baseline(docs_dir="data/docs"):
    pages = []
    for pdf in sorted(Path(docs_dir).glob("*.pdf")):
        for i, pg in enumerate(PdfReader(pdf).pages, 1):
            t0 = time.time()
            pages.append({
                "doc_id": pdf.name, "page_num": i, "image_path": None,
                "text": (pg.extract_text() or "").strip(), "sec": round(time.time() - t0, 4)
            })
    return pages

def parse_patram(model, processor, target_dtype, docs_dir="data/docs", cache_dir="cache/patram"):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_file = Path(cache_dir) / "parsed_pages.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    pages = []
    for pdf in sorted(Path(docs_dir).glob("*.pdf")):
        doc = fitz.open(pdf)
        for i, pg in enumerate(doc, 1):
            img_path = Path(cache_dir) / f"{pdf.stem}_p{i}.png"
            pg.get_pixmap(dpi=150).save(img_path)
            img = Image.open(img_path).convert("RGB")
            t0 = time.time()
            md = patram_generate(model, processor, target_dtype, [img], PARSE_PROMPT, max_new_tokens=768)
            pages.append({
                "doc_id": pdf.name, "page_num": i, "image_path": str(img_path),
                "text": md, "sec": round(time.time() - t0, 2)
            })
            print(f"Parsed {pdf.name} p.{i} in {pages[-1]['sec']}s", flush=True)
    cache_file.write_text(json.dumps(pages, indent=2))
    return pages

class HybridIndex:
    def __init__(self, pages):
        self.chunks = [
            {**p, "chunk": f"[{p['doc_id']} | p.{p['page_num']}]\n{p['text']}"}
            for p in pages if p["text"].strip()
        ]
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        if self.chunks:
            self.bm25 = BM25Okapi([c["chunk"].lower().split() for c in self.chunks])
            self.vecs = self.embedder.encode([c["chunk"] for c in self.chunks], normalize_embeddings=True)

    def search(self, query, k=3):
        if not self.chunks:
            return []
        b_rank = np.argsort(-self.bm25.get_scores(query.lower().split()))
        d_rank = np.argsort(-(self.vecs @ self.embedder.encode([query], normalize_embeddings=True)[0]))
        rrf = np.zeros(len(self.chunks))
        for r, i in enumerate(b_rank): rrf[i] += 1 / (60 + r + 1)
        for r, i in enumerate(d_rank): rrf[i] += 1 / (60 + r + 1)
        return [self.chunks[i] for i in np.argsort(-rrf)[:k]]

def run_eval(name, pages, qa_items, model, processor, target_dtype, use_images):
    idx = HybridIndex(pages)
    hits, mrr, ans_ok, cite_ok, abst_ok, n_ans, n_abst = 0, 0.0, 0, 0, 0, 0, 0
    logs, times = [], []
    for q in qa_items:
        t0 = time.time()
        top = idx.search(q["question"], k=3)
        ctx = "\n\n---\n\n".join(c["chunk"] for c in top) or "(No text extracted)"
        prompt = (
            "Answer using ONLY the provided document excerpts" + (" and page image." if use_images else ".")
            + "\nRules:\n1. Cite source inline exactly as [doc_id, p.N].\n"
            "2. If not explicitly stated in the context, reply ONLY: ABSTAIN: Not found in documents.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {q['question']}\nAnswer:"
        )
        imgs = [Image.open(top[0]["image_path"]).convert("RGB")] if (use_images and top and top[0]["image_path"]) else []
        pred = patram_generate(model, processor, target_dtype, imgs, prompt, max_new_tokens=160)
        dt = round(time.time() - t0, 2)
        times.append(dt)
        if q["unanswerable"]:
            n_abst += 1
            ok = any(w in pred.lower() for w in ["abstain", "not found", "don't know", "not mentioned", "does not mention"])
            abst_ok += int(ok)
        else:
            n_ans += 1
            for r, c in enumerate(top, 1):
                if c["doc_id"] == q["doc_id"] and c["page_num"] == q["page_num"]:
                    hits += 1; mrr += 1 / r; break
            ok = all(kw.lower() in pred.lower() for kw in q["expected_keywords"])
            ans_ok += int(ok)
            cites = re.findall(r"\[([^,\]]+),\s*p\.(\d+)\]", pred)
            cite_ok += int(any(d.strip() == q["doc_id"] and int(p) == q["page_num"] for d, p in cites))
        logs.append({"id": q["id"], "cat": q["cat"], "pred": pred, "ok": ok, "sec": dt})
        print(f"[{name[:8]}] {q['id']} ({q['cat']}) ok={ok} ({dt}s)", flush=True)
    return {
        "pipeline": name,
        "avg_parse_sec": round(sum(p["sec"] for p in pages) / len(pages), 3),
        "recall@3": round(hits / n_ans, 3),
        "mrr": round(mrr / n_ans, 3),
        "answer_acc": round(ans_ok / n_ans, 3),
        "citation_valid": round(cite_ok / n_ans, 3),
        "abstention_acc": round(abst_ok / n_abst, 3),
        "avg_query_sec": round(sum(times) / len(times), 2),
        "logs": logs,
    }

if __name__ == "__main__":
    qa = json.loads(Path("data/qa_eval.json").read_text())
    model, processor, target_dtype = load_patram()
    base_pages = parse_baseline()
    patram_pages = parse_patram(model, processor, target_dtype)
    report = [
        run_eval("Baseline (pypdf + Hybrid RAG)", base_pages, qa, model, processor, target_dtype, use_images=False),
        run_eval("Patram 1.5 (MD Parse + Visual Verify)", patram_pages, qa, model, processor, target_dtype, use_images=True),
    ]
    Path("results/eval_report.json").write_text(json.dumps(report, indent=2))
    summary = [{k: v for k, v in r.items() if k != "logs"} for r in report]
    print("\n=== TRACK 2 EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
