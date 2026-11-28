<div align="center">

# 🇪🇬 Egyptian Arabic Embedding Model — CAMeLBERT-DA + MNRL

### *نموذج تضمين النصوص للعامية المصرية — البحث الدلالي غير المتماثل*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwan679/Egyptian-Arabic-Embedding-CAMeLBERT-MNRL/blob/main/Egyptian_Arabic_Embedding_Model_Colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-%E2%89%A53.0.0-FF9D00?logo=huggingface&logoColor=white)](https://www.sbert.net/)
[![Base Model](https://img.shields.io/badge/Backbone-CAMeLBERT--DA%20(110M)-blueviolet)](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da)
[![Precision](https://img.shields.io/badge/Precision-Native%20BF16%20%7C%20L4%20GPU-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Production-ready asymmetric dense retrieval fine-tuning pipeline tailored for Modern Colloquial Egyptian Arabic (*عامية مصرية*) using `CAMeLBERT-DA`, `MultipleNegativesRankingLoss`, and hard-negative triplets.**

</div>

---

## 📋 Overview

Standard multilingual and Modern Standard Arabic (MSA) embedding models struggle with colloquial Egyptian phrasing (e.g., *"الفلوس اتسحبت ومسمعتش في انستاباي"*, *"ضاعت بطاقتي وعايز اطلع واحدة مستعجلة"*), spelling variations (`عشان`/`علشان`, `إزاي`/`ازاي`), and domain-specific Egyptian services.

This project provides an end-to-end fine-tuning pipeline built with **`sentence-transformers >= 3.0`** and **`SentenceTransformerTrainer`** that adapts **`CAMeL-Lab/bert-base-arabic-camelbert-da`** (110M parameters, 768-dim) into a high-precision asymmetric retrieval encoder for Egyptian Arabic RAG systems.

### ✨ Key Highlights

- **Dialect-First Backbone**: Built on `CAMeL-Lab/bert-base-arabic-camelbert-da`, pre-trained specifically on Dialectal Arabic (*Masri*).
- **Dialect-Preserving Normalization**: Light regex preprocessing strips Tatweel (`ـ`) and collapses excessive character elongation (`جدااااا` → `جداا`) without stripping colloquial morphology.
- **In-Batch + Explicit Hard Negatives**: Uses `MultipleNegativesRankingLoss` (`scale=20.0`) with `batch_size=64` (63 in-batch negatives per sample plus explicit domain-adjacent hard negatives).
- **Auto-Scaling Dataset Pipeline**: Ships ready-to-run with **10,000 triplets** in `data/` and deterministic generator scripts to scale up to **50,000** or **100,000 triplets** across 10 Egyptian sectors.
- **NVIDIA L4 Optimized**: Native `bfloat16` mixed precision (with automatic `fp16` fallback), dynamic evaluation steps, and best-checkpoint restoration via `TripletEvaluator`.

---

## 🏗️ Training & Retrieval Architecture

```mermaid
flowchart LR
    A["Egyptian Triplets<br/>(Anchor · Positive · Hard Negative)"] --> B["Dialect-Safe Cleaner<br/>(Strip Tatweel & Elongation)"]
    B --> C["CAMeLBERT-DA Backbone<br/>(110M Params · max_seq=256)"]
    C --> D["Mean Pooling<br/>(768-dim Vector)"]
    D --> E["MultipleNegativesRankingLoss<br/>(scale=20.0 · 63 In-Batch + Hard Neg)"]
    E --> F["TripletEvaluator<br/>(Cosine Accuracy Checkpoints)"]
    F --> G["Exported Encoder<br/>./egyptian-camelbert-embeddings-100k"]
```

---

## ⚙️ Model & Training Configuration

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Backbone Model** | `CAMeL-Lab/bert-base-arabic-camelbert-da` | 110M params, Dialectal Arabic pre-training |
| **Embedding Dimension** | `768` | Dense normalized cosine embeddings |
| **Max Sequence Length** | `256` tokens | Optimized for colloquial queries & FAQ passages |
| **Loss Function** | `MultipleNegativesRankingLoss` | `scale=20.0` with in-batch + explicit hard negatives |
| **Batch Size** | `64` (train & eval) | 63 in-batch negatives per anchor |
| **Epochs & LR** | `3` epochs · `2e-5` LR | `warmup_ratio=0.1`, `weight_decay=0.01` |
| **Precision** | `bf16=True` (auto-detected) | Native NVIDIA L4/A100 support, `fp16` fallback |
| **Eval Strategy** | Dynamic `steps` | `250` (≥70k), `150` (≥30k), `50` (<30k) |
| **Best Model Metric** | `egyptian_val_evaluator_cosine_accuracy` | Restores best checkpoint at end of training |

---

## 📊 Dataset Tiers & Egyptian Domain Coverage

The notebook automatically detects the largest available dataset folder in priority order: `data_100k/` → `data_50k/` → `data/`.

| Tier | Folder | Train | Validation | Test | Total Triplets | Est. L4 Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fast Iteration** *(Included)* | `data/` | 8,000 | 1,000 | 1,000 | **10,000** | ~3–4 min |
| **Production** *(Script)* | `data_50k/` | 40,000 | 5,000 | 5,000 | **50,000** | ~8–10 min |
| **Foundation** *(Script)* | `data_100k/` | 80,000 | 10,000 | 10,000 | **100,000** | ~16–19 min |

<details>
<summary><b>📂 Breakdown Across 10 Real-World Egyptian Domains (100K Tier)</b></summary>

1. **Fintech & Banking (17.9%)** — InstaPay refunds (15989), CIB Smart Wallet, Telda, Thndr, OTP phishing alerts, CD penalties.
2. **E-Commerce & Retail (16.5%)** — Amazon Prime Egypt, 14/30-day returns, Bosta/Mylerz couriers, Consumer Protection (CPA 19588).
3. **Government & Citizen Services (16.5%)** — Digital Egypt (*مصر الرقمية*), VIP civil status buses (15340), same-day ID (305 EGP), passports, traffic appeals (`ppo.gov.eg`).
4. **Telecom & Internet (13.7%)** — Home 4G wireless, WE Fiber/DSL, router setup, SIM replacement, MNP (155), roaming.
5. **Transportation & Commute (9.2%)** — Cairo Metro tiers, LRT & Monorail stations, Talgo trains, SuperJet/GoBus, Uber/InDrive disputes.
6. **Healthcare & Emergency (7.6%)** — Rare medicine hotline (EDA 15301), Universal Health Insurance (15344), ICU/incubators (137).
7. **Housing & Real Estate (6.9%)** — Dar Misr & Janna lotteries, *سكن لكل المصريين*, property disposal tax (2.5%), reconciliation law.
8. **Utilities & Municipal Services (6.1%)** — Prepay electric meters (`Err` & NFC), smart gas meters (`Gas Off` reset), water meters.
9. **Automotive & Maintenance (3.5%)** — CNG conversion (Gastec / Cargas), electronic stickers, transmission maintenance.
10. **Education & Academia (2.1%)** — Thanaweya Amma coordination (*التنسيق*), university refunds, Fawry tuition codes.

</details>

---

## 🚀 Quickstart

### Option 1: Run on Google Colab (Recommended — NVIDIA L4 GPU)

1. Click the **Open in Colab** badge at the top of this README.
2. Set runtime: **Runtime → Change runtime type → GPU → L4 GPU**.
3. Clone the repository in a top cell so the dataset and optional scaling scripts are available:

```python
!git clone https://github.com/marwan679/Egyptian-Arabic-Embedding-CAMeLBERT-MNRL.git
%cd Egyptian-Arabic-Embedding-CAMeLBERT-MNRL

# Optional: Generate the 100K foundation dataset (~130 MB) before running data loading
!python scripts/scale_dataset_100k.py
```

4. Run all cells in `Egyptian_Arabic_Embedding_Model_Colab.ipynb`!

### Option 2: Run Locally

```bash
git clone https://github.com/marwan679/Egyptian-Arabic-Embedding-CAMeLBERT-MNRL.git
cd Egyptian-Arabic-Embedding-CAMeLBERT-MNRL

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: scale beyond the included 10k triplets in data/
python scripts/scale_dataset_50k.py   # creates data_50k/
python scripts/scale_dataset_100k.py  # creates data_100k/

jupyter notebook Egyptian_Arabic_Embedding_Model_Colab.ipynb
```

---

## 🔍 Inference Usage

Once training finishes and saves to `./egyptian-camelbert-embeddings-100k`:

```python
import torch
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("./egyptian-camelbert-embeddings-100k")

passages = [
    "لو العملية اتعلقت أو الفلوس اتخصمت من حسابك وموصلتش للمستلم على انستاباي، فالمبلغ بيترد لحسابك البنكي تلقائياً خلال 24 ساعة، وتقدر تراجع الخط الساخن 15989.",
    "عشان تطلع بدل فاقد لبطاقة الرقم القومي مستعجل في نفس اليوم، بتتوجه لمكاتب السجل المدني النموذجية في المولات وتشتري استمارة VIP فئة 305 جنيه بالعباسية."
]

query = "الفلوس اتسحبت من البنك ومسمعتش في انستاباي أعمل إيه؟"

corpus_emb = model.encode(passages, convert_to_tensor=True, normalize_embeddings=True)
query_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
scores = torch.nn.functional.cosine_similarity(query_emb, corpus_emb)
print(f"Best match ({scores.max().item():.4f}): {passages[scores.argmax()]}")
```

---

## 📁 Repository Structure

```text
Egyptian-Arabic-Embedding-CAMeLBERT-MNRL/
├── Egyptian_Arabic_Embedding_Model_Colab.ipynb   # Main fine-tuning & RAG demo notebook
├── data/                                         # Ready-to-run 10K Egyptian triplets (8k/1k/1k)
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── scripts/
│   ├── scale_dataset_10k.py                      # 10K triplet generator
│   ├── scale_dataset_50k.py                      # 50K triplet generator
│   ├── scale_dataset_100k.py                     # 100K triplet generator
│   └── create_colab_notebook.py                  # Programmatic notebook builder
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔗 Egyptian Arabic Embedding Model Series

Explore all three fine-tuning architectures in this series:

| Project | Backbone | Objective / Technique | Dims | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **[CAMeLBERT-DA + MNRL](https://github.com/marwan679/Egyptian-Arabic-Embedding-CAMeLBERT-MNRL)** *(This Repo)* | `CAMeLBERT-DA` (110M) | `MultipleNegativesRankingLoss` | `768` | Fast asymmetric retrieval baseline |
| **[Matryoshka + GradCache](https://github.com/marwan679/Egyptian-Arabic-Matryoshka-GradCache-Embeddings)** | `CAMeLBERT-DA` (110M) | `MatryoshkaLoss` + `CachedMNRL` | `768 → 64` | 3x–6x lower vector DB cost & fast search |
| **[BGE-M3 Backbone Scaling](https://github.com/marwan679/Egyptian-Arabic-BGE-M3-Embeddings)** | `BAAI/bge-m3` (567M) | `MNRL` + Grad Accum + BF16 | `1,024` | Long documents (8,192 ctx) & complex RAG |

---

## 🙏 Acknowledgments & License

- Architectural methodology inspired by **Chapter 10 — Creating Text Embedding Models** in *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst).
- Pre-trained dialectal backbone by **CAMeL Lab (NYU Abu Dhabi)** (`CAMeL-Lab/bert-base-arabic-camelbert-da`).
- Released under the [MIT License](LICENSE).
