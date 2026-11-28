import json

def create_colab_notebook():
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4"
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3"
            },
            "language_info": {
                "name": "python"
            },
            "accelerator": "GPU"
        },
        "cells": []
    }

    def add_md(source):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    def add_code(source):
        notebook["cells"].append({
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    # --- Title & Overview ---
    add_md("""# 🇪🇬 Training a State-of-the-Art Egyptian Arabic Embedding Model
### Modern Colloquial Egyptian Arabic (*عامية مصرية*) | Scaled 100,000 Triplet Dataset
Based on **Hands-On Large Language Models (Chapter 10)**, upgraded for production retrieval:
* **Dataset Scale**: **100,000 authentic Egyptian triplets** across 10 vital domains in `data_100k/` (80,000 train / 10,000 val / 10,000 test).
* **Base Backbone**: `CAMeL-Lab/bert-base-arabic-camelbert-da` (pre-trained specifically on Dialectal Arabic / Masri).
* **Objective**: `MultipleNegativesRankingLoss` (In-batch negatives + explicit hard negatives).
* **Framework**: `sentence-transformers >= 3.0.0` with `SentenceTransformerTrainer`.
* **Hardware Acceleration**: `bfloat16` precision and optimized batch sizing for NVIDIA L4 (24GB VRAM).
* **Task Target**: Asymmetric Semantic Search & RAG (Queries in Masri -> Authoritative Answers).""")

    # --- Setup ---
    add_md("""## 1. Environment & Package Installation
Run this cell in Google Colab to install the required libraries.
*(Note: Standard PyTorch 2.x natively handles accelerated FlashAttention via SDPA for BERT models; no manual C++ build is needed).*""")

    add_code("""# Install sentence-transformers v3+ and essential Hugging Face libraries
!pip install -q "sentence-transformers>=3.0.0" "transformers>=4.40.0" "accelerate>=0.28.0" "datasets>=2.19.0"
print("✅ Libraries installed successfully!")
""")

    # --- GPU Check ---
    add_md("""## 2. GPU Detection & BF16 Verification
Verifying that an NVIDIA GPU (ideally L4 or A100) is allocated.""")

    add_code("""import torch

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(0)
    print(f"GPU: {device_name}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    # L4 supports native bfloat16
    supports_bf16 = torch.cuda.is_bf16_supported()
    print(f"bfloat16 native support: {supports_bf16}")
    use_bf16 = supports_bf16
else:
    print("Warning: Running on CPU. Switch Colab runtime to GPU (L4 recommended).")
    use_bf16 = False
""")

    # --- Load Data ---
    add_md("""## 3. Dataset Loading (100k, 50k, or 10k Triplets)
Choose between:
* **`data_100k/`**: 100,000 triplets (80,000 train / 10,000 val / 10,000 test) - Massive foundation scale.
* **`data_50k/`**: 50,000 triplets (40,000 train / 5,000 val / 5,000 test) - Production scale.
* **`data/`**: 10,000 triplets (8,000 train / 1,000 val / 1,000 test) - Rapid iteration.""")

    add_code("""from datasets import load_dataset
import os

# Auto-detect dataset folder: prefers "data_100k", then "data_50k", then "data"
if os.path.exists("data_100k") or os.path.exists("/content/data_100k"):
    DATASET_CHOICE = "data_100k"
elif os.path.exists("data_50k") or os.path.exists("/content/data_50k"):
    DATASET_CHOICE = "data_50k"
else:
    DATASET_CHOICE = "data"

print(f"Targeting dataset folder: '{DATASET_CHOICE}'")

def find_data_file(filename, dataset_dir=DATASET_CHOICE):
    candidates = [
        os.path.join(dataset_dir, filename),
        filename,
        os.path.join("/content", dataset_dir, filename),
        os.path.join("/content", filename)
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Could not find {filename} in {dataset_dir}. Please upload the folder to Colab.")

train_path = find_data_file("train.jsonl")
val_path = find_data_file("val.jsonl")
test_path = find_data_file("test.jsonl")

train_dataset = load_dataset("json", data_files=train_path, split="train")
val_dataset = load_dataset("json", data_files=val_path, split="train")
test_dataset = load_dataset("json", data_files=test_path, split="train")

print(f"✅ Loaded {len(train_dataset):,} training triplets from {train_path}")
print(f"✅ Loaded {len(val_dataset):,} validation triplets from {val_path}")
print(f"✅ Loaded {len(test_dataset):,} test triplets from {test_path}")

print("\\nSample entry:")
print(f"Domain / Topic:    {train_dataset[0]['domain']} / {train_dataset[0]['topic']}")
print(f"Anchor (Query):    {train_dataset[0]['anchor']}")
print(f"Positive (Answer): {train_dataset[0]['positive'][:90]}...")
print(f"Negative (Hard):   {train_dataset[0]['negative'][:90]}...")
""")

    # --- Preprocessing ---
    add_md("""## 4. Light Text Preprocessing for Egyptian Arabic
Standard Arabic normalizers often erase dialectal features (e.g. converting `عشان` or stripping prefixes). Here we only clean up excessive whitespace and tatweel while keeping dialectal morphology intact.""")

    add_code("""import re

def clean_egyptian_text(text: str) -> str:
    # Remove Tatweel / Kashida (ـ)
    text = re.sub(r'[\\u0640]', '', text)
    # Normalize excessive repeated characters (e.g., 'جداااااا' -> 'جداا')
    text = re.sub(r'(.)\\1{2,}', r'\\1\\1', text)
    # Remove zero-width characters and normalize spaces
    text = re.sub(r'\\s+', ' ', text).strip()
    return text

def preprocess_triplets(example):
    return {
        "anchor": clean_egyptian_text(example["anchor"]),
        "positive": clean_egyptian_text(example["positive"]),
        "negative": clean_egyptian_text(example["negative"])
    }

train_dataset = train_dataset.map(preprocess_triplets)
val_dataset = val_dataset.map(preprocess_triplets)
test_dataset = test_dataset.map(preprocess_triplets)
""")

    # --- Model Loading ---
    add_md("""## 5. Model Initialization
We initialize with **`CAMeL-Lab/bert-base-arabic-camelbert-da`**, an encoder pre-trained on diverse Arabic dialects with deep representation of Egyptian Arabic (*عامية مصرية*).""")

    add_code("""from sentence_transformers import SentenceTransformer

model_id = "CAMeL-Lab/bert-base-arabic-camelbert-da"
print(f"Loading base backbone: {model_id}...")

embedding_model = SentenceTransformer(model_id)
print(f"Embedding dimension: {embedding_model.get_sentence_embedding_dimension()}")
print(f"Max sequence length: {embedding_model.max_seq_length}")
# Set max sequence length to 256 tokens (optimal for Egyptian FAQs & Queries)
embedding_model.max_seq_length = 256
""")

    # --- Loss Function ---
    add_md("""## 6. Contrastive Loss Function: MultipleNegativesRankingLoss (MNRL)
Following Chapter 10, **`MultipleNegativesRankingLoss`** is the gold standard for asymmetric semantic search:
* In each batch of size $B$, the positive answer for an anchor serves as a negative for all other $B-1$ anchors in the batch.
* Our dataset also provides an explicit **hard negative** in each triplet, so the model learns fine-grained dialectal discrimination.""")

    add_code("""from sentence_transformers import losses

train_loss = losses.MultipleNegativesRankingLoss(
    model=embedding_model,
    scale=20.0  # Temperature scaling factor
)
""")

    # --- Evaluator ---
    add_md("""## 7. Triplet & Retrieval Evaluator
We evaluate on the Egyptian validation triplets before and after training.
The **`TripletEvaluator`** computes cosine similarity accuracy:
$$\\text{Accuracy} = \\mathbb{P}\\left(\\cos(\\text{anchor}, \\text{positive}) > \\cos(\\text{anchor}, \\text{negative})\\right)$$""")

    add_code("""try:
    from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator
except ImportError:
    from sentence_transformers.evaluation import TripletEvaluator

val_anchors = list(val_dataset["anchor"])
val_positives = list(val_dataset["positive"])
val_negatives = list(val_dataset["negative"])

evaluator = TripletEvaluator(
    anchors=val_anchors,
    positives=val_positives,
    negatives=val_negatives,
    name="egyptian_val_evaluator",
    show_progress_bar=True
)

# Evaluate BASE model performance before training
print(f"--- Baseline Pre-Trained Model Performance ({len(val_anchors):,} Validation Triplets) ---")
baseline_metrics = evaluator(embedding_model)

# Extract primary accuracy score from returned metrics dictionary
baseline_score = next(v for k, v in baseline_metrics.items() if "accuracy" in k)
print(f"Baseline Egyptian Triplet Accuracy: {baseline_score:.4f} ({baseline_score*100:.2f}%)")
""")

    # --- Training Args & Trainer ---
    add_md("""## 8. Training with `SentenceTransformerTrainer` (Optimized for L4)
On an **NVIDIA L4 GPU (24GB VRAM)**:
* `bf16=True` ensures high numerical precision without overflow risks.
* `per_device_train_batch_size=64` provides 63 in-batch negatives per sample.
* For 80,000 training triplets: **1,250 steps per epoch × 3 epochs = 3,750 total steps** (~16 minutes on L4!).""")

    add_code("""# Direct top-level imports avoid any deprecation warnings
from sentence_transformers import SentenceTransformerTrainingArguments, SentenceTransformerTrainer

output_dir = "./egyptian_arabic_embeddings_l4"

# Set evaluation frequency dynamically based on dataset scale
if len(train_dataset) >= 70000:
    eval_steps = 250
    logging_steps = 50
elif len(train_dataset) >= 30000:
    eval_steps = 150
    logging_steps = 50
else:
    eval_steps = 50
    logging_steps = 25

training_args = SentenceTransformerTrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=64,
    per_device_eval_batch_size=64,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    bf16=use_bf16,
    fp16=(not use_bf16 and torch.cuda.is_available()),
    eval_strategy="steps",  # Standard in transformers >= 4.40
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    logging_steps=logging_steps,
    load_best_model_at_end=True,
    metric_for_best_model="egyptian_val_evaluator_cosine_accuracy",
    greater_is_better=True,
    report_to="none"
)

trainer = SentenceTransformerTrainer(
    model=embedding_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    loss=train_loss,
    evaluator=evaluator
)

total_steps = (len(train_dataset) // 64) * 3
print(f"Starting training on L4 GPU ({total_steps:,} total steps)...")
trainer.train()
""")

    # --- Post-Training Evaluation ---
    add_md("""## 9. Post-Training Evaluation & Gain Verification
Measure the final accuracy on the unseen test triplets.""")

    add_code("""test_evaluator = TripletEvaluator(
    anchors=list(test_dataset["anchor"]),
    positives=list(test_dataset["positive"]),
    negatives=list(test_dataset["negative"]),
    name="egyptian_test_evaluator",
    show_progress_bar=True
)

test_metrics = test_evaluator(embedding_model)
test_score = next(v for k, v in test_metrics.items() if "accuracy" in k)

print(f"Final Egyptian Test Triplet Accuracy: {test_score:.4f} ({test_score*100:.2f}%)")
print(f"Accuracy Improvement: +{(test_score - baseline_score)*100:.2f}%")
""")

    # --- Live Retrieval Demo ---
    add_md("""## 10. Live Asymmetric Search Demo (RAG in Egyptian Arabic)
Test how the newly trained model matches diverse real-world Egyptian queries across multiple domains against a knowledge base.""")

    add_code("""import torch

# Multi-Domain Egyptian Knowledge Base Passages
knowledge_base = [
    "لو العملية اتعلقت أو الفلوس اتخصمت من حسابك وموصلتش للمستلم على انستاباي، فالمبلغ بيترد لحسابك البنكي تلقائياً خلال 24 ساعة، وتقدر تراجع الخط الساخن 15989.",
    "عشان تطلع بدل فاقد لبطاقة الرقم القومي مستعجل في نفس اليوم، بتتوجه لمكاتب السجل المدني النموذجية في المولات وتشتري استمارة VIP فئة 305 جنيه بالعباسية.",
    "لو كارت الكهرباء مسبوق الدفع مديك خطأ Err ومش راضي يشحن، امسح الشريحة الذهبية كويس بقطنة ناشفة وجرب تدخله والعداد فاصل أحمال أو اشحنه بـ NFC.",
    "تقدر تعمل طلب إرجاع للمنتج خلال 14 يوماً من تاريخ الاستلام بدون إبداء أسباب طالما المنتج بحالته الأصلية وفاتورة الشراء طبقاً لقانون حماية المستهلك.",
    "لتحويل سيارتك الملاكي للعمل بالغاز الطبيعي، توجه لأحد مراكز غازتك أو كارجاس ببطاقتك ورخصة السيارة، وبيتم الفحص والتركيب خلال 4 ساعات بالتقسيط بدون فوائد.",
    "لو نسيت متعلقاتك في سيارة أوبر، افتح التطبيق وادخل على 'نشاطك' ثم اختر الرحلة واضغط على 'الاتصال بالسائق بشأن غرض مفقود' دون إظهار رقمك الشخصي.",
    "للتظلم على مخالفات المرور إلكترونياً، ادخل على موقع النيابة العامة ppo.gov.eg وحدد رخصة المركبة واضغط 'تظلم' مع كتابة سبب التظلم والرد خلال 72 ساعة.",
    "القطار الكهربائي الخفيف LRT ينطلق من محطة عدلي منصور التبادلية بشرق القاهرة ويمر بمدن العبور والشروق وبدر وصولاً للعاصمة الإدارية والعاشر من رمضان.",
    "البنوك المصرية لا تطلب إطلاقاً كود التحقق السري المؤقت OTP أو أرقام البطاقة السرية هاتفياً؛ وفي حالة الشك اتصل فوراً بالخط الساخن لبنكك لوقف البطاقات."
]

# Encode knowledge base
corpus_embeddings = embedding_model.encode(knowledge_base, convert_to_tensor=True, normalize_embeddings=True)

def search_egyptian(query: str, top_k: int = 2):
    query_embedding = embedding_model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    cos_scores = torch.nn.functional.cosine_similarity(query_embedding, corpus_embeddings)
    top_results = torch.topk(cos_scores, k=top_k)
    
    print(f"\\n🔍 الاستفسار (Query): '{query}'")
    print("-" * 65)
    for score, idx in zip(top_results.values, top_results.indices):
        print(f"Score: {score.item():.4f} | أفضل إجابة: {knowledge_base[idx]}\\n")

# Test Diverse Queries in Colloquial Egyptian
search_egyptian("الفلوس اتسحبت من البنك ومسمعتش في انستاباي أعمل إيه؟")
search_egyptian("ضاعت بطاقتي وعايز اطلع واحدة مستعجلة في نفس اليوم")
search_egyptian("عايز ارجع الأوردر عشان المقاس مش مظبوط ومين بيدفع الشحن؟")
search_egyptian("نسيت الشنطة في التاكسي وعايز اكلم السواق ارجعها")
search_egyptian("عايز احول العربية غاز طبيعي وأقسط تمن الاسطوانة")
search_egyptian("حد اتصل بيا قالي كسبت في مسابقة وعايز كود الـ OTP أتصرف إزاي؟")
""")

    # --- Save and Export ---
    add_md("""## 11. Save and Export the Model
Save the fine-tuned model locally or push directly to Hugging Face Hub.""")

    add_code("""save_path = "./egyptian-camelbert-embeddings-100k"
embedding_model.save_pretrained(save_path)
print(f"Model successfully saved to {save_path}")

# Optional: Push to Hugging Face Hub
# from huggingface_hub import login
# login("YOUR_HF_TOKEN")
# embedding_model.push_to_hub("your-username/egyptian-arabic-embeddings")
""")

    with open("Egyptian_Arabic_Embedding_Model_Colab.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    print("Regenerated Egyptian_Arabic_Embedding_Model_Colab.ipynb supporting 100k, 50k & 10k datasets!")

if __name__ == "__main__":
    create_colab_notebook()
