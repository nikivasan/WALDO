# Where's Waldo

By Niki Vasan, William Stevens, Ethan Haarer  
*(Vision-Language Models • Geolocation • Fine-tuning + RAG)*

---

## Project Overview

**Where’s Waldo (WALDO)** is a lightweight vision-language geolocation project that combines **LoRA-based supervised fine-tuning** on **Google Street View (GSV)** with optional **retrieval-augmented generation (RAG)** at inference. The core idea is a **fine-tune-then-RAG** pipeline that targets more accessible, fine-grained localization for resource-constrained settings.

---

## Repo Overview
```
WALDO/
├── datasets/
│   ├── data-gen/                 # Dataset preparation and locatability utilities/scripts
│   └── gsv-csv/                  # GSV metadata CSVs (images not included)
│
├── RAG/
│   ├── building_faiss_forRAG/    # FAISS index construction + retrieval setup
│   ├── testing/                  # Retrieval + evaluation utilities
│   └── visualizing/              # Qualitative analysis + visualization
│
├── finetune/
│   ├── v2/                       # LoRA SFT on GSV (30k) with standard CE loss
│   └── v3/                       # LoRA SFT on GSV (30k) with coordinate-span-weighted CE
│
├── WALDO_Final.pdf               # Final report
├── VLM Final Project Presentation.pdf
└── README.md
```

## Method Summary (at a glance)

- **Backbones:** Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct  
- **Adaptation:** Parameter-efficient **LoRA SFT**  
- **Data:** ~30k **GSV** images with locatability-aware thresholding  
- **Training strategy:** **Easy → Medium → Hard** curriculum  
- **Losses:**
  - `finetune/v2`: Standard token-level **cross-entropy**
  - `finetune/v3`: **Coordinate-span-weighted CE** using `<coord>...</coord>` targets  
- **Inference:** Optional **FAISS-based RAG**

---

**Notes**
- **GSV images are not included** in this repository.
- The `datasets/gsv-csv/` folder contains metadata and image paths expected by the training and evaluation scripts.
- The `RAG/` folder consolidates all retrieval-related experiments and utilities.




