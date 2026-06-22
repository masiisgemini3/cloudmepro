# Mesin Riset - RAG + Ensemble LLM + Human-in-the-Loop

Aplikasi penelitian otomatis untuk Google Colab dengan T4 GPU gratis.

## 📋 Deskripsi

Mesin Riset adalah aplikasi lengkap yang mengimplementasikan arsitektur:
- **RAG** (Retrieval-Augmented Generation)
- **Ensemble LLM** (5 model AI backup)
- **Human-in-the-Loop** (validasi manual di setiap tahap kritis)

## 🎯 12 Tahap Proses

| Tahap | Deskripsi | Output |
|-------|-----------|--------|
| 0 | Persiapan Lingkungan | Folder structure, dependencies |
| 1 | Input Bahan Support | metadata_input.xlsx |
| 2 | Input Hasil Review | review_metadata.json |
| 3 | Konfigurasi Output | Output type selection |
| 4 | Harvest 17 Sumber | harvested_metadata.xlsx |
| 5 | Teori Grand/Middle/Applied | theory.json |
| 6 | Ekstraksi Utuh | full.md + summary.md |
| 7 | 5W1H Extraction | 5w1h.json |
| 8 | Indexing | faiss.index + meta.csv |
| 9 | Generate Outline | outline.json |
| 10 | Generate per Bab | BAB_X_draft.docx |
| 11 | Validasi | Citation guard, DOI check |
| 12 | Export | DOCX/PDF final |

## 📦 Library Dependencies

```bash
pip install -r requirements.txt
```

### Core Libraries:
- `pymupdf4llm==0.0.8` - PDF to Markdown conversion
- `grobid-client-python==0.0.4` - Academic PDF parsing
- `sentence-transformers==3.0.1` - Embedding generation
- `faiss-cpu==1.8.0.post1` - Vector database
- `transformers==4.41.2` - HuggingFace models
- `bitsandbytes==0.43.1` - Quantization support
- `accelerate==0.30.1` - Model acceleration
- `langchain==0.2.0` - LLM orchestration
- `python-docx==1.1.2` - Word document handling
- `pandas==2.2.2` - Data manipulation

## 🗂️ Struktur Folder

```
mesin_riset/
├── input_support/          # Bahan support (PDF/DOCX)
│   ├── 01/                 # Max 30 files per folder
│   ├── 02/
│   └── ... (01-10)
├── input_review/           # Hasil review pembimbing
├── output/                 # Hasil akhir
├── theory/                 # Teori Grand/Middle/Applied
│   └── theory.json
├── faiss_index/            # Vector database
│   ├── faiss.index
│   └── meta.csv
├── extracted/              # Hasil ekstraksi
│   ├── *_full.md
│   └── *_summary.md
├── 5w1h/                   # 5W1H extraction
│   └── 5w1h.json
└── logs/                   # Log files
```

## 🚀 Cara Menggunakan

### 1. Inisialisasi

```python
from app import MesinRiset

app = MesinRiset(base_path="/workspace/mesin_riset")
```

### 2. Upload Bahan Support

```python
file_paths = ["/path/to/file1.pdf", "/path/to/file2.docx"]
metadata = app.tahap1_input_support(file_paths)
```

### 3. Input Review Pembimbing

```python
review_paths = ["/path/to/review.pdf"]
reviews = app.tahap2_input_review(review_paths)
```

### 4. Konfigurasi Output Type

```python
output_type = app.tahap3_konfigurasi_output()
# Pilihan: artikel, buku, buku_keislaman, buku_matematika, 
#          buku_bahasa_arab, skripsi, thesis, disertasi
```

### 5. Harvest Referensi

```python
keywords = ["machine learning", "education"]
refs = app.tahap4_harvest_references(
    keywords=keywords,
    year_range=(2020, 2024),
    doc_types=["artikel_jurnal", "conference"]
)
```

### 6. Ekstraksi Teori

```python
theory_data = app.tahap5_extract_theory(
    grand_docs=["path/to/grand1.pdf"],
    middle_docs=["path/to/middle1.pdf"],
    applied_docs=["path/to/applied1.pdf"]
)
```

### 7. Ekstraksi Full Dokumen

```python
doc_paths = ["path/to/doc1.pdf", "path/to/doc2.pdf"]
extracted = app.tahap6_full_extraction(doc_paths)
```

### 8. Ekstraksi 5W1H

```python
doc_ids = ["doc_id_1", "doc_id_2"]
five_w1h = app.tahap7_5w1h_extraction(doc_ids)
```

### 9. Indexing dengan FAISS

```python
doc_texts = ["text content 1", "text content 2"]
doc_metadata = [{"title": "Doc 1"}, {"title": "Doc 2"}]
app.tahap8_indexing(doc_texts, doc_metadata)
```

### 10. Generate Outline

```python
outline = app.tahap9_generate_outline(mode="ai_auto")
# Modes: ai_auto, manual, manual_with_ai_suggestion, ai_with_user_correction
```

## 🔬 Model AI yang Digunakan

### Embedding
- **Model**: `all-MiniLM-L6-v2`
- **Dimensi**: 384
- **Library**: sentence-transformers

### QA (5W1H)
- **Model**: `distilbert-base-cased-distilled-squad`
- **Task**: Question Answering

### Ensemble LLM (Tahap 10)
1. **Gemini 1.5 Pro** (API) - Utama
2. **Groq Llama-3.3-70B** - Cepat
3. **OpenRouter Qwen-72B** - Backup cloud
4. **Qwen 2.5-7B lokal** - 4.4GB
5. **Phi-3-mini lokal** - 2.3GB

### Cross-Encoder Reranking
- **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`

## 📊 8 Jenis Output Template

### 1. Artikel Ilmiah (Scopus Q1)
- Judul (Hook + Subjudul)
- Abstrak (5 keyword, 200-250 kata)
- Pendahuluan (7 paragraf wajib)
- Metode (terstruktur)
- Hasil (data & bukti)
- Diskusi (debat akademik)
- Konklusi
- Daftar Pustaka (APA 7)

### 2. Buku Monograf
- Prakata
- Bab 1-5 (Pendahuluan hingga Penutup)

### 3. Buku Keislaman
- Berorientasi dalil naqli
- Ayat & Hadits pokok

### 4. Buku Matematika/Teknis
- Rumus, model, pembuktian

### 5. Buku Bahasa Arab
- Nahwu/Sharaf, Balaghah, Adab

### 6-8. Skripsi/Thesis/Disertasi
- Struktur formal DIKTI

## 🔍 Istilah Teknis Penting

- **RAG**: Retrieval-Augmented Generation
- **Embedding**: Representasi vektor teks
- **Vector Search**: Pencarian berbasis kesamaan vektor
- **Cross-Encoder Reranking**: Re-ranking hasil pencarian
- **Quantization 4-bit (QLoRA)**: Kompresi model
- **BitsAndBytes**: Library quantization
- **Device Map Auto**: Distribusi model ke GPU/CPU
- **Fallback Chain**: Rantai backup model
- **Human-in-the-Loop**: Validasi manusia di proses

## ⚙️ Konfigurasi

Edit `config.py` untuk menyesuaikan:
- Output types
- Reference sources (17 sumber)
- Document types
- Model paths
- Batasan folder (max 30 file/folder)

## 📝 Metadata Files

- `metadata_input.xlsx` - Metadata input support
- `review_metadata.json` - Metadata review
- `harvested_metadata.xlsx` - Metadata harvesting
- `theory.json` - Teori Grand/Middle/Applied
- `extraction_metadata.json` - Metadata ekstraksi
- `5w1h.json` - Hasil ekstraksi 5W1H
- `outline.json` - Outline karya

## 🛠️ Quality Control

### Tahap 11: Validasi
- **Citation Guard**: `rapidfuzz` untuk cek sitasi
- **DOI Check**: `habanero.Crossref()` untuk validasi DOI
- **Link Check**: `requests.head` untuk cek URL aktif

### Tahap 12: Export
- **DOCX**: `python-docx`
- **PDF**: `reportlab`
- **Merge**: `pypdf.PdfMerger`

## 💡 Best Practices

1. **Manajemen Folder**: Max 30 file per folder untuk stabilitas memori
2. **Batch Processing**: Bagi 50 dokumen jadi 3 batch (5+5+5)
3. **Reranking**: Dari 50 → rerank jadi 15 teratas
4. **Fallback**: Selalu siap dengan 5 AI backup
5. **Human Validation**: Stop di quality gate untuk persetujuan

## 📄 License

Dibuat oleh Konsorsium 50 Profesor
Versi: 1.0.0

## 🤝 Kontribusi

Untuk development lebih lanjut, silakan fork dan submit pull request.

---

**Catatan**: Aplikasi ini dirancang untuk Google Colab dengan T4 GPU gratis. Beberapa fitur memerlukan koneksi internet untuk API calls.
