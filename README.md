# In-House Legal Intelligence System

A self-hosted Legal Natural Language Processing (NLP) pipeline built completely from scratch without external pretrained foundation models or closed commercial APIs. A custom **101M-parameter Grouped-Query Attention (GQA)** causal language model is pretrained on an **18.5 GB** Indian legal corpus and transferred across six downstream legal tasks.

## Overview

This project was developed as part of **CS781 Capstone** at **IIT Kanpur**.

The system operates under a strict **50M–300M parameter limit** and is designed to handle confidential legal workflows entirely in-house. It covers:

- Legal language model pretraining from scratch
- Named Entity Recognition (L-NER) and Rhetorical Role Prediction (RR)
- Court Judgment Prediction (CJPE) and Statute Identification (LSI)
- Abstractive Summarization and Prior Case Retrieval (PCR)

The project focuses on multi-task transfer learning from a single causal backbone using **Parameter-Efficient Fine-Tuning (PEFT)**, task-specific decoding, and hybrid retrieval.

## Key Features

- Custom **101M-parameter GQA** foundation model pretrained from scratch
- Custom **32,000-vocab byte-level BPE** tokenizer tailored to legal text
- Broad PEFT exploration: **LoRMA**, **LoRA**, **AdaLoRA**, **IA3**, **Houlsby Adapters**, **Prefix/Prompt Tuning**, and **Knowledge Distillation**
- Structure-preserving preprocessing (retains section numbers and citations)
- Constrained and hybrid decoding:
  - Viterbi-constrained BIO decoding (L-NER)
  - Ensemble + Viterbi transition smoothing (RR)
  - Repetition penalty + 3-gram blocking (Summarization)
  - Dense + lexical TF-IDF hybrid reranking (PCR)

## Model Architecture

The shared Phase-1 foundation model uses **Grouped-Query Attention (GQA)**:

- **Layers:** 12 Transformer blocks (LayerNorm, GELU FFN, learned positional embeddings)
- **Embedding Dimension:** 768
- **Attention Heads:** 12 Query heads / 4 KV heads (3:1 ratio)
- **Context Length:** 1,024 tokens
- **Parameters:** 101.0M (body) / ~126M (including untied LM head)
- **Tokenizer:** 32,000-vocab byte-level BPE (`1.205` tokens/word on test prompts)

## Training & Engineering

- **Corpus:** ~18.5 GB deduplicated Indian legal texts (Acts, High Courts, Supreme Court, Tribunals) from `Exploration-Lab/CS-781-Capstone`
- **Pretraining:** ~24,414 steps with AdamW (`3e-4` peak LR), FP16 autocast, gradient clipping (`1.0`)
- **Long-Document Handling:** Head+tail truncation (e.g., 512 + 256 tokens for CJPE/LSI; 256 + 96 for Summarization) and sliding windows (512 tokens, stride 256 for L-NER)
- **Imbalance & Calibration:** Class-weighted cross-entropy, clipped `pos_weight` BCE with post-hoc threshold calibration

## Results

Best **Codabench** scores achieved across all seven phases:

| Phase | Task | Best Method | Score |
| :--- | :--- | :--- | :--- |
| 1 | Legal LM Pretraining | GQA Foundation Model | **0.8174** |
| 2 | Legal Named Entity Recognition (L-NER) | GQA + LoRMA + Viterbi | **0.4746** |
| 3 | Rhetorical Role Prediction (RR) | 6-Model Ensemble + Viterbi | **0.4244** |
| 4 | Court Judgment Prediction (CJPE) | Layer Freezing (top 3 layers) | **0.6479** |
| 5 | Legal Statute Identification (LSI) | GPT-2 Full Fine-Tuning | **0.3316** |
| 6 | Abstractive Summarization | SwiGLU + LoRA | **0.8266** |
| 7 | Prior Case Retrieval (PCR) | Hybrid Reranking Pipeline | **0.4312** |

## Dataset

All scripts load data directly from Hugging Face (`Exploration-Lab/CS-781-Capstone`); raw data is not redistributed in this repository.

- **Acts:** 0.73 GB
- **Supreme Court:** 1.32 GB
- **Tribunals:** 6.48 GB
- **High Courts:** 10.67 GB
- **Post-deduplication total:** ~18.5 GB

## Repository Structure

- `code/phase1/` — Tokenizer & foundation model pretraining (GQA, GPT-2, SwiGLU, Prefix-LM)
- `code/phase2/` – `code/phase7/` — Downstream task training, evaluation, and submission scripts
- `report/` — Final compiled academic report (`CS781-CP-Himangshu-Mahato-261110027-report.pdf`)
