# Semantic Matching with Multi-scale Discrete Representations for Healthcare Prediction

Official implementation of **Semantic Matching with Multi-scale Discrete Representations for Healthcare Prediction**.

This repository provides the code for two healthcare prediction tasks:

- **HMQRec**: Drug recommendation with multi-scale vector quantization for drug representation learning
- **HMQPre**: Disease prediction with hierarchical EHR encoding and optional pretrained drug embeddings

## Overview

The framework introduces:

- **Hierarchical EHR Encoding**: Dual-attention patch encoder for diagnoses, procedures, and medications with Fastformer-based sequence modeling
- **Multi-scale Vector Quantization (MSQ)**: Compact representation learning for drugs and diagnoses via residual quantization across multiple scales

## Project Structure

```
HMQ-main/
├── HMQRec/                    # Drug recommendation module
│   └── src/
│       ├── main.py            # Training entry point
│       ├── trainer.py         # DrugRec trainer
│       ├── config.yaml        # Configuration
│       ├── model/
│       │   ├── models.py      # DrugRec model
│       │   ├── base_models.py
│       │   └── modules.py     # VQ, EHR encoder, etc.
│       └── utils.py
├── HMQPre/                    # Disease prediction module
│   └── src/
│       ├── main.py            # Training entry point
│       ├── trainer.py         # DiseasePred trainer
│       ├── config.yaml        # Configuration
│       ├── model/
│       │   ├── models.py      # DiseasePred model
│       │   ├── base_models.py
│       │   ├── modules.py
│       │   └── cooccur_classifier.py
│       └── utils.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch >= 1.12.0
- See `requirements.txt` for full dependencies

```bash
pip install -r requirements.txt
```

## Data Format

The framework expects MIMIC-III style data. Place preprocessed files in your data directory:

- `records_final.pkl` - Patient records
- `voc_final.pkl` - Vocabulary (diagnosis, procedure, medication)
- `ddi_A_final.pkl`, `ddi_mask_H.pkl` - DDI matrices (HMQRec only)
- `atc3toSMILES.pkl`, `drug_smile.pkl`, `smile_sub_*.pkl` - Drug/SMILES data (HMQRec only)

## Quick Start

### HMQRec (Drug Recommendation)

1. Update `HMQRec/src/config.yaml` with your data paths
2. Run training:

```bash
cd HMQRec/src
python main.py
```

Override config via command line:
```bash
python main.py training.gpu=0 training.epochs=100
```

### HMQPre (Disease Prediction)

1. Update `HMQPre/src/config.yaml` with your data paths
2. Run training:

```bash
cd HMQPre/src
python main.py
```
