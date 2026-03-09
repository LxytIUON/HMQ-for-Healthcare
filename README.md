# Hierarchical EHR Encoding and Multi-scale Quantization for Healthcare Predictions

Official implementation of **Hierarchical EHR Encoding and Multi-scale Quantization for Healthcare Predictions**.

This repository provides the code for two healthcare prediction tasks:

- **HMQRec**: Drug recommendation with multi-scale vector quantization for drug representation learning
- **HMQPre**: Disease prediction with hierarchical EHR encoding and optional pretrained drug embeddings

## Overview

The framework introduces:

- **Hierarchical EHR Encoding**: Dual-attention patch encoder for diagnoses, procedures, and medications with Fastformer-based sequence modeling
- **Multi-scale Vector Quantization (MSQ)**: Compact representation learning for drugs and diagnoses via residual quantization across multiple scales
- **Knowledge Transfer**: Pretrained drug embeddings from HMQRec can be transferred to HMQPre for improved disease prediction

## Project Structure

```
HMQ-main/
├── HMQRec/                    # Drug recommendation module
│   └── src/
│       ├── main.py            # Training entry point
│       ├── trainer.py         # DrugRec trainer
│       ├── config.yaml        # Configuration
│       ├── extract_drug_embeddings.py  # Extract drug embeddings from trained model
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
│       ├── test_pretrained_embeddings.py  # Test fusion strategies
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

### Using Pretrained Drug Embeddings

1. Train HMQRec and obtain a checkpoint
2. Extract drug embeddings:

```bash
python HMQRec/src/extract_drug_embeddings.py \
    --model_path /path/to/checkpoint.model \
    --data_root /path/to/data/ \
    --output_path /path/to/drug_emb_final.pkl
```

3. Enable in HMQPre config:
```yaml
model:
  pretrained_drug_emb:
    enabled: true
    path: "/path/to/drug_emb_final.pkl"
    fusion_mode: "concat"  # or "weighted", "replace"
    aggregation: "sum"     # or "mean", "attention"
```

## Configuration

Both modules use [Hydra](https://hydra.cc/) for configuration. Key options:

**HMQRec:**
- `model.vq.enabled` - Enable drug multi-scale quantization
- `model.use_1d_vq` - Use 1D or 2D vector quantization
- `model.sequence.use_fastformer` - Use Fastformer for sequence encoding

**HMQPre:**
- `model.pretrained_drug_emb.*` - Pretrained embedding settings
- `model.use_diag_vq` - Diagnosis multi-scale quantization
- `model.use_graph_enhance` - Graph enhancement for diagnoses

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{hmq2025,
  title   = {Hierarchical EHR Encoding and Multi-scale Quantization for Healthcare Predictions},
  author  = {},
  journal = {},
  year    = {2025}
}
```

## License

[Specify your license here]
