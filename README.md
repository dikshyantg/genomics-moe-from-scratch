# Genomics Mixture-of-Experts from Scratch

A PyTorch implementation of a Mixture-of-Experts model for genomics-style classification.

The model learns this workflow:

```text
gene expression vector → router → top-k experts → classifier → tissue/cell-type label
```

## Why MoE for genomics?

Genomic datasets are heterogeneous. Different tissues, cell types, disease states, and molecular subtypes can follow different expression programs.

A Mixture-of-Experts model is useful because:

- experts can learn different expression patterns
- the router learns which expert should process each sample
- expert usage can be analyzed by tissue, cell type, or disease label

## Supported modes

### 1. Synthetic genomics demo

This repo includes a synthetic expression generator. Use this first to confirm the full pipeline runs.

### 2. Real expression matrix

You can replace the synthetic data with a real CSV from:

- GTEx tissue expression data
- single-cell RNA-seq cell-type data
- pseudobulk RNA-seq
- disease/control bulk RNA-seq
- normalized TPM/CPM/log-count matrix

Expected format:

```text
sample_id,gene_1,gene_2,gene_3,...,gene_N,label
S1,0.21,3.14,1.90,...,5.12,Liver
S2,2.11,0.12,4.80,...,1.20,Brain
```

## Repo structure

```text
genomics-moe-from-scratch/
├── configs/
│   └── genomics_moe.yaml
├── data/
│   ├── generate_synthetic_expression.py
│   └── dataset.py
├── models/
│   ├── expert.py
│   ├── router.py
│   ├── moe.py
│   ├── classifier.py
│   └── baseline.py
├── notebooks/
│   └── expert_usage_visualization.ipynb
├── scripts/
│   └── prepare_real_expression_csv.md
├── train.py
├── eval.py
├── utils.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/genomics-moe-from-scratch.git
cd genomics-moe-from-scratch

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Run synthetic demo

```bash
python data/generate_synthetic_expression.py
python train.py --config configs/genomics_moe.yaml
python eval.py --checkpoint outputs/best_model.pt --config configs/genomics_moe.yaml
```

## Interpret expert usage

After training, the repo saves:

```text
outputs/expert_usage.npy
outputs/expert_usage_by_class.csv
```

You can open:

```text
notebooks/expert_usage_visualization.ipynb
```

to see whether different classes are routed to different experts.

## Suggested real dataset projects

### GTEx tissue classifier

```text
Input: normalized gene expression
Output: tissue type
```

Possible MoE interpretation:

```text
Experts may specialize in tissue-specific expression programs.
```

### Single-cell RNA-seq cell-type classifier

```text
Input: cell gene-expression vector
Output: cell type
```

Possible MoE interpretation:

```text
Experts may specialize in immune, epithelial, stromal, or neuronal cell states.
```

### Disease subtype classifier

```text
Input: expression vector
Output: disease subtype
```

Possible MoE interpretation:

```text
Experts may specialize in subtype-specific molecular programs.
```

## Future upgrades

- load-balancing loss
- sparse expert capacity factor
- SHAP or integrated gradients for gene attribution
- expert-specific gene importance
- cross-validation
- GTEx tissue classifier
- single-cell cell-type classifier
- MoE autoencoder for unsupervised expression learning

## License

MIT License.
