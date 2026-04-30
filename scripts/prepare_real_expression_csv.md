# Preparing a real expression matrix

Your real dataset should be converted into this format:

```text
sample_id,gene_A,gene_B,gene_C,...,label
S1,0.1,2.5,3.2,...,Liver
S2,1.4,0.2,5.9,...,Brain
```

## Recommended preprocessing

For bulk RNA-seq:

1. Remove genes with very low counts.
2. Normalize counts using CPM, TPM, DESeq2 VST, or edgeR normalization.
3. Log-transform if needed.
4. Select highly variable genes.
5. Save samples as rows and genes as columns.
6. Add one label column.

## Example using Scanpy

```python
import scanpy as sc
import pandas as pd

adata = sc.read_h5ad("your_file.h5ad")

sc.pp.filter_genes(adata, min_cells=10)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)

adata = adata[:, adata.var["highly_variable"]]

X = pd.DataFrame(
    adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X,
    index=adata.obs_names,
    columns=adata.var_names,
)

X.insert(0, "sample_id", adata.obs_names)
X["label"] = adata.obs["cell_type"].values
X.to_csv("data/real_expression.csv", index=False)
```

Then edit `configs/genomics_moe.yaml`:

```yaml
dataset:
  csv_path: data/real_expression.csv
```
