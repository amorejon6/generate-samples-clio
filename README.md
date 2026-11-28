# CSV Table Reduction Pipeline

A Python pipeline for generating reduced versions of CSV tables by selecting a configurable number of original rows. It supports semantic clustering based on row embeddings, random sampling, and selection of the first rows. The resulting CSV files can be used as compact table previews or as input for downstream tasks such as metadata generation and dataset discovery.

## Reduction methods

| Method | CLI value | Description |
| --- | --- | --- |
| Embedding-based clustering | `clustering` | Selects representative rows using K-Means over row embeddings. |
| Random sampling | `random` | Selects K row positions uniformly at random without replacement. |
| First K rows | `first` | Selects the first K data rows. |
| All methods | `all` | Generates one reduced CSV per method. |

All methods preserve the original column names, column order, cell values and relative order of selected rows. If a table contains K or fewer data rows, all available rows are retained. The header is not counted towards K.

### Embedding-based clustering

The clustering strategy uses `jinaai/jina-embeddings-v2-base-en` by default and follows these steps:

1. Serialize each row by joining nonempty cell values with `, `.
2. Generate an embedding for every row using Sentence Transformers, with configurable batch size.
3. Apply K-Means with K clusters, 10 initializations and a configurable random seed.
4. Compute Euclidean distances between row embeddings and cluster centroids.
5. For each centroid, select the closest row position that has not already been selected.
6. Sort the selected positions to preserve their original relative order and export the corresponding CSV rows.

The output contains actual rows from the input table, rather than synthetic centroid values. Distinct row positions are guaranteed, although rows with identical cell values may still appear in the output.

### Workflow

```mermaid
flowchart TD
    A[Input CSV] --> B[Read header and rows]
    B --> C{Reduction method}
    C --> D[Generate row embeddings]
    D --> E[K-Means clustering]
    E --> F[Select nearest unused rows to centroids]
    C --> G[Random sampling without replacement]
    C --> H[Select first K rows]
    F --> I[Write reduced CSV]
    G --> I
    H --> I
```

## Requirements and installation

Use Python 3 in an environment compatible with the dependencies. For clustering, install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install sentence-transformers numpy scipy scikit-learn
```

The `random` and `first` methods use only the Python standard library and do not require these packages. The embedding model is loaded lazily, only when clustering is required, and reused across tables. The first model load may require internet access to download its files. GPU acceleration is optional; a compatible PyTorch/CUDA environment is required for `--device cuda`. The script enables `trust_remote_code=True` when loading the embedding model; use only model repositories you trust.

## Usage

Generate all three reduced versions of every CSV in a directory:

```bash
python pipeline_csv_reduction.py --input_dir tables/ --output_dir reduced_tables/ --method all --k 10
```

Run clustering on a GPU:

```bash
python pipeline_csv_reduction.py --input_dir tables/ --method clustering --k 10 --device cuda
```

Generate random or first-row reductions:

```bash
python pipeline_csv_reduction.py --input_dir tables/ --method random --k 10 --seed 42
python pipeline_csv_reduction.py --input_dir tables/ --method first --k 10
```

Process a single CSV:

```bash
python pipeline_csv_reduction.py --input_dir tables/ --file example.csv --method all --k 5
```

Regenerate existing outputs (otherwise they are skipped):

```bash
python pipeline_csv_reduction.py --input_dir tables/ --method all --k 20 --overwrite
```

## Command-line arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--input_dir` | Required | Directory containing input CSV files. |
| `--output_dir` | `reduced_tables` | Root output directory. |
| `--file` | None | Process a single filename inside the input directory. |
| `--method` | `all` | `clustering`, `random`, `first`, or `all`. |
| `--k` | `10` | Maximum number of data rows per output; positive integer. |
| `--model` | `jinaai/jina-embeddings-v2-base-en` | Sentence Transformers model for row embeddings. |
| `--device` | Automatic | Embedding device, e.g. `cpu` or `cuda`. |
| `--batch_size` | `32` | Positive embedding batch size. |
| `--seed` | `42` | Random sampling and K-Means seed. |
| `--delimiter` | Automatic | Input delimiter: comma, semicolon, pipe or tab. |
| `--overwrite` | Disabled | Regenerate existing output files. |

Run `python pipeline_csv_reduction.py --help` for the built-in CLI help.

## Input and output example

Input (`tables/example.csv`):

```csv
City,Country,Population
Alicante,Spain,358720
Seville,Spain,687488
Madrid,Spain,3425416
Valencia,Spain,807693
```

Output for `--method first --k 2`:

```csv
City,Country,Population
Alicante,Spain,358720
Seville,Spain,687488
```

## Repository and output structure

```text
repository/
├── README.md
├── banner-footer.png
├── pipeline_csv_reduction.py
├── tables/
│   └── example.csv
└── reduced_tables/
    ├── clustering/
    │   └── example.csv
    ├── random/
    │   └── example.csv
    └── first/
        └── example.csv
```

Output files retain their original filenames and detected delimiters. Input discovery is non-recursive. Output paths are grouped by method, not by K, model or seed; use a different output directory or `--overwrite` when changing settings.

## CSV handling and reproducibility

- Reads UTF-8 CSV files, including files with a UTF-8 BOM, and writes UTF-8 output.
- Detects comma, semicolon, tab and pipe delimiters automatically, falling back to comma if detection fails.
- Preserves cell values as strings without numeric or date conversions, including leading zeros.
- Skips blank records and rejects records with a different number of fields from the header.
- Reports errors per file or method and returns a nonzero exit status if any processing fails.
- Uses a fixed seed by default for repeatable sampling and K-Means initialization; exact clustering results may vary across model versions, hardware and software environments.

## Limitations

Clustering embeds all input rows without preliminary sampling. The script stores the CSV rows and embeddings in memory and computes an N-by-K distance matrix (where N is the number of data rows). Very large tables may therefore require substantial memory and computation. Embedding batches reduce inference batch memory, but do not remove these overall storage requirements. The semantic quality of clustering depends on the embedding model and the row serialization; long rows may be truncated by the model. CSV quoting and line endings may be normalized during export, although parsed cell values are preserved.

## Funding and acknowledgements

This work is supported by the following funding programme:

- **Funding organization / institution:** Ministerio para la Transformación Digital y de la Función Pública.
- **Program or grant:** Convocatoria de ayudas programa de espacios de datos sectoriales para la transformación digital de los sectores productivos estratégicos mediante la creación de demostradores y casos de uso de espacios de compartición de datos.
- **Project code / reference:** `TSI-100121-2024-24`.

![Institutional funding banner: European Union – NextGenerationEU, Government of Spain, Ministerio para la Transformación Digital y de la Función Pública, Plan de Recuperación, Transformación y Resiliencia, and Universidad de Alicante](images/banner-footer.png)
