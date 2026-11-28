"""Reduce CSV tables using row embeddings, random sampling or first rows."""
import argparse
import csv
import random
from pathlib import Path


DEFAULT_MODEL = 'jinaai/jina-embeddings-v2-base-en'


def read_csv(path, delimiter=None):
    with path.open(encoding='utf-8-sig', newline='') as f:
        if delimiter is None:
            sample = f.read(65536)
            f.seek(0)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
            except csv.Error:
                delimiter = ','
        reader = csv.reader(f, delimiter=delimiter)
        header = next(reader, None)
        if not header:
            raise ValueError('CSV has no header')
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f'Invalid number of fields at line {reader.line_num}')
            rows.append(row)
    return header, rows, delimiter


def clustering(rows, k, model, seed, batch_size):
    import numpy as np
    from sklearn.cluster import KMeans
    from scipy.spatial.distance import cdist

    # Same row serialization as embeddings.py: comma-separated nonempty cells.
    texts = [', '.join(value for value in row if value != '') for row in rows]
    embeddings = model.encode(texts, batch_size=batch_size,
                              convert_to_numpy=True, show_progress_bar=False)
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    kmeans.fit(embeddings)
    distances = cdist(embeddings, kmeans.cluster_centers_, 'euclidean')
    positions = []
    # Nearest actual row to each centroid, as in reducer.py.
    # Exclude previously selected positions to guarantee k distinct row indices.
    for j in range(k):
        idx = int(np.argmin(distances[:, j]))
        positions.append(idx)
        distances[idx, :] = np.inf
    return sorted(positions)


def select_rows(rows, k, method, seed=42, model=None, batch_size=32):
    if len(rows) <= k:
        return rows[:]
    if method == 'first':
        positions = range(k)
    elif method == 'random':
        positions = sorted(random.Random(seed).sample(range(len(rows)), k))
    elif method == 'clustering':
        positions = clustering(rows, k, model, seed, batch_size)
    else:
        raise ValueError(f'Unknown method: {method}')
    return [rows[i] for i in positions]


def write_csv(path, header, rows, delimiter):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, default=Path('reduced_tables'))
    parser.add_argument('--file', help='Process only this filename inside input_dir')
    parser.add_argument('--method', choices=['clustering', 'random', 'first', 'all'], default='all')
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--device', default=None, help='cuda, cpu, or automatic selection')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--delimiter', choices=[',', ';', '|', '\t'], default=None)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.k < 1 or args.batch_size < 1:
        parser.error('k and batch_size must be positive')
    if not args.input_dir.is_dir():
        parser.error('input_dir does not exist')
    files = [args.input_dir / args.file] if args.file else sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() == '.csv')
    methods = ['clustering', 'random', 'first'] if args.method == 'all' else [args.method]
    model = None
    failures = 0
    for path in files:
        try:
            if path.suffix.lower() != '.csv':
                raise ValueError('Input must be a CSV file')
            header, rows, delimiter = read_csv(path, args.delimiter)
        except Exception as exc:
            print(f'ERROR {path}: {exc}')
            failures += 1
            continue
        for method in methods:
            output = args.output_dir / method / path.name
            if output.exists() and not args.overwrite:
                print(f'SKIP {output} (already exists)')
                continue
            try:
                if output.resolve() == path.resolve():
                    raise ValueError('Output would overwrite the input CSV')
                if method == 'clustering' and len(rows) > args.k and model is None:
                    from sentence_transformers import SentenceTransformer
                    model = SentenceTransformer(args.model, trust_remote_code=True, device=args.device)
                reduced = select_rows(rows, args.k, method, args.seed, model, args.batch_size)
                write_csv(output, header, reduced, delimiter)
                print(f'{path.name} | {method}: {len(rows)} -> {len(reduced)} rows')
            except Exception as exc:
                print(f'ERROR {path.name} | {method}: {exc}')
                failures += 1
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
