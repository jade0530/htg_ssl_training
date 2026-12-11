"""Interpret RNA expression bundles and preserve raw-count QC."""
import numpy as np

EXPRESSION_LAYERS = ('normalized', 'raw')
CPM_SCALE = 10000


def bundle_expression_layer(provenance):
    """Historical bundles predate the layer marker and contain raw counts."""
    layer = provenance.get('expression_layer', 'raw')
    if layer not in EXPRESSION_LAYERS:
        raise ValueError(f'Unsupported expression layer: {layer!r}')
    return layer


def log_expression(values, layer, dtype=np.float32):
    """Transform one full detected-gene row before masking or sampling."""
    values = values.astype(np.float64)
    scaled = CPM_SCALE * values
    if layer == 'raw':
        scaled /= values.sum()
    return np.log1p(scaled).astype(dtype, copy=False)


def add_expression_qc(cells, matrix, layer):
    detected = matrix.getnnz(axis=1)
    if layer == 'raw':
        cells['raw_library_size'] = np.asarray(matrix.sum(axis=1)).ravel()
        cells['detected_gene_count'] = detected
        return

    if not {'raw_sum', 'nnz'} <= set(cells):
        raise ValueError('Normalized expression requires Census raw_sum and nnz metadata for raw-count QC.')
    raw_sum = cells.raw_sum.to_numpy(dtype=np.float64, na_value=np.nan)
    if (not np.isfinite(raw_sum).all() or (raw_sum < 0).any()
            or not np.array_equal(cells.nnz.to_numpy(), detected)
            or not np.array_equal(raw_sum > 0, detected > 0)):
        raise ValueError('Census normalized expression disagrees with raw-count QC metadata.')
    cells['raw_library_size'] = raw_sum
    cells['detected_gene_count'] = detected


def compare_expression_layers(raw, normalized):
    """Compare both preprocessing paths on a small, aligned Census query."""
    raw, normalized = (matrix.tocsr(copy=True) for matrix in (raw, normalized))
    for matrix in (raw, normalized):
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
    if (raw.shape != normalized.shape or not np.array_equal(raw.indptr, normalized.indptr)
            or not np.array_equal(raw.indices, normalized.indices) or (raw.getnnz(axis=1) == 0).any()):
        raise ValueError('Raw and normalized layers must agree on detected genes for every comparison cell.')

    differences = []
    for start, end in zip(raw.indptr[:-1], raw.indptr[1:]):
        previous = log_expression(raw.data[start:end], 'raw')
        current = log_expression(normalized.data[start:end], 'normalized')
        differences.append(np.abs(previous.astype(np.float64) - current))
    errors = np.concatenate(differences)
    return {
        'cells': raw.shape[0],
        'genes': raw.shape[1],
        'detected_entries': len(errors),
        'maximum_absolute_difference': float(errors.max()),
        'mean_absolute_difference': float(errors.sum() / (raw.shape[0] * raw.shape[1])),
        'mean_absolute_difference_detected_entries': float(errors.mean()),
    }
