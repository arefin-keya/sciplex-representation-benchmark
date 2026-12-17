"""Cross-check the H5AD annotations against the original GEO release."""
import argparse
from pathlib import Path

import pandas as pd


def audit_metadata(metadata, geo_dir, out):
    """Verify cell-level hashes and count biological wells before QC."""
    h5ad = pd.read_csv(metadata, index_col='cell_barcode')
    original = pd.read_csv(geo_dir / 'GSM4150377_sciPlex2_pData.txt.gz', sep=r'\s+')
    original = original.set_index('Cell', verify_integrity=True)
    original.index.name = h5ad.index.name
    pd.testing.assert_index_equal(h5ad.index.sort_values(), original.index.sort_values())
    pd.testing.assert_series_equal(h5ad.top_oligo, original.top_oligo.reindex(h5ad.index))
    labels = pd.read_csv(
        geo_dir / 'GSM4150377_sciPlex2_hashSampleSheet.txt.gz',
        sep='\t', header=None, usecols=[0],
    )[0]
    if not labels.is_unique or set(labels) != set(h5ad.top_oligo.dropna()):
        raise ValueError('Original sample sheet and observed treatment hashes disagree.')

    observed = h5ad.loc[h5ad.top_oligo.notna()]
    parsed = observed.top_oligo.str.split('_', expand=True)
    pd.testing.assert_series_equal(parsed[0], observed.perturbation, check_names=False)
    pd.testing.assert_series_equal(pd.to_numeric(parsed[1]), observed.dose_value, check_names=False)
    pd.testing.assert_series_equal(parsed[2], observed.well, check_names=False)
    if h5ad.loc[h5ad.top_oligo.isna(), ['well', 'dose_value']].notna().any().any():
        raise ValueError('A cell without a source hash has a well or dose annotation.')

    inventory = observed.groupby(['well', 'top_oligo', 'perturbation', 'dose_value']).size()
    inventory = inventory.rename('cells_before_qc').reset_index()
    if not inventory.well.is_unique:
        raise ValueError('A source well identifier maps to multiple hash labels.')
    out.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(out / 'geo_well_audit.csv', index=False)
    print(f'{len(h5ad):,} cell annotations match GEO pData.')
    print(f'{len(inventory)} unique source treatment wells have one assigned hash each.')
    print(f'{(inventory.dose_value == 0).sum()} source wells are annotated zero-dose.')
    print(f'{h5ad.top_oligo.isna().sum()} cells have no source hash and are ineligible.')
    print(f'Original sample IDs: {sorted(original["sample"].unique())}')
    return inventory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('--geo-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    audit_metadata(args.metadata, args.geo_dir, args.out)
