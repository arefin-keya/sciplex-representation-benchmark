# Data acquisition and provenance

sci-Plex 2 is a 24-hour small-molecule screen of A549 cells with BMS-345541, dexamethasone, nutlin-3a and vorinostat. The H5AD has 24,262 nucleus profiles by 58,347 gene columns. AnnData stores sparse raw expression counts in `X`, per-nucleus barcodes and treatment assignments in `obs`, and gene identifiers in `var`. The original GEO files allow an independent audit of the harmonized metadata. [Original study](https://doi.org/10.1126/science.aax6234) · [GEO series GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944) · [Sample GSM4150377](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150377) · [scPerturb release 10044268](https://zenodo.org/records/10044268)

| Public source filename | Local filename | Integrity check |
|---|---|---|
| `SrivatsanTrapnell2020_sciplex2.h5ad` | `sciplex2.h5ad` | Zenodo MD5 `12a48293a166a859f994551653a2ad8c`, plus recorded SHA-256 |
| `GSM4150377_sciPlex2_pData.txt.gz` | Same | SHA-256 of the verified source download |
| `GSM4150377_sciPlex2_hashSampleSheet.txt.gz` | Same | SHA-256 of the verified source download |

The H5AD is approximately 138 MiB. The GEO files are about 866 KiB and 1.7 KiB. A treatment hash such as `Dex_0.1_BC07` gives the series, source dose label and complete well. Wells are the experimental units. Verified zero-dose wells received vehicle only. Dex uses ethanol and the other series use DMSO. Profiles with ambiguous treatment hashes are excluded. Dose labels retain the source scale because concentration units were not reconciled. [Original annotation code](https://github.com/cole-trapnell-lab/sci-plex/blob/master/small_screen/Notebook_1_small_screen_analysis.R)

From the repository root, run:

```bash
python src/download_data.py
python src/download_data.py --check-only
```

The script reuses valid local files, downloads missing inputs to a temporary path and publishes a local file only after verification. [Exact URLs and SHA-256 values](../src/download_data.py)

The repository distributes derived benchmark outputs. Obtain the raw data and annotation files from their source records and cite the original study and harmonized release when using them. Consult the Zenodo record’s rights information for its H5AD. NCBI places no restrictions on GEO data distribution, while submitter or publisher rights can still apply. This project’s code does not convey rights to third-party data. [Zenodo record](https://zenodo.org/records/10044268) · [GEO data disclaimer](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)
