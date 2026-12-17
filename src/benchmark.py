"""Shared input, training, geometry and probe functions for the seven-experiment benchmark."""
import hashlib
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = 'https://zenodo.org/records/10044268/files/SrivatsanTrapnell2020_sciplex2.h5ad?download=1'

MD5 = '12a48293a166a859f994551653a2ad8c'

def download(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path
    if not path.exists():
        candidate = path.with_suffix('.part')
        urllib.request.urlretrieve(URL, candidate)
    with candidate.open('rb') as f:
        actual = hashlib.file_digest(f, 'md5').hexdigest()
    if actual != MD5:
        raise ValueError(f'sci-Plex 2 checksum mismatch for {candidate}: {actual}')
    if candidate != path:
        candidate.replace(path)
    print(f'Verified sci-Plex 2 MD5: {actual}', flush=True)
    return path

def load(path, out, min_counts=500, min_genes=200, min_cells=20):
    import scanpy as sc
    a = sc.read_h5ad(path)
    a.var_names_make_unique()
    a.obs.to_csv(out/'metadata_original.csv.gz')
    print(a, '\nMetadata columns:', list(a.obs.columns), '\nLayers:', list(a.layers))
    required = {'perturbation','dose_value','well'}
    if not required.issubset(a.obs.columns): raise ValueError(f'Missing metadata: {required-set(a.obs.columns)}')
    # Harmonizer constructs X from UMI counts; verify rather than assume.
    x = sparse.csr_matrix(a.layers['counts'] if 'counts' in a.layers else a.X)
    x.eliminate_zeros()
    if not np.isfinite(x.data).all() or (x.data<0).any() or not np.equal(x.data,np.round(x.data)).all():
        raise ValueError('No validated nonnegative integer count matrix. Inspect data before proceeding.')
    a.X = x
    o = a.obs.copy()
    o['drug_raw'] = o.perturbation.astype('string')
    o['dose'] = pd.to_numeric(o.dose_value, errors='coerce')
    o['group'] = o.well.astype('string').str.strip()
    # Do not treat missing hash annotations as true vehicle controls.
    valid = o.group.notna() & ~o.group.str.lower().isin(['','nan','none','na']) & np.isfinite(o.dose) & (o.dose>=0) & o.drug_raw.notna()
    o['drug'] = o.drug_raw.astype(str)
    o.loc[o.dose.eq(0),'drug'] = 'zero_dose'
    valid &= ~(o.dose.gt(0) & o.drug_raw.str.lower().isin(['control','dmso','vehicle','none','nan']))
    o['total_counts'] = np.asarray(x.sum(axis=1)).ravel()
    o['n_genes'] = x.getnnz(axis=1)
    check = o.loc[valid].groupby('group', observed=True)[['drug_raw','dose']].nunique()
    if (check > 1).any().any():
        raise ValueError('Well identifiers span multiple conditions. Inspect the source well assignments.')
    passes_cell_qc = (o.total_counts>=min_counts) & (o.n_genes>=min_genes)
    well_counts = o.loc[valid & passes_cell_qc, 'group'].value_counts()
    passes_well_qc = o.group.isin(well_counts[well_counts >= min_cells].index)
    o['eligible'] = valid & passes_cell_qc & passes_well_qc
    o['qc_status'] = np.select(
        [~valid.to_numpy(dtype=bool), ~passes_cell_qc.to_numpy(), ~passes_well_qc.to_numpy()],
        ['invalid_annotation', 'below_cell_threshold', 'below_well_threshold'],
        default='included',
    )
    o.to_csv(out/'cell_qc.csv.gz')
    a.obs = o
    a = a[o.eligible.to_numpy()].copy()
    a.obs['group'] = a.obs.group.astype(str)
    a.obs.groupby(['drug','dose','group'],observed=True).size().rename('n_cells').reset_index().to_csv(out/'well_inventory.csv',index=False)
    coverage = a.obs.groupby(['drug','dose'],observed=True).agg(cells=('group','size'),wells=('group','nunique'))
    coverage.to_csv(out/'condition_coverage.csv'); print(coverage)
    if 'zero_dose' not in a.obs.drug.values: raise ValueError('No annotated zero-dose controls. Verify source annotations; do not silently relabel unknown controls.')
    fig,ax=plt.subplots(1,2,figsize=(9,3)); ax[0].hist(o.total_counts,bins=50); ax[0].set(xlabel='UMI counts',ylabel='Cells'); ax[1].hist(o.n_genes,bins=50); ax[1].set(xlabel='Detected genes'); fig.tight_layout(); fig.savefig(out/'00_qc.png',dpi=150); plt.close(fig)
    return a

def preprocess(a,tr,te,n_genes):
    import scanpy as sc
    norm=a.copy(); sc.pp.normalize_total(norm,target_sum=1e4); sc.pp.log1p(norm)
    train=norm[tr].copy(); sc.pp.highly_variable_genes(train,n_top_genes=min(n_genes,a.n_vars),flavor='seurat')
    genes=train.var_names[train.var.highly_variable]
    if not len(genes): raise ValueError('No HVGs selected')
    x=norm[:,genes].X.toarray().astype(np.float32)
    return x[tr],x[te],a[tr,genes].copy(),a[te,genes].copy(),genes

class AE(nn.Module):
    def __init__(self,p,d):
        super().__init__(); self.encoder=nn.Sequential(nn.Linear(p,256),nn.ReLU(),nn.Linear(256,d)); self.decoder=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Linear(256,p))
    def forward(self,x): return self.decoder(self.encoder(x))

def fit_ae(xtr,xte,d,epochs,seed,device='cpu'):
    torch.manual_seed(seed); model=AE(xtr.shape[1],d).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
    dl=DataLoader(TensorDataset(torch.from_numpy(xtr)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for (x,) in dl:
            x=x.to(device); opt.zero_grad(); loss=nn.functional.mse_loss(model(x),x); loss.backward(); opt.step(); total+=loss.item()*len(x)
        history.append(total/len(xtr))
    model.eval()
    def encode(x):
        with torch.no_grad(): return np.concatenate([model.encoder(torch.from_numpy(b).to(device)).cpu().numpy() for b in np.array_split(x,max(1,int(np.ceil(len(x)/1024))))])
    return encode(xtr),encode(xte),history,model

def fit_scvi(tr,te,d,epochs,seed,device):
    import scvi
    scvi.settings.seed=seed
    scvi.model.SCVI.setup_anndata(tr) # no treatment, dose or well covariates
    model=scvi.model.SCVI(tr,n_latent=d,gene_likelihood='nb',n_hidden=128,n_layers=1)
    model.train(max_epochs=epochs,train_size=1.0,accelerator='cpu' if device=='cpu' else 'gpu',devices=1,early_stopping=False,enable_progress_bar=False)
    return model.get_latent_representation(),model.get_latent_representation(adata=te),model

def geometry(x,z,seed=42,max_cells=1500):
    rng=np.random.default_rng(seed); ids=rng.choice(len(x),min(len(x),max_cells),replace=False); x=x[ids]; z=z[ids]
    kmax=min(50,len(x)-1)
    if kmax<1: raise ValueError('Need at least two test cells')
    # Query training matrix implicitly: sklearn excludes the point itself.
    nx=NearestNeighbors(n_neighbors=kmax).fit(x).kneighbors(return_distance=False)
    nz=NearestNeighbors(n_neighbors=kmax).fit(z).kneighbors(return_distance=False)
    res={f'knn_{k}':float(np.mean([len(set(a[:k])&set(b[:k]))/k for a,b in zip(nx,nz)])) for k in (10,20,50) if k<=kmax}
    res['distance_spearman']=float(spearmanr(pdist(x),pdist(z)).statistic)
    return res

def weights(groups):
    counts=pd.Series(groups).value_counts(); w=1/pd.Series(groups).map(counts).to_numpy(); return w/w.mean()

def classifier(x,y,g):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
    m.fit(x,y,logisticregression__sample_weight=weights(g)); return m
