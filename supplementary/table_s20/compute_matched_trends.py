"""Matched MAM trend benchmark for R2-R1.33, retaining the published TFDI domain.

Use the original seasonal aggregation and Sen estimator and the same TFPW/BH
implementation as the first-revision TFDI analysis. No source is overwritten.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy.stats import kendalltau, theilslopes, spearmanr
import scipy

sys.stdout.reconfigure(encoding="utf-8")
# Paths are supplied by --config, relative to its data_root.
ORIGINAL_CODE = Path(__file__)
REFERENCE = Path(__file__).with_name("Table_S20_matched_TFDI_TVDI_MAM_trends.csv")
YEARS = np.arange(2003,2023)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, data):
    with path.open('w',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def lag_corr(z,valid):
    ncol=z.shape[1]
    m=valid[1:]&valid[:-1];n=m.sum(axis=0).astype(float)
    a=z[:-1];b=z[1:]
    sx=np.where(m,a,0).sum(axis=0);sy=np.where(m,b,0).sum(axis=0)
    sxx=np.where(m,a*a,0).sum(axis=0);syy=np.where(m,b*b,0).sum(axis=0);sxy=np.where(m,a*b,0).sum(axis=0)
    cov=sxy-sx*sy/np.maximum(n,1);vx=sxx-sx*sx/np.maximum(n,1);vy=syy-sy*sy/np.maximum(n,1)
    rho=np.full(ncol,np.nan);ok=(n>=3)&(vx>0)&(vy>0);rho[ok]=cov[ok]/np.sqrt(vx[ok]*vy[ok]);return np.clip(rho,-0.99,0.99)

def bh(p):
    q=np.full_like(p,np.nan,float);ok=np.isfinite(p);v=p[ok];order=np.argsort(v);ranked=v[order];adj=ranked*len(v)/np.arange(1,len(v)+1);adj=np.minimum.accumulate(adj[::-1])[::-1];back=np.empty_like(adj);back[order]=np.minimum(adj,1);q[ok]=back;return q

def legacy_functions():
    return lag_corr, bh


def slopes(y):
    out=np.full(y.shape[1],np.nan)
    i,j=np.triu_indices(20,1)
    for start in range(0,y.shape[1],4096):
        v=y[:,start:start+4096]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            out[start:start+4096]=np.nanmedian((v[j]-v[i])/(j-i)[:,None],axis=0)
    out[np.isfinite(y).sum(axis=0)<14]=np.nan
    return out


def significance(y32, slope, lag_corr, bh, name):
    t=np.arange(20,dtype=float)
    valid=np.isfinite(y32)
    eligible=(valid.sum(axis=0)>=14)&np.isfinite(slope)
    residual=y32-slope[None,:]*t[:,None]
    rho=lag_corr(residual,valid)
    rho=np.where(np.isfinite(rho),np.maximum(rho,0),0)
    rho[~eligible]=np.nan
    whitened=y32.copy()
    for k in range(1,20):
        good=valid[k]&valid[k-1]&eligible
        whitened[k,good]=(residual[k,good]-rho[good]*residual[k-1,good])+slope[good]*t[k]
    p=np.full(slope.shape,np.nan)
    positions=np.flatnonzero(eligible)
    for done,j in enumerate(positions,1):
        good=valid[:,j]
        p[j]=kendalltau(t[good],whitened[good,j]).pvalue
        if done%30000==0: print(name,'TFPW',done,'/',len(positions),flush=True)
    q=bh(p)
    return rho,p,q


def main():
    if OUT.exists() and ('--resume' not in sys.argv or (OUT/'data/methods.json').exists()):
        raise RuntimeError('Output exists or is complete; resume is limited to this unfinished analysis.')
    OUT.mkdir(parents=True,exist_ok=True)
    data=OUT/'data'; data.mkdir(exist_ok=True)
    audit=OUT/'audit';audit.mkdir(exist_ok=True)
    manifest=[]
    def record(p):
        manifest.append({'path':str(p),'bytes':Path(p).stat().st_size,'sha256':sha(p)})
    record(MASK); record(ORIGINAL_CODE); record(SLOPE);record(TFDI_P);record(TFDI_Q)
    with rasterio.open(TFDI_Q) as ds:
        q_domain=ds.read(1);mask=np.isfinite(q_domain);profile=ds.profile.copy()
        if ds.nodata is not None: mask &= q_domain != ds.nodata
    rr,cc=np.where(mask);N=len(rr)
    assert N==183529
    def read_vec(p):
        with rasterio.open(p) as ds:
            for key in ('height','width','crs','transform'):
                assert ds.profile[key]==profile[key],(str(p),key)
            a=ds.read(1)[rr,cc].astype(np.float64)
            if ds.nodata is not None:a[a==ds.nodata]=np.nan
            a[a<=-9999]=np.nan
        return a
    annual64={};annual32={};month_counts={}
    cache_path=data/'annual_MAM_series_on_fixed_mask.npz'
    cache=np.load(cache_path) if cache_path.exists() else None
    for index,folder in MONTHLY.items():
        if cache is not None:
            assert np.array_equal(cache['row'],rr) and np.array_equal(cache['col'],cc)
            annual64[index]=cache[index];annual32[index]=cache[index+'_tfpw_input'];month_counts[index]=cache[index+'_valid_months']
            for year in YEARS:
                for month in (3,4,5):record(folder/f'{index}_Monthly_{year}_{month:02d}.tif')
            print(index,'LOADED SAVED ANNUAL CACHE',flush=True)
            continue
        a=np.full((20,3,N),np.nan,np.float32)
        for iy,year in enumerate(YEARS):
            for im,month in enumerate((3,4,5)):
                p=folder/f'{index}_Monthly_{year}_{month:02d}.tif'
                record(p);a[iy,im]=read_vec(p).astype(np.float32)
            if (iy+1)%5==0: print(index,'MONTHS LOADED',iy+1,'years',flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            annual64[index]=np.nanmean(a.astype(np.float64),axis=1)
            annual32[index]=np.nanmean(a,axis=1)
        month_counts[index]=np.isfinite(a).sum(axis=1).astype(np.uint8)
    if cache is None:
        del a
        np.savez_compressed(cache_path,row=rr,col=cc,years=YEARS,
            TFDI=annual64['TFDI'],TVDI=annual64['TVDI'],TFDI_tfpw_input=annual32['TFDI'],TVDI_tfpw_input=annual32['TVDI'],
            TFDI_valid_months=month_counts['TFDI'],TVDI_valid_months=month_counts['TVDI'])
    else:cache.close()

    n={k:np.isfinite(v).sum(axis=0) for k,v in annual64.items()}
    same_years=np.all(np.isfinite(annual64['TFDI'])==np.isfinite(annual64['TVDI']),axis=0)
    same_months=np.all(month_counts['TFDI']==month_counts['TVDI'],axis=0)
    pair_eligible=(n['TFDI']>=14)&(n['TVDI']>=14)
    support={'fixed_mask_n':183532,'analysis_support_n':N,'eligible_n':{k:int((v>=14).sum()) for k,v in n.items()},
        'common_eligible_n':int(pair_eligible.sum()),'common_eligible_with_different_years':int((pair_eligible&~same_years).sum()),
        'common_eligible_with_different_valid_month_counts':int((pair_eligible&~same_months).sum()),
        'valid_year_histogram':{k:{str(i):int((v==i).sum()) for i in np.unique(v)} for k,v in n.items()}}
    print('TEMPORAL SUPPORT',json.dumps(support),flush=True)
    write_json(audit/'temporal_support.json',support)

    saved_slope=read_vec(SLOPE);saved_p=read_vec(TFDI_P);saved_q=read_vec(TFDI_Q)
    s={k:slopes(v) for k,v in annual64.items()}
    assert np.array_equal(np.isfinite(s['TFDI']),np.isfinite(saved_slope))
    delta=np.abs(s['TFDI']-saved_slope)
    maxdiff=float(np.nanmax(delta))
    assert maxdiff<1e-14,maxdiff
    rng=np.random.default_rng(20260914)
    sample=rng.choice(np.flatnonzero(pair_eligible),size=256,replace=False)
    verification=[]
    for k in ('TFDI','TVDI'):
        for j in sample:
            good=np.isfinite(annual64[k][:,j]);v=annual64[k][good,j]
            reference=theilslopes(v,np.arange(20,dtype=float)[good])[0]
            verification.append({'index':k,'row':int(rr[j]),'col':int(cc[j]),'slope':s[k][j],'scipy_slope':reference,'abs_diff':abs(s[k][j]-reference)})
    assert max(r['abs_diff'] for r in verification)<1e-14
    write_csv(audit/'Sen_slope_scipy_checks.csv',verification)
    lag_corr,bh=legacy_functions()
    rho={};p={};q={}
    for k in ('TFDI','TVDI'):
        rho[k],p[k],q[k]=significance(annual32[k],s[k],lag_corr,bh,k)
        print(k,'full-domain significant drying',float(np.mean((s[k]>0)[np.isfinite(q[k])]& (q[k][np.isfinite(q[k])]<.05))*100),flush=True)
    finite=np.isfinite(saved_q)&np.isfinite(q['TFDI'])
    reproduce={'slope_max_abs_diff':maxdiff,'tfdi_p_max_abs_diff':float(np.nanmax(np.abs(p['TFDI']-saved_p))),
        'tfdi_q_max_abs_diff':float(np.nanmax(np.abs(q['TFDI']-saved_q))),
        'tfdi_q005_class_changes':int(np.sum((q['TFDI'][finite]<.05)!=(saved_q[finite]<.05))),
        'tfdi_valid_domain_changes':int(np.sum(np.isfinite(saved_q)!=np.isfinite(q['TFDI'])))}
    write_json(audit/'TFDI_reproduction.json',reproduce)
    print('TFDI REPRODUCTION',json.dumps(reproduce),flush=True)
    assert reproduce['tfdi_q005_class_changes']==0 and reproduce['tfdi_valid_domain_changes']==0
    assert reproduce['tfdi_p_max_abs_diff']<1e-6 and reproduce['tfdi_q_max_abs_diff']<1e-6
    # Assess the few pixels with different missing years. This audit does not
    # replace either index's primary result or impose a new annual mask.
    mismatched=np.flatnonzero(pair_eligible&~same_years)
    support_sensitivity={'affected_pixels':len(mismatched),'indices':{}}
    for k in ('TFDI','TVDI'):
        alt_s=s[k].copy();alt_p=p[k].copy()
        if len(mismatched):
            shared=np.isfinite(annual64['TFDI'][:,mismatched])&np.isfinite(annual64['TVDI'][:,mismatched])
            a64=annual64[k][:,mismatched].copy();a64[~shared]=np.nan
            a32=annual32[k][:,mismatched].copy();a32[~shared]=np.nan
            sl=slopes(a64)
            _,pv,_=significance(a32,sl,lag_corr,bh,k+' COMMON-YEAR AUDIT')
            alt_s[mismatched]=sl;alt_p[mismatched]=pv
        alt_q=bh(alt_p)
        good=np.isfinite(q[k])&np.isfinite(alt_q)
        support_sensitivity['indices'][k]={
            'mean_slope_change':float(np.nanmean(alt_s)-np.nanmean(s[k])),
            'slope_direction_changes':int(np.sum(np.sign(alt_s[good])!=np.sign(s[k][good]))),
            'q005_status_changes':int(np.sum((alt_q[good]<.05)!=(q[k][good]<.05))),
            'significant_drying_percentage_point_change':float(((alt_s[good]>0)&(alt_q[good]<.05)).mean()*100-((s[k][good]>0)&(q[k][good]<.05)).mean()*100)}
    write_json(audit/'common_year_support_sensitivity.json',support_sensitivity)
    # Preserve the exact published TFDI values. Match the archived q raster precision for TVDI.
    s['TFDI']=saved_slope;p['TFDI']=saved_p;q['TFDI']=saved_q
    q['TVDI']=q['TVDI'].astype(np.float32).astype(np.float64)
    paired=np.isfinite(s['TFDI'])&np.isfinite(s['TVDI'])&np.isfinite(q['TFDI'])&np.isfinite(q['TVDI'])
    region_code=np.zeros(N,np.uint8)
    for code,(region,suffix) in enumerate(REGION_FILES.items(),1):
        path=suffix;record(path)
        with rasterio.open(path) as src:
            source=src.read(1);valid=np.isin(source,[-3,-2,-1,0,1,2,3])
            if src.nodata is not None:valid &= source!=src.nodata
            dest=np.zeros((profile['height'],profile['width']),np.uint8)
            reproject(valid.astype(np.uint8),dest,src_transform=src.transform,src_crs=src.crs,
                dst_transform=profile['transform'],dst_crs=profile['crs'],src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
        selected=dest[rr,cc]==1
        assert not np.any((region_code>0)&selected),(region,'overlap')
        region_code[selected]=code
    assert np.all(region_code[paired]>0)
    rows=[];agreement=[]
    for region,reg in [('Overall',np.ones(N,bool))]+[(r,region_code==i) for i,r in enumerate(REGION_FILES,1)]:
        use=paired&reg;den=int(use.sum())
        for k in ('TFDI','TVDI'):
            pos=(s[k]>0);neg=(s[k]<0);sig=q[k]<.05
            rows.append({'region':region,'index':k,'common_valid_n':den,'mean_sen_slope':float(np.mean(s[k][use])),
                'median_sen_slope':float(np.median(s[k][use])),
                'significant_drying_n':int((use&pos&sig).sum()),'significant_drying_percent':float((use&pos&sig).sum()/den*100),
                'significant_wetting_n':int((use&neg&sig).sum()),'significant_wetting_percent':float((use&neg&sig).sum()/den*100)})
        sign_equal=np.sign(s['TFDI'])==np.sign(s['TVDI'])
        bothdry=(s['TFDI']>0)&(s['TVDI']>0)&(q['TFDI']<.05)&(q['TVDI']<.05)
        bothwet=(s['TFDI']<0)&(s['TVDI']<0)&(q['TFDI']<.05)&(q['TVDI']<.05)
        agreement.append({'region':region,'common_valid_n':den,'same_slope_direction_n':int((use&sign_equal).sum()),
            'same_slope_direction_percent':float((use&sign_equal).sum()/den*100),
            'both_significant_drying_percent':float((use&bothdry).sum()/den*100),
            'both_significant_wetting_percent':float((use&bothwet).sum()/den*100),
            'spearman_slope_rho_descriptive':float(spearmanr(s['TFDI'][use],s['TVDI'][use]).correlation)})
    tfrows={r['region']:r for r in rows if r['index']=='TFDI'}
    expected_path=REFERENCE
    with expected_path.open(encoding='utf-8-sig') as f:
        for expected in csv.DictReader(f):
            if expected['index'] != 'TFDI': continue
            observed=tfrows[expected['region']]
            assert observed['common_valid_n']==int(expected['common_valid_n'])
            for field in ('significant_drying_percent','significant_wetting_percent'):
                assert f"{observed[field]:.2f}"==f"{float(expected[field]):.2f}",(expected,observed)
    write_csv(data/'Table_S20_matched_TFDI_TVDI_MAM_trends.csv',rows)
    write_csv(data/'Table_S20_trend_direction_agreement.csv',agreement)
    np.savez_compressed(data/'paired_pixel_trend_results.npz',row=rr,col=cc,region_code=region_code,common_valid=paired,
        TFDI_sen_slope=s['TFDI'],TVDI_sen_slope=s['TVDI'],TFDI_p_tfpw=p['TFDI'],TVDI_p_tfpw=p['TVDI'],
        TFDI_q_bh=q['TFDI'],TVDI_q_bh=q['TVDI'],TFDI_n_years=n['TFDI'],TVDI_n_years=n['TVDI'],
        TFDI_rho_detrended=rho['TFDI'],TVDI_rho_detrended=rho['TVDI'])
    # Reusable TVDI rasters are kept with the source-data package; no map figure is created.
    for name,values in [('TVDI_MAM_sen_slope',s['TVDI']),('TVDI_MAM_p_tfpw',p['TVDI']),('TVDI_MAM_q_bh_after_tfpw',q['TVDI'])]:
        dtype='float64' if 'slope' in name else 'float32'
        array=np.full(mask.shape,np.nan,dtype=dtype);array[rr,cc]=values
        meta=profile.copy();meta.update(dtype=dtype,nodata=np.nan,compress='lzw',predictor=3,tiled=True,blockxsize=256,blockysize=256)
        with rasterio.open(data/f'{name}.tif','w',**meta) as dst: dst.write(array,1)
    write_csv(audit/'input_manifest_sha256.csv',manifest)
    metadata={'period':[2003,2022],'months':[3,4,5],'fixed_mask_n':183532,'analysis_support_n':N,'minimum_valid_years':14,
        'annual_aggregation':'Arithmetic mean of available monthly means; NaN months omitted; zero values retained.',
        'matching':'Identical fixed spatial mask, 2003–2022 window, MAM aggregation rule, minimum 14 valid years per index, and common finite slope/q domain. Available months and annual observations can differ by index; common-year sensitivity is audited separately.',
        'slope':'Theil-Sen median of all pairwise annual changes, using elapsed calendar years; original float64 MAM arithmetic.',
        'significance':'Original TFPW implementation: float32 MAM means, original Sen slope for detrending, lag-1 Pearson r clipped to [0,0.99]; lag correction only for adjacent valid years, first/gap-following observation retained; restore slope; two-sided scipy kendalltau (auto).',
        'FDR':'BH performed separately for each index over all valid fixed-domain trend tests, before DAU summaries; q<0.05.',
        'denominator':'Identical common valid pixels for both indices within each reporting region.',
        'interpretation':'A benchmark between indices sharing LST inputs and a feature-space framework; not independent trend validation or a direct measure of water loss.',
        'regions':{str(i):r for i,r in enumerate(REGION_FILES,1)},'grid':{'crs':str(profile['crs']),'transform':list(profile['transform']),'shape':list(mask.shape)},
        'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'rasterio':rasterio.__version__,
        'temporal_support':support,'TFDI_reproduction':reproduce}
    write_json(data/'methods.json',metadata)
    print('FINAL TABLE',json.dumps(rows),flush=True)
    print('DIRECTION AGREEMENT',json.dumps(agreement),flush=True)
    print('COMPLETE',OUT,flush=True)


def configure():
    global OUT, MASK, SLOPE, TFDI_P, TFDI_Q, MONTHLY, REGION_FILES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Resume this same unfinished output only; do not change inputs/configuration.')
    args=parser.parse_args()
    cfg_path=args.config.resolve()
    cfg=json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    root=Path(cfg['data_root'])
    if not root.is_absolute(): root=cfg_path.parent/root
    def source_path(value):
        p=Path(value)
        return p if p.is_absolute() else root/p
    OUT=Path(cfg['output_directory'])
    if not OUT.is_absolute(): OUT=cfg_path.parent/OUT
    SLOPE=source_path(cfg['tfdi_slope'])
    TFDI_P=source_path(cfg['tfdi_p'])
    TFDI_Q=source_path(cfg['tfdi_q'])
    MASK=TFDI_Q  # Published valid trend domain; no independent-mask reprojection.
    MONTHLY={k:source_path(cfg['monthly_directories'][k]) for k in ('TFDI','TVDI')}
    names=('HHHP','MLYP','SCB','LP','NASAR')
    REGION_FILES={k:source_path(cfg['region_support_rasters'][k]) for k in names}


if __name__=='__main__':
    configure()
    main()

