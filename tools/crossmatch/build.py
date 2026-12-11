"""Build the in-footprint reference ledger and apply a single centre-distance rule."""
import csv, json, math, os, re, subprocess, sys, warnings
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src')]
import numpy as np
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
from volcano.io import celestial_wcs
P=Path(os.environ.get('VOLCANO_STARS_DIR', 'data/reference_catalogs'))
RUN=Path(os.environ.get('VOLCANO_RUN_DIR', 'outputs/combined'))
OUT=Path(os.environ.get('VOLCANO_CROSSMATCH_OUT', Path(__file__).resolve().parent))
def read(p): return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
def pdf(stem):
    return subprocess.check_output(['pdftotext','-enc','UTF-8','-layout',str(P/(stem+'.pdf')),'-']).decode('utf8').replace('−','-').replace('–','-')
def eq(ra,dec):
    s=SkyCoord(ra,dec,unit=(u.hourangle,u.deg)).galactic
    return s.l.deg,s.b.deg
def tsv(stem):
    header=None
    for line in (P/(stem+'_vizier.tsv')).read_text(encoding='utf8').splitlines():
        if line.startswith('#Name:'):table=line[7:].strip();header=None
        cells=[s.strip() for s in line.split('\t')]
        if cells[0]=='recno':header=cells
        elif header and cells[0].isdigit():yield table,dict(zip(header,cells))
refs=[]
def add(cat,table,name,l,b,r,code,role,quality='published'):
    refs.append(dict(ref_id=f'R{len(refs)+1:05}',catalog=cat,table=table,name=name,l=float(l),b=float(b),radius_arcsec=float(r or 0),morph_or_status=code,role=role,coordinate_source=quality))
sources=read(P/'normalized_reference_catalogs.csv')
tags={}
for stem,key,col in [('Mizuno_2010','MGE','Type'),('Green_2019','SNR','type'),('Dokara_2021','Name','Type'),('Anderson_2014','WISE','Cl')]:
    for t,r in tsv(stem):
        if key in r:tags[t,r[key]]=r[col]
for t,r in tsv('Anderson_2025'):
    if 'Name' in r:tags[t,r['Name']]=r.get('Rel','') or t.split('/')[-1]
for r in sources:
    cat=r['catalog'].removesuffix('_vizier')
    if cat.startswith('Richardson'):continue
    code=tags.get((r['table'],r['name']),'');role='context'
    if cat=='Mizuno_2010':
        if code.startswith('2'):role='IR_ring'
        elif code.startswith('1'):role='IR_central_source_review'
    if cat in ('Green_2019','Dokara_2021') and code.upper()=='S':role='radio_SNR_shell'
    add(cat,r['table'],r['name'],r['l'],r['b'],r['radius_arcsec'],code,role)
for r in read(RUN/'paper164_mapping.csv'):
    add('Bordiu_164','Table 1 / local registration',r['name'],r['galactic_l_deg'],r['galactic_b_deg'],r['paper_radius_arcsec'],r['id'],'radio_ring',r['reference_status'])
for line in pdf('Anderson_2017').split('Table 1 THOR SNR Candidates',1)[1].split('Table 2 G14 Known SNRs')[0].splitlines():
    m=re.match(r'^\s*(G\d+\.\d+[+-]\d+\.\d+)\s+(\d+\.\d+)\s+([+-]?\d+\.\d+)\s+(\d+\.\d+)\s+(.*?)\s+([FSC?]{1,2})(?:\s|$)',line)
    if m:
        name,l,b,rad,_,typ=m.groups();add('Anderson_2017','Table 1',name,l,b,60*float(rad),typ,'radio_SNR_shell' if typ=='S' else 'context')
for line in pdf('Ball_2023').splitlines():
    m=re.match(r'^\s*(G\d+\.\d+[+-]\d+\.\d+)\**\s+(\d+:\d+:\d+)\s+([+-]\d+:\d+:\d+)\s+(\d+(?:\.\d+)?)(?:\s*×\s*(\d+(?:\.\d+)?))?',line)
    if m:
        name,ra,dec,a,b=m.groups()
        shells=dict.fromkeys('G323.2-1.0 G323.7+0.0 G324.1+0.0 G324.3+0.2 G324.4-0.4 G324.4-0.2 G324.7+0.0 G325.0-0.3 G327.1+0.9 G328.0+0.7 G328.6+0.0 G330.2-1.6 G327.2-0.1 G327.4+0.4 G327.4+1.0'.split(),'shell or shell segment described in text')
        add('Ball_2023','Table 1',name,*eq(ra,dec),max(float(a),float(b or a))*30,shells.get(name,'SNR / candidate'),'radio_SNR_shell' if name in shells else 'context')
for line in pdf('HurleyWalker_2019').splitlines():
    m=re.match(r'^\s*(G\S+)\s+(\d+h\s*\d+m\s*\d+s)\s+([+-]\d+d\s*\d+m\s*\d+s)\s+[\d.]+\s+[+-]?[\d.]+\s+(\d+(?:\.\d+)?)\*?\s+(\d+(?:\.\d+)?)',line)
    if m:
        name,ra,dec,a,b=m.groups();add('HurleyWalker_2019','coordinate table / published classification in evidence',name,*eq(ra,dec),max(float(a),float(b))*30,line.strip(),'context')
    m=re.match(r'^\s*(\d+\.\d{4})([+-]\d+\.\d{4})\s+(\d+\.\d+)\s+\d',line)
    if m:
        l,b,diam=m.groups();add('HurleyWalker_2019','Table 2 MAGPIS',l+b,l,b,30*float(diam),line.strip(),'context','MAGPIS designation')
for line in pdf('Rosslowe_Crowther_2015').split('Table A1. WR stars discovered',1)[1].splitlines():
    if 'VVV CL074-2' in line:line=line.replace('16:32;05.27','16:32:05.27')
    if 'KBG07 3' in line:line=line.replace('062:58:51.90','-62:58:51.90')
    m=re.match(r'^\s*(\d+[a-z]?(?:-\d+[a-z]?)?)\s+(.+?)\s+(\d{2}:\d{2}:[\d.]+)\s+([+-]\d{2}:\d{2}:[\d.]+)\s+',line)
    if m:
        wr,alias,ra,dec=m.groups();add('Rosslowe_Crowther_2015','Appendix A1 additions','WR '+wr,*eq(ra,dec),0,alias,'context')
lbv=pdf('Richardson_Mehner_2018').split('Galactic LBVs',1)[1].split('Small Magellanic Cloud LBVs',1)[0]
for line in lbv.splitlines():
    m=re.search(r'\sJ?(\d{7,8})([+-])(\d{6,7})\s',line)
    if m:
        a,sign,b=m.groups()
        l,lat=eq(f'{a[:2]}:{a[2:4]}:{a[4:6]}.{a[6:]}',f'{sign}{b[:2]}:{b[2:4]}:{b[4:6]}.{b[6:] or "0"}')
        add('Richardson_Mehner_2018','Galactic LBVs',line[:m.start()].strip(),l,lat,0,'stellar position','context')
def tabular(path, first):
    with path.open(encoding='utf-8-sig') as fh:
        for line in fh:
            if line.startswith(first+'\t'):
                columns=line.rstrip('\n').split('\t')
            elif line.split('\t')[0].strip().isdigit():
                yield dict(zip(columns,(part.strip() for part in line.rstrip('\n').split('\t'))))
for fname,table in [('WR_1.tsv','III/215/table13'),('WR_annex.tsv','J/A+A/458/453/table1')]:
    for row in tabular(OUT/fname,'recno'):
        add('Rosslowe_Crowther_2015',table,'WR '+row['WR'],*eq(row['RAJ2000'],row['DEJ2000']),0,'historical WR position','context')
gleam_shell_names=set('G189.6+3.3 G345.1-0.2 G345.1+0.2 G348.8+1.1 G352.2-0.1 G353.3-1.1 G003.1-00.6 G7.5-1.7 G15.51-0.15 09.6833-0.0667 28.3750+0.2028 28.7667-0.4250 29.3667+0.1000'.split())
for row in refs:
    if row['catalog']=='HurleyWalker_2019' and row['name'] in gleam_shell_names:
        row['role']='radio_SNR_shell'
for row in tabular(OUT/'HASH_V163.tsv','HASH'):
    if row['Domain']!='Galaxy' or row['PNstat'] not in ('T','L','P','c'):continue
    stat,main,sub=row['PNstat'],row['MorphMainCl'],row['MorphSubCl']
    role='PN_ring' if 'r' in sub else 'context'
    add('Parker_2016','V/163/pnmain',f"HASH {row['HASH']} {row['Name']}".rstrip(),row['GLON'],row['GLAT'],float(row['MajDiam'] or 0)/2,f'{stat} / {main} / {sub}',role,'VizieR 2026 snapshot')
all_counts=Counter(r['catalog'] for r in refs)
print('Parsed',all_counts,flush=True)
sky=SkyCoord([r['l'] for r in refs]*u.deg,[r['b'] for r in refs]*u.deg,frame='galactic')
tiles=[[] for _ in refs]
FITS_ROOT=Path(os.environ.get('VOLCANO_FITS_DIR', 'data/fits'))
paths=sorted((FITS_ROOT/'G_Mosaic').glob('*.fits'))+sorted((FITS_ROOT/'MeerKAT').glob('*.fits'))
warnings.filterwarnings('ignore')
for path in paths:
    with fits.open(path,memmap=True,do_not_scale_image_data=True) as hd:
        h=next(h for h in hd if h.header.get('NAXIS',0)>=2);hdr=h.header
        w,_=celestial_wcs(hdr);x,y=w.world_to_pixel(sky)
        nx,ny=hdr['NAXIS1'],hdr['NAXIS2']
        ids=np.flatnonzero((x>=-.5)&(y>=-.5)&(x<nx-.5)&(y<ny-.5))
        plane=np.memmap(path,dtype={-32:'>f4',-64:'>f8',16:'>i2',32:'>i4',8:'u1'}[hdr['BITPIX']],mode='r',offset=h.fileinfo()['datLoc'],shape=(ny,nx))
        v=plane[np.rint(y[ids]).astype(int),np.rint(x[ids]).astype(int)]
        for i in ids[np.isfinite(v)&(v!=hdr.get('BLANK',np.inf))]:tiles[i].append(path.stem)
        del plane
for r,ts in zip(refs,tiles):r['valid_center_tiles']='|'.join(ts)
save('all_input_rows.csv',refs)
inside=[r for r in refs if r['valid_center_tiles']]
ring_roles={'IR_ring','radio_ring','radio_SNR_shell','PN_ring'}
rings=[r for r in inside if r['role'] in ring_roles]
save('footprint_reference.csv',inside);save('ring_shell_master.csv',rings)
targets=read(P/'candidate_audit.csv')
sky=SkyCoord([r['l'] for r in inside]*u.deg,[r['b'] for r in inside]*u.deg,frame='galactic')
radius=np.array([r['radius_arcsec'] for r in inside]); pairs=[];groups=[]; nearest={}
for row in targets:
    g=row['group_id'];l,b,rr=map(float,[row['fitted_gal_lon_deg'],row['fitted_gal_lat_deg'],row['fitted_radius_arcsec']])
    dist=sky.separation(SkyCoord(l=l*u.deg,b=b*u.deg,frame='galactic')).arcsec
    primary=[];review=[];others=[];details=[]
    for i in np.flatnonzero(dist<=np.maximum(8,radius+rr)):
        r=inside[i];d=dist[i];rel='center_4' if d<=4 else 'near_8' if d<=8 else 'region_overlap'
        pairs.append(dict(group_id=g,ref_id=r['ref_id'],catalog=r['catalog'],name=r['name'],role=r['role'],separation_arcsec=round(d,5),v6_radius_arcsec=rr,reference_radius_arcsec=radius[i],relation=rel))
        if r['role'] in ring_roles:
            (primary if d<=4 else review).append(r['ref_id'])
            if d<=4:details.append(r['role'])
        else:others.append(r['ref_id'])
    j=min((i for i,r in enumerate(inside) if r['role'] in ring_roles),key=dist.__getitem__)
    groups.append(dict(group_id=g,field=row['field'],rank=row['rank'],l=l,b=b,radius_arcsec=rr,nearest_ring_ref=inside[j]['ref_id'],nearest_ring_arcsec=round(dist[j],5),ring_primary='|'.join(primary),ring_review='|'.join(review),context_flags='|'.join(others),primary_roles='|'.join(sorted(set(details))),status='primary' if primary else 'review' if review else 'context_only' if others else 'no_flag'))
for r in inside:
    # Source-oriented output keeps repeated matches visible.
    r['matched_group_ids']='|'.join(p['group_id'] for p in pairs if p['ref_id']==r['ref_id'] and p['relation']=='center_4')
save('footprint_reference.csv',inside);save('ring_shell_master.csv',rings);save('v6_comparison.csv',groups);save('all_pairs.csv',pairs)
summary=dict(files=len(paths),all=dict(all_counts),inside=dict(Counter(r['catalog'] for r in inside)),roles=dict(Counter(r['role'] for r in inside)),categories=dict(Counter(r['status'] for r in groups)),matches={role:len({p['group_id'] for p in pairs if p['role']==role and p['relation']=='center_4'}) for role in ring_roles})
assert len(groups)==len({r['group_id'] for r in groups})==466
(OUT/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(summary,flush=True)
