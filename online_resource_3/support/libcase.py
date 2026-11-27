"""Small file conventions and data interface for the single Glass case."""
import csv
import hashlib
import json
import os
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
INPUT=HERE/'case_input'
OUT=Path(os.environ.get('SEMICART_CASE_OUTPUT',HERE/'results')).resolve()
TAG='20261127'
FEATURES=['RI','Na','Mg','Al','Si','K','Ca','Ba','Fe']

def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def readj(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def savej(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)

def rows(p):
    with Path(p).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def csvout(p,data,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(data[0]))
        w.writeheader()
        w.writerows(data)

def frac(val):
    return Fraction.from_float(float(val))

def matrices():
    scaler=readj(INPUT/'scaler.json')
    def load(name,stamp):
        data=rows(INPUT/name)
        x=np.asarray([[float(r[f]) for f in scaler['features']] for r in data],dtype=np.float64)
        x-=np.asarray(scaler['mean'])
        x/=np.asarray(scaler['scale'])
        assert hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()==scaler[stamp]
        return data,x
    tr,x=load('train.csv','training_matrix_sha256')
    te,q=load('query.csv','query_matrix_sha256')
    assert 'label' not in te[0] and list(te[0])==['row_id',*scaler['features']]
    weights=rows(INPUT/'weights.csv')
    idx=np.array([int(r['row_id']) for r in tr]); qidx=np.array([int(r['row_id']) for r in te])
    assert idx.tolist()==[int(r['row_id']) for r in weights] and sorted(idx)==list(idx)
    y=np.array([int(r['label']) for r in tr])
    u=np.array([float(r['B1']) for r in weights])
    v=np.array([float(r['scaled']) for r in weights])
    hits=np.array([int(r['hits']) for r in weights])
    return idx,qidx,x,q,y,u,v,hits

def snapshots():
    with np.load(INPUT/'branch_snapshot.npz',allow_pickle=False) as z:
        return {k:{n:z[k+'_'+n].copy() for n in ('feature','threshold','children_left','children_right','class')} for k in ('B1','scaled')}

def desc(tree,i):
    f=int(tree['feature'][i])
    return {'kind':'leaf'} if f<0 else {'kind':'split','feature':FEATURES[f],'f':f,'threshold_hex':float(tree['threshold'][i]).hex()}

def frstr(x):
    return str(Fraction(x))
