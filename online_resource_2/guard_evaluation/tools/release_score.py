"""Independently check the blind evidence before authorizing access to query labels."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
import csv
import json

root=Path(__file__).resolve().parents[1]
study=root/'study'
run=study/'run'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def rows(name):
    with (run/name).open(encoding='utf-8',newline='') as source:
        yield from csv.DictReader(source)

protocol=read(study/'protocol_lock.json')
inputs=read(study/'input_seal.json')
groups=read(study/'group_seal.json')
sealfile=run/'prediction_seal.json'
seal=read(sealfile)
assert seal['status']=='SEALED' and seal['complete'] and not seal['scored'] and not seal['query_labels_opened']
assert seal['protocol_sha256']==protocol['sha256']==digest(root/protocol['file'])
assert seal['group_seal_sha256']==inputs['group_seal_sha256']==digest(study/'group_seal.json')
assert seal['input_seal_sha256']==digest(study/'input_seal.json')
assert groups['target_values_decoded']==inputs['query_label_appearances_decoded']==0
for name,sha in seal['files'].items():
    path=(run/name).resolve()
    assert path.is_relative_to(run) and digest(path)==sha, name
expected={(u['task'],u['seed']):u['query_rows'] for u in inputs['splits']}
assert len(expected)==15
key=lambda r:(r['task'],int(r['seed']))
ids=set()
units=Counter()
for r in rows('predictions.csv'):
    assert r['A']==r['control'] and not {'truth','label','y_query'}.intersection(r)
    q=(*key(r),int(r['query_id']))
    assert q not in ids
    ids.add(q)
    units[key(r)]+=1
assert dict(units)==expected and len(ids)==seal['query_appearances']
values=list(rows('timings_raw.csv'))
assert len(values)==seal['timing_pairs']==810
assert len({(*key(r),r['backend'],r['block'],r['rep']) for r in values})==810
assert all(int(r['full_ns'])>0 and int(r['tree_ns'])>0 for r in values)
pair_counts=Counter((*key(r),r['backend']) for r in values)
assert len(pair_counts)==45 and set(pair_counts.values())=={18}
ledger=Counter((*key(r),r['backend']) for r in rows('node_ledger.csv'))
assert pair_counts.keys()==ledger.keys() and sum(ledger.values())==seal['node_rows']
receipts=read(run/'split_receipts.json')['units']
assert {key(x) for x in receipts}==set(expected) and len(receipts)==15
assert all(x['official_control_bitwise'] and not x['query_labels_opened'] for x in receipts)
evidence={'status':'PASS','authorized_at_utc8':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='milliseconds'),
          'prediction_seal_sha256':digest(sealfile),'artifacts_rehashed':len(seal['files']),
          'unblinded':False,'query_appearances':len(ids),'native_node_rows':sum(ledger.values()),
          'split_backend_units':len(ledger),'full_timings':len(values),'tree_timings':len(values),
          'aligned_splits':len(receipts),'including_struct_padding_identical':sum(u['node_storage']['identical'] for u in receipts)}
target=study/'score_release.json'
with target.open('x',encoding='utf-8') as file:
    json.dump(evidence,file,ensure_ascii=False,indent=2)
print(json.dumps(evidence))
