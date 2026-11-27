"""Read-only independent routes, membership, state and paired counts; no trainer import."""
import argparse
import csv
import struct
import hashlib
import json
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np

ROOT=Path(__file__).resolve().parent
FOCUS='LLR'


def j(p):
    return json.loads(p.read_text(encoding='utf-8'))


def ledger(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def by_id(p):
    records=ledger(p)
    out={int(x['row_id']):x for x in records}
    assert len(out)==len(records)
    return out


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip_event(node):
    return {k:v for k,v in node.items() if k not in ('event','shadow_event')}


def represent(row, scaler):
    return [struct.unpack('<f',struct.pack('<f',(float(row[f])-center)/scale))[0]
            for f,center,scale in zip(scaler['features'],scaler['mean'],scaler['scale'],strict=True)]


def walk(tree, row, collapse=False):
    path='';steps=[]
    while True:
        event,feature,cut,category=tree[path]
        steps.append((path,event,feature,cut))
        if path==FOCUS and collapse: return 2,steps
        if feature<0:return category,steps
        path+='L' if row[feature]<=cut else 'R'


def from_npz(arr, prefix):
    def traverse(idx,path):
        f=int(arr[prefix+'_feature'][idx])
        yield path,(idx+1,f,float(arr[prefix+'_threshold'][idx]),int(arr[prefix+'_class'][idx]))
        if f>=0:
            yield from traverse(int(arr[prefix+'_children_left'][idx]),path+'L')
            yield from traverse(int(arr[prefix+'_children_right'][idx]),path+'R')
    return dict(traverse(0,''))


def summarize_pair(p, q, labels):
    return {'changed':[i for i,a in p.items() if a!=q[i]],
            'G':[i for i,a in p.items() if a==labels[i] and q[i]!=labels[i]],
            'H':[i for i,a in p.items() if a!=labels[i] and q[i]==labels[i]],
            'both_correct':sum(a==labels[i]==q[i] for i,a in p.items()),
            'both_wrong':sum(a!=labels[i] and q[i]!=labels[i] for i,a in p.items())}


def snapshot_differences(a,b):
    return {k:{'same':a[k]==b[k],'A':a[k],'other':b[k]} for k in a}


def verify(run, scores):
    support=ROOT/'support'/'case_input'
    seal=j(run/'prediction_seal.json')
    assert all(digest(run/name)==h for name,h in seal['artifacts'].items())
    staged=j(ROOT/'protocol_lock.json')
    assert digest(ROOT/'protocol.md')==staged['protocol_sha256']

    public_provenance = ROOT/'PUBLIC_PROVENANCE.json'
    redactions = j(public_provenance)['redacted_members'] if public_provenance.is_file() else {}
    if redactions:
        assert set(redactions)=={'protocol_lock.json', 'score/score.json', 'support/case_input/provenance.json', 'support/sources/environment.json'}
    for name in ('protocol_lock.json','score/score.json'):
        if name in redactions:
            assert digest(ROOT/name)==redactions[name]['public_sha256']
    for name, historical in staged['inputs'].items():
        member = 'support/'+name
        if member in redactions:
            assert redactions[member]['historical_sha256']==historical
        expected = redactions.get(member,{}).get('public_sha256',historical)
        assert digest(ROOT/member)==expected, member
    scaler=j(support/'scaler.json')
    xx={i:represent(r,scaler) for i,r in by_id(support/'train.csv').items()}
    qq={i:represent(r,scaler) for i,r in by_id(support/'query.csv').items()}
    if set(xx)&set(qq) or (len(xx),len(qq))!=(108,106):raise AssertionError('Member partition')
    weight_rows=by_id(support/'weights.csv')
    w=hashlib.sha256(b''.join(struct.pack('<d',float(weight_rows[i]['B1'])) for i in xx)).hexdigest()
    with np.load(support/'branch_snapshot.npz',allow_pickle=False) as arch:
        native=from_npz(arch,'B1')
        integer=from_npz(arch,'scaled')
    present=[k for k in ('A','B','C','undo') if (run/('tree_'+k+'.json')).exists()]
    raw={k:j(run/('tree_'+k+'.json')) for k in present}
    trees={'old_B1':native,'integer':integer}
    ordered={}
    for k,r in raw.items():
        assert r['input_weight_order_le_f64_sha256']==w
        ordered[k]={n['path']:n for n in r['nodes']}
        assert len(r['nodes'])==len(ordered[k]) and list(ordered[k])==sorted(ordered[k])
        trees[k]={p:(n['event'],n['feature'],float.fromhex(n['threshold']),n['class']) for p,n in ordered[k].items()}
        seen={p:[] for p in ordered[k]}
        for i,x in xx.items():
            for p,_,_,_ in walk(trees[k],x)[1]:seen[p].append(i)
        assert all(set(seen[p])==set(n['enter_ids'])==set(n['post_ids']) and len(seen[p])==len(n['enter_ids']) for p,n in ordered[k].items())
        for p,n in ordered[k].items():
            if n['feature']>=0:assert p+'L' in ordered[k] and p+'R' in ordered[k]
    assert trees['A']==native and raw['A']['nodes']==raw['undo']['nodes']
    preds={k:{i:walk(t,x)[0] for i,x in qq.items()} for k,t in trees.items()}
    bench=by_id(support/'predictions.csv')
    blinded=by_id(run/'predictions_sealed.csv')
    assert set(blinded)==set(bench)==set(qq)
    for i,record in blinded.items():
        assert int(bench[i]['B1'])==preds['A'][i] and int(bench[i]['scaled'])==preds['integer'][i]
        assert all(int(record[k])==preds[k][i] for k in present+['integer'])
    independently_collapsed={i:walk(native,x,True)[0] for i,x in qq.items()}
    assert independently_collapsed==preds['A']
    all_paths=by_id(run/'all_query_paths.csv')
    for i,x in qq.items():
        for k in present+['integer']:
            assert all_paths[i][k]=='|'.join('root'+p for p,_,_,_ in walk(trees[k],x)[1])
    source_order=[104,113,111,108,105]
    assert raw['A']['boundary']['entry']==raw['B']['boundary']['entry']
    assert all(ordered[k][FOCUS]['enter_ids']==source_order for k in ordered)
    train_rows=by_id(support/'train.csv')
    assert all(int(train_rows[i]['label'])==2 and float(weight_rows[i]['B1'])>0 for i in source_order)
    assert [n['path'] for n in raw['B']['nodes'] if n['forced']]==[FOCUS]
    assert not ordered['B'][FOCUS]['searched'] and preds['undo']==preds['A']
    changed=[i for i in qq if preds['B'][i]!=preds['A'][i]]
    assert ('C' in raw)==bool(changed)
    state_summary={}
    shadow_ok=None
    for k in present:
        state_summary[k]={key:value['same'] for key,value in snapshot_differences(raw['A']['boundary']['exit'],raw[k]['boundary']['exit']).items()}
    if 'C' in raw:
        c=raw['C'];shadow=c['shadow']
        assert [n['path'] for n in c['nodes'] if n['forced']]==[FOCUS]
        native_sub=[strip_event(n) for n in raw['A']['nodes'] if n['path'].startswith(FOCUS)]
        assert native_sub==[strip_event(n) for n in shadow['shadow_nodes']]
        boundary=raw['A']['boundary']['exit']
        assert c['boundary']['entry']==raw['A']['boundary']['entry']
        assert shadow['after']==c['boundary']['exit']==boundary
        assert shadow['before']['pending_bottom_to_top']==boundary['pending_bottom_to_top']
        assert shadow['next_outside_path']==boundary['pending_bottom_to_top'][-1]['path']=='LR'
        extA={p:strip_event(n) for p,n in ordered['A'].items() if not p.startswith(FOCUS)}
        extC={p:strip_event(n) for p,n in ordered['C'].items() if not p.startswith(FOCUS)}
        assert extA==extC and preds['C']==preds['A']
        shadow_ok={'shadow_semantic_paths':[n['path'] for n in shadow['shadow_nodes']],
                   'shadow_events_all_fields_equal_A_subtree_except_number':True,
                   'full_later_splitter_state_matches_A':True,'all_external_node_traces_match_A':len(extC),
                   'external_traces_after_boundary':sum(n['event']>raw['A']['boundary']['after_actual_event'] for p,n in ordered['A'].items() if not p.startswith(FOCUS))}
    # Only after validating the frozen predictions read labels for this already-scored split.
    labels={i:int(r['label']) for i,r in by_id(scores/'truth.csv').items()}
    assert set(labels)==set(qq)
    official=j(scores/'score.json')
    assert digest(scores/'truth.csv')==official['label_file_sha256']
    assert datetime.fromisoformat(official['opened_for_scoring_at']) >= datetime.fromisoformat(seal['sealed_at'])
    results={}
    original_D={i for i in qq if preds['A'][i]!=preds['integer'][i]}
    changes={}
    for k in present+['integer']:
        model=preds[k]
        results[k]={'correct':sum(model[i]==labels[i] for i in qq)}
        assert results[k]['correct']==official['models'][k]['correct']
        for base in ('A','integer'):
            counts=summarize_pair(model,preds[base],labels)
            output=official['models'][k]['versus_'+base]
            assert (len(counts['changed']),counts['both_correct'],counts['both_wrong'])==(output['different_predictions'],output['both_right'],output['both_wrong'])
            assert counts['G']==output['G_ids'] and counts['H']==output['H_ids']
            results[k]['vs_'+base]={c:counts[c] for c in ('changed','G','H')}
        if k in ('B','C'):
            bins={'toward_integer':[], 'kept_B1':[], 'third_class':[], 'new_change':[], 'kept_agreement':[]}
            for i in qq:
                if i in original_D:
                    group='kept_B1' if model[i]==preds['A'][i] else ('toward_integer' if model[i]==preds['integer'][i] else 'third_class')
                else:group='kept_agreement' if model[i]==preds['A'][i] else 'new_change'
                bins[group].append(i)
            assert bins==official['models'][k]['dispositions']
            results[k]['group_counts']={g:len(ids) for g,ids in bins.items()}
    focal_paths={}
    for k in present+['integer']:
        val,rt=walk(trees[k],qq[2])
        focal_paths[k]={'prediction':val,'steps':[{'path':p,'event':ev,'feature':f,'threshold':t.hex()} for p,ev,f,t in rt]}
    for i in changed:
        ar=walk(trees['A'],qq[i])[1];br=walk(trees['B'],qq[i])[1]
        assert FOCUS not in [x[0] for x in ar] and FOCUS not in [x[0] for x in br]
        first=next((a,b) for a,b in zip(ar,br) if (a[0],a[2],a[3])!=(b[0],b[2],b[3]))
        changes[str(i)]={'truth':labels[i],'A':preds['A'][i],'B':preds['B'][i],'integer':preds['integer'][i],
            'A_first_changed_split':list(first[0]),'B_first_changed_split':list(first[1])}
    return {'status':'PASS','N':len(qq),'native_A_nodes_and_members':len(native),'native_A_predictions_matched':len(qq),
            'native_condensed_prediction_changes':sum(preds['A'][i]!=independently_collapsed[i] for i in qq),
            'groups':[len(original_D),len(qq)-len(original_D)],'boundary_state_equal_A':state_summary,
            'shadow':shadow_ok,'results':results,'changed_case_routes':changes,'query2':focal_paths,
            'no_fitting_by_verifier':True,'scope':'Path traversal, membership, sealed outputs, state receipts and paired counts independently checked; no independent implementation of the training splitter or human reviewer.'}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=ROOT/'run')
    ap.add_argument('--scores',type=Path,default=ROOT/'score')
    ap.add_argument('--write',type=Path)
    args=ap.parse_args();report=verify(args.run,args.scores)
    if args.write:
        with args.write.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
    else:
        sealed=ROOT/'independent_receipt.json'
        if sealed.exists():assert j(sealed)==report
    print(json.dumps({'status':report['status'],'matched_native':[report['native_A_nodes_and_members'],report['native_A_predictions_matched']],
        'changed_B_ids':list(report['changed_case_routes']),'shadow':report['shadow'],'actual_correct':{k:v['correct'] for k,v in report['results'].items()}}))
