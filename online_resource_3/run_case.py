"""Two-stage unlabelled training driver; the check-label path is never opened."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path
import sys
import time
import numpy as np
import sklearn
from whole_tree import ROOT,FOCUS,FEATURES,grow,native_paths,predict_tree
from libcase import matrices,snapshots,sha,readj,savej,csvout,rows,now


def index(run):
    return {n['path']:n for n in run['nodes']}


def verify_inputs():
    lock=readj(ROOT/'protocol_lock.json')
    assert sha(ROOT/'protocol.md')==lock['protocol_sha256']
    for name, expected in lock['inputs'].items():
        assert sha(ROOT/'support'/name)==expected, name
    src=ROOT/'support'
    versions=readj(src/'case_input/provenance.json')['versions']
    for pkg, version in versions.items():
        observed=platform.python_version() if pkg=='python' else md.version(pkg)
        assert observed==version, (pkg,observed,version)
    cfg=readj(src/'case_input/provenance.json')['tree_parameters']
    assert cfg==dict(ccp_alpha=0.0,class_weight=None,criterion='gini',max_depth=None,
                     max_features=None,max_leaf_nodes=None,min_impurity_decrease=0.0,
                     min_samples_leaf=1,min_samples_split=2,min_weight_fraction_leaf=0.0,
                     monotonic_cst=None,random_state=20261123,splitter='best')
    binaries=readj(src/'sources/environment.json')['installed_files']
    for name, rec in binaries.items():
        if name.endswith('.pyd'): assert sha(Path(sklearn.__file__).parent/name)==rec['sha256'],name


def inputs():
    ids,qids,x,q,labels,u,v,_=matrices()
    assert (len(ids),len(qids))==(108,106)
    old=rows(ROOT/'support/case_input/predictions.csv')
    assert qids.tolist()==[int(r['row_id']) for r in old]
    return ids,qids,x,q,labels,u,v,{int(row['row_id']):row for row in old}


def behavior(n):
    return n['feature'],n['threshold'],n['class']


def codes():
    return {name:sha(ROOT/name) for name in ('whole_tree.py','run_case.py','protocol.md')}


def baseline(out):
    out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    verify_inputs()
    ids,qids,x,q,y,u,v,old=inputs()
    savej(out/'execution_lock.json',{'timestamp':now(),'code_sha256':codes(),
          'split':20261127,'tree_seed':20261123,'threshold_selection':'none','check_labels_opened':False})
    a=grow(ids,x,y,u,'A')
    savej(out/'tree_A.json',a)
    actual=index(a)
    archives=snapshots()
    native=native_paths(archives['B1'],x,ids)
    scaled=native_paths(archives['scaled'],x,ids)
    checks=[]
    first=None
    with np.load(ROOT/'support/results/probe_native_tree.npz',allow_pickle=False) as probe:
        for p in dict.fromkeys([*native,*actual]):
            gold=native.get(p); new=actual.get(p)
            row={'path':p,'event_archive':gold['event'] if gold else None}
            if gold and new:
                j=gold['event']-1
                row.update(same_event=new['event']==gold['event'],
                       same_feature=new['feature']==gold['feature'],
                       threshold_bit_equal=new['threshold']==gold['threshold'],
                       same_class=new['class']==gold['class'],
                       same_training_ids=sorted(new['enter_ids'])==sorted(gold['enter_ids']),
                       same_children=all((p+c in native)==(p+c in actual) for c in 'LR'),
                       archived_probe_impurity_equal=float(probe['impurity'][j]).hex()==new['inherited'],
                       archived_probe_twice_node_weight=(2*float.fromhex(new['node_weight'])).hex()==float(probe['weighted_n_node_samples'][j]).hex(),
                       archived_probe_class_fractions=[float(z).hex() for z in probe['value'][j,0,:]]==new['class_probabilities'])
                ok=all(row[k] for k in ('same_event','same_feature','threshold_bit_equal','same_class','same_training_ids','same_children'))
            else:
                ok=False
            row['native_structure_match']=ok
            if not ok and first is None:first=row.copy()
            checks.append(row)
    savej(out/'A_by_path.json',checks)
    pa=predict_tree(actual,q,qids);pn=predict_tree(native,q,qids);pq=predict_tree(scaled,q,qids)
    pi=predict_tree(native,q,qids,collapse=True)
    disagreed=[i for i in old if int(old[i]['B1'])!=pa[i][0] or pn[i]!=pa[i]]
    assert all(pq[i][0]==int(old[i]['scaled']) for i in old)
    dis=[i for i in old if pn[i][0]!=pq[i][0]]
    assert len(dis)==9
    target_leaves=[{'path':p,'event':n['event'],'class':n['class']}
                   for p,n in native.items() if p.startswith(FOCUS) and n['feature']<0]
    assert target_leaves and all(n['class']==2 for n in target_leaves)
    collapse_changed=[i for i in old if pi[i][0]!=pn[i][0]]
    entering=[i for i in old if FOCUS in pn[i][1]]
    first_route_difference=next(p for p in pn[2][1] if p in pq[2][1]
                                and any(native[p][k]!=scaled[p][k] for k in ('feature','threshold')))
    assert first_route_difference=='LRRRLLR'
    archived_events={'target_B1':native[FOCUS]['event'],'target_integer':scaled[FOCUS]['event'],
       'ID2_first_differing_split_path':first_route_difference,
       'ID2_step_one_based':pn[2][1].index(first_route_difference)+1,
       'ID2_split_event_B1':native[first_route_difference]['event'],
       'ID2_split_event_integer':scaled[first_route_difference]['event']}
    csvout(out/'predictions_A_unscored.csv',[{'row_id':i,'A':pa[i][0],'old_p':pn[i][0],
          'integer_q':pq[i][0],'inference_collapse':pi[i][0],'passes_target':i in entering} for i in old])
    plain_hash=hashlib.sha256(np.asarray(u,dtype='<f8').tobytes()).hexdigest()
    assert plain_hash==a['input_weight_order_le_f64_sha256']
    corroboration={test:sum(c.get(test,False) for c in checks) for test in
        ('archived_probe_impurity_equal','archived_probe_twice_node_weight','archived_probe_class_fractions')}
    rec={'completed':now(),'status':'PASS' if not disagreed and first is None and len(native)==len(actual)==65 else 'STOP',
       'node_total':len(native),'native_B1_paths_matched':sum(c['native_structure_match'] for c in checks),
       'leaf_count':sum(n['feature']<0 for n in native.values()),'queries_matched':len(old)-len(disagreed),
       'first_structure_mismatch':first,'unmatched_query_ids':disagreed,'corroboration_prior_native_2u':corroboration,
       'weight_sha256_float64_le':plain_hash,'original_integer_weight_sha256_float64_le':hashlib.sha256(np.asarray(v,dtype='<f8').tobytes()).hexdigest(),
       'old_disagreement_ids':dis,'construction_events_one_based':archived_events,
       'collapse_prediction_only':{'target_leaves':target_leaves,'entering_query_ids':entering,
                                   'changed_ids':collapse_changed,'denominator':len(old)},
       'archived_unavailable':'Original B1 criterion registers, RNG and in-node permutation were not serialized. Native comparisons are structures/predictions/members from archived splits. The prior native 2u record corroborates numerical paths.',
       'seconds':time.perf_counter()-t0,'check_labels_opened':False}
    savej(out/'baseline_receipt.json',rec)
    if rec['status']!='PASS' or collapse_changed:
        raise RuntimeError(f'Full baseline discrepancy: {first}; {disagreed}; no intervention.')
    print(json.dumps(rec,ensure_ascii=False))


def intervene(out):
    t0=time.perf_counter()
    assert readj(out/'baseline_receipt.json')['status']=='PASS'
    assert codes()==readj(out/'execution_lock.json')['code_sha256']
    verify_inputs()
    ids,qids,x,q,y,u,_,old=inputs()
    a=readj(out/'tree_A.json');trees={'A':index(a)}
    p=predict_tree(trees['A'],q,qids)
    b=grow(ids,x,y,u,'B');savej(out/'tree_B.json',b)
    trees['B']=index(b)
    pb=predict_tree(trees['B'],q,qids)
    changed=[i for i in p if p[i][0]!=pb[i][0]]
    runs={'A':a,'B':b}
    if changed:
        c=grow(ids,x,y,u,'C')
        savej(out/'tree_C.json',c)
        trees['C']=index(c)
        runs['C']=c
    undo=grow(ids,x,y,u,'undo')
    savej(out/'tree_undo.json',undo)
    trees['undo']=index(undo)
    assert undo['nodes']==a['nodes'] and undo['boundary']==a['boundary'] and undo['overrides']==0
    pred={s:predict_tree(t,q,qids) for s,t in trees.items()}
    integer=native_paths(snapshots()['scaled'],x,ids)
    pred['integer']=predict_tree(integer,q,qids)
    assert pred['undo']==pred['A']
    # The primary outcomes are only serialized predictions. No label has been imported here.
    csvout(out/'predictions_sealed.csv',[{'row_id':i,**{k:v[i][0] for k,v in pred.items()}} for i in p])
    csvout(out/'all_query_paths.csv',[{'row_id':i,**{k:'|'.join('root'+j for j in v[i][1]) for k,v in pred.items()}} for i in p])
    query2={}
    for k,t in {**trees,'integer':integer}.items():
        query2[k]=[{'path':p2,'event':t[p2]['event'],'feature':FEATURES[t[p2]['feature']] if t[p2]['feature']>=0 else 'leaf',
                    'threshold_hex':t[p2]['threshold'],'majority_class':t[p2]['class']}
                   for p2 in pred[k][2][1]]
    savej(out/'query2_routes.json',query2)
    states={k:r['boundary'] for k,r in runs.items()}
    savej(out/'states.json',states)
    structure=[]
    for path in dict.fromkeys(p for tr in trees.values() for p in tr):
        row={'path':path}
        for k,t in {**trees,'integer':integer}.items():
            n=t.get(path);row[k+'_event']=n['event'] if n else ''
            row[k+'_feature']=FEATURES[n['feature']] if n and n['feature']>=0 else 'leaf' if n else ''
            row[k+'_threshold']=n['threshold'] if n else ''
            row[k+'_class']=n['class'] if n else ''
            row[k+'_members']=' '.join(map(str,sorted(n['enter_ids']))) if n else ''
        structure.append(row)
    csvout(out/'structure_by_path.csv',structure)
    summaries={}
    for k in runs:
        t=trees[k];ta=trees['A']
        common=set(ta)&set(t)
        different=[p for p in ta if p in common and behavior(ta[p])[:2]!=behavior(t[p])[:2]]
        aligned=[p for p in ta if p in common and sorted(ta[p]['enter_ids'])==sorted(t[p]['enter_ids'])]
        summaries[k]={'nodes':len(t),'leaves':sum(n['feature']<0 for n in t.values()),'paths_common_with_A':len(common),
            'paths_only_A':sorted(set(ta)-set(t)),'paths_only_here':sorted(set(t)-set(ta)),
            'split_or_leaf_diff_on_common_paths':different,
            'same_membership_common_paths':len(aligned),
            'different_definitions_on_same_membership':[p for p in different if p in aligned],
            'semantic_query_paths_changed':sum(pred[k][i][1]!=pred['A'][i][1] or any(
                (t[p2]['feature'],t[p2]['threshold'])!=(ta[p2]['feature'],ta[p2]['threshold'])
                for p2 in pred[k][i][1] if p2 in ta) for i in pred['A']),
            'events_searched':sum(n['searched'] for n in t.values()),'forced':runs[k]['overrides']}
    state_checks={}
    for k in list(runs)[1:]:
        aexit=states['A']['exit']; current=states[k]['exit']
        dk={field:(aexit[field]==current[field]) for field in aexit}
        nextp=states[k]['next_outside_path']
        assert nextp==states['A']['next_outside_path']
        # Remove only projected tree event indices; compare all other fields of rebuilt external nodes.
        def external_traces(run):
            return [{i:v for i,v in n.items() if i!='event'} for n in run['nodes']
                    if not n['path'].startswith(FOCUS)]
        state_checks[k]={'entry_equal_A':states[k]['entry']==states['A']['entry'],
                         'exit_equal_A_by_field':dk,
                         'next_outside_path':nextp,'next_actual_event':trees[k][nextp]['event'],
                         'all_external_traces_equal_A':external_traces(runs[k])==external_traces(a),
                         'matching_predictions_with_A':sum(pred[k][i][0]==p[i][0] for i in p)}
    receipt={'time':now(),'seconds':time.perf_counter()-t0,'unscored_changed_B_ids':changed,'C_executed':bool(changed),
             'undo_restored_full_trace_and_paths':True,'tree_summaries':summaries,'boundary_checks':state_checks,
             'no_key_opened':True}
    savej(out/'training_receipt.json',receipt)
    necessary=['tree_'+k+'.json' for k in trees]+['predictions_A_unscored.csv','predictions_sealed.csv',
                   'all_query_paths.csv','query2_routes.json','structure_by_path.csv','states.json',
                   'training_receipt.json','baseline_receipt.json','A_by_path.json','execution_lock.json']
    savej(out/'prediction_seal.json',{'sealed_at':now(),'before_opening_query_labels':True,
                                      'artifacts':{f:sha(out/f) for f in necessary}})
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['baseline','intervene'])
    ap.add_argument('--out',type=Path,default=ROOT/'run')
    args=ap.parse_args()
    (baseline if args.stage=='baseline' else intervene)(args.out.resolve())
