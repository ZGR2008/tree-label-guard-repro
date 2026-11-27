"""Separate label join after all generated trees, routes and predictions are sealed."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def csvrows(path):
    with path.open(encoding='utf-8',newline='') as fh: return list(csv.DictReader(fh))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def writecsv(path, data):
    with path.open('x',encoding='utf-8',newline='') as fh:
        wr=csv.DictWriter(fh,fieldnames=list(data[0]))
        wr.writeheader()
        wr.writerows(data)


def matched(records, method, reference):
    wins=[r['row_id'] for r in records if r[method]==r['actual']!=r[reference]]
    losses=[r['row_id'] for r in records if r[reference]==r['actual']!=r[method]]
    return {'reference':reference,'G':len(wins),'H':len(losses),'G_ids':wins,'H_ids':losses,
        'both_right':sum(r[method]==r['actual']==r[reference] for r in records),
        'both_wrong':sum(r[method]!=r['actual'] and r[reference]!=r['actual'] for r in records),
        'changed_between_two_wrong':sum(r[method]!=r[reference] and r[method]!=r['actual'] and r[reference]!=r['actual'] for r in records),
        'different_predictions':sum(r[method]!=r[reference] for r in records),
        'net_correct':len(wins)-len(losses),'difference_pp':100*(len(wins)-len(losses))/len(records)}


def score(run, key, destination):
    seal=json.loads((run/'prediction_seal.json').read_text(encoding='utf-8'))
    for name, expected in seal['artifacts'].items():
        if sha(run/name)!=expected: raise ValueError('Broken blind seal: '+name)
    joined=csvrows(run/'predictions_sealed.csv')
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'score.json').exists(): raise FileExistsError('Scores already exist')
    key_time=datetime.now().astimezone().isoformat(timespec='milliseconds')
    key_rows=csvrows(key)
    expected_ids=[int(r['row_id']) for r in joined]
    labels={int(r['row_id']):int(r['label']) for r in key_rows}
    assert len(joined)==len(set(expected_ids))==len(key_rows)==len(labels)==106
    assert set(labels)==set(expected_ids)
    methods=[s for s in ('A','B','C','undo','integer') if s in joined[0]]
    records=[]
    for r in joined:
        i=int(r['row_id'])
        row={'row_id':i,'actual':labels[i],**{s:int(r[s]) for s in methods}}
        row['old_group']='D9' if row['A']!=row['integer'] else 'agreement97'
        for s in ('B','C'):
            if s not in row: continue
            if row['old_group']=='D9':
                category='toward_integer' if row[s]==row['integer'] else ('kept_B1' if row[s]==row['A'] else 'third_class')
            else:
                category='new_change' if row[s]!=row['A'] else 'kept_agreement'
            row[s+'_disposition']=category
            row[s+'_correct']=int(row[s]==row['actual'])
        records.append(row)
    summaries={}
    for s in methods:
        ncorrect=sum(r[s]==r['actual'] for r in records)
        summaries[s]={'correct':ncorrect,'denominator':len(records),'errors':len(records)-ncorrect,
                      'accuracy_pct':100*ncorrect/len(records),'versus_A':matched(records,s,'A'),
                      'versus_integer':matched(records,s,'integer')}
        if s in ('B','C'):
            summaries[s]['dispositions']={k:[r['row_id'] for r in records if r[s+'_disposition']==k]
                 for k in ('toward_integer','kept_B1','third_class','new_change','kept_agreement')}
    writecsv(destination/'all_106_scored.csv',records)
    writecsv(destination/'original_9.csv',[r for r in records if r['old_group']=='D9'])
    writecsv(destination/'remaining_97.csv',[r for r in records if r['old_group']=='agreement97'])
    writecsv(destination/'model_summary.csv',[{'model':s,'correct':m['correct'],'N':m['denominator'],
       'accuracy_pct':m['accuracy_pct'],'changed_vs_A':m['versus_A']['different_predictions'],
       'changed_vs_integer':m['versus_integer']['different_predictions'],'G_vs_A':m['versus_A']['G'],
       'H_vs_A':m['versus_A']['H'],'net_correct_vs_A':m['versus_A']['net_correct'],
       'delta_acc_pp_vs_A':m['versus_A']['difference_pp']} for s,m in summaries.items()])
    receipt={'study':'post-benchmark development counterfactual; one fixed Glass split',
        'opened_for_scoring_at':key_time,'predictions_sealed_at':seal['sealed_at'],'label_file_sha256':sha(key),
        'label_source':'score/truth.csv',
        'N':len(records),'models':summaries}
    with (destination/'score.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    # Export just the join key after the prediction barrier, for a standalone reproducible case.
    with (destination/'truth.csv').open('xb') as f:f.write(key.read_bytes())
    print(json.dumps({s:(m['correct'],m['versus_A']['G'],m['versus_A']['H'],m['versus_integer']['different_predictions'])
                      for s,m in summaries.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'run')
    p.add_argument('--key',type=Path,required=True)
    p.add_argument('--destination',type=Path,default=ROOT/'score')
    args=p.parse_args()
    score(args.run,args.key,args.destination)
