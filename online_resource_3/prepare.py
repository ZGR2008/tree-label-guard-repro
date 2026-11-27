"""Stage only the archived, unscored inputs from the registered Glass split."""
from pathlib import Path
from hashlib import sha256
import json
from datetime import datetime
from shutil import copyfile

root = Path(__file__).resolve().parent
import argparse
support = root / 'support'
def digest(p):
    return sha256(p.read_bytes()).hexdigest()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    old = parser.parse_args().source.resolve()
    if (root/'protocol_lock.json').exists():
        raise FileExistsError('Staged case already locked')
    files = ['libcase.py','source_replay.py',
             'case_input/train.csv','case_input/query.csv','case_input/members.csv',
             'case_input/scaler.json','case_input/weights.csv','case_input/predictions.csv',
             'case_input/branch_snapshot.npz','case_input/provenance.json','case_input/manifest.json',
             'results/probe_native_tree.npz','sources/environment.json',
             'sources/sklearn-LICENSE.txt','sources/release/semicart-1.0.0.dist-info/licenses/LICENSE',
             'sources/tag_1.7.2/tree/_tree.pyx','sources/tag_1.7.2/tree/_splitter.pyx',
             'sources/tag_1.7.2/tree/_criterion.pyx','sources/tag_1.7.2/tree/_partitioner.pyx']
    manifest = json.loads((old/'case_input'/'manifest.json').read_text(encoding='utf-8'))['files']
    hashes = {}
    for name in files:
        src,dst=old/name,support/name
        if name.startswith('case_input/') and src.name in manifest:
            assert digest(src)==manifest[src.name]['sha256']
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists(): raise FileExistsError(dst)
        copyfile(src,dst)
        hashes[name]=digest(dst)
    lock={'frozen_at':datetime.now().astimezone().isoformat(timespec='milliseconds'),
          'protocol_sha256':digest(root/'protocol.md'), 'source_archive':old.name,
          'inputs':hashes,'evaluation_key_opened':False}
    with (root/'protocol_lock.json').open('x',encoding='utf-8') as f:
        json.dump(lock,f,ensure_ascii=False,indent=2)
    print(lock['frozen_at'],lock['protocol_sha256'])
