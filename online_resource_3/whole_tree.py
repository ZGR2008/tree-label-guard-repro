"""Full depth-first driver for the archived scikit-learn 1.7.2 dense Gini replay.
The source-derived splitter and criterion are retained byte-for-byte in support/.
The builder never consumes an archived split, prediction, or query label.
"""
from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'support'))
from source_replay import Replay, Criterion, EPS, FEATURES, hx

FOCUS = 'LLR'
TARGET_ORDER = (104, 113, 111, 108, 105)
ANCESTORS = [('', 7, '0x1.239078c000000p-1'),
             ('L', 3, '-0x1.346e660000000p-3'),
             ('LL', 6, '0x1.d318d30000000p-1')]


@dataclass(frozen=True)
class Frame:
    path: str
    start: int
    end: int
    constants: int
    impurity: float


def pending(f):
    return {'path': f.path, 'parent_path': f.path[:-1] if f.path else None,
            'is_left': f.path.endswith('L'), 'depth': len(f.path),
            'start': f.start, 'end': f.end, 'known_constants': f.constants,
            'inherited_impurity': hx(f.impurity), 'lower_bound': '-inf','upper_bound': 'inf'}


def state(engine, stack):
    return {'rng': engine.state, 'features': engine.features.copy(),
            'constant_slots': engine.constants.copy(),
            'sample_ids':engine.ids[engine.order].tolist(),
            'pending_bottom_to_top':[pending(f) for f in stack]}


def target_guard(engine, frame, nodes):
    for path, feature, threshold in ANCESTORS:
        assert (nodes[path]['feature'], nodes[path]['threshold']) == (feature, threshold)
    part = engine.order[frame.start:frame.end]
    enter = tuple(engine.ids[part].tolist())
    assert frame.path == FOCUS and enter == TARGET_ORDER and set(enter) == set(TARGET_ORDER)
    assert all(engine.w[i] > 0 and engine.classes[engine.y[i]] == 2 for i in part)
    assert len(part) >= 2 and frame.impurity > EPS


def step(engine, frame, override=False):
    path = frame.path
    samples = engine.order[frame.start:frame.end]
    criterion = Criterion(samples, engine.y, engine.w, len(engine.classes))
    inherited = frame.impurity if path else criterion.impurity(criterion.total, criterion.wn)
    native_values = [c / criterion.wn for c in criterion.total]
    node = {'path':path,'start':frame.start,'end':frame.end,'depth':len(path),
            'enter_ids':engine.ids[samples].tolist(),'inherited':hx(inherited),
            'node_weight':hx(criterion.wn),'class_probabilities':[hx(p) for p in native_values],
            'class':int(engine.classes[int(np.argmax(native_values))]),
            'known_constants':frame.constants,'rng_before':engine.state,
            'features_before':engine.features.copy(),'constant_slots_before':engine.constants.copy()}
    natural_stop = (len(path) >= 2147483647 or len(samples) < 2 or criterion.wn < 0
                    or inherited <= EPS)
    assert not (override and natural_stop)
    searched = not (natural_stop or override)
    final = None
    k = frame.constants
    if searched:
        best, final, k, _, _ = engine.split(samples, criterion, frame.constants, inherited, False)
    split = final is not None and float.fromhex(final['gain']) + EPS >= 0.0
    node.update(feature=final['f'] if split else -2, threshold=final['threshold_hex'] if split else hx(-2.0),
                searched=searched, forced=bool(override), rng_after=engine.state,
                features_after=engine.features.copy(),constant_slots_after=engine.constants.copy(),
                known_constants_children=k, post_ids=engine.ids[samples].tolist(),
                final_gain=final['gain'] if final else None)
    children = []
    if split:
        mid = frame.start + best[2]
        children = [Frame(path+'R',mid,frame.end,k,float.fromhex(final['right_impurity'])),
                    Frame(path+'L',frame.start,mid,k,float.fromhex(final['left_impurity']))]
    return node, children


def shadow_and_restore(engine, frame, outside_stack):
    # Independent mutable working state, with the same ordered inputs and value semantics.
    shadow = copy.copy(engine)
    shadow.order = engine.order.copy()
    shadow.features = engine.features.copy()
    shadow.constants = engine.constants.copy()
    assert not np.shares_memory(engine.order, shadow.order)
    assert engine.features is not shadow.features and engine.constants is not shadow.constants
    before = state(engine, outside_stack)
    local_stack = [frame]
    trace = []
    while local_stack:
        current = local_stack.pop()
        assert current.path.startswith(frame.path)
        node, children = step(shadow, current)
        node['shadow_event'] = len(trace) + 1
        trace.append(node)
        local_stack.extend(children)
    assert state(engine,outside_stack) == before
    # Preserve the original mutable containers and the actual tree's pending stack.
    old_refs = (id(engine.order),id(engine.features),id(engine.constants),id(outside_stack))
    engine.order[:] = shadow.order
    engine.features[:] = shadow.features
    engine.constants[:] = shadow.constants
    engine.state = shadow.state
    assert old_refs == (id(engine.order),id(engine.features),id(engine.constants),id(outside_stack))
    after = state(engine,outside_stack)
    assert not any(f.path.startswith(frame.path) for f in outside_stack)
    assert after == state(shadow,outside_stack)
    return {'before':before,'after':after,'shadow_nodes':trace,'isolated_mutable_arrays':True,
            'actual_container_identities_retained':True,'outer_stack_unchanged':True,
            'next_outside_path':outside_stack[-1].path if outside_stack else None}


def grow(ids, x, labels, weights, strategy):
    if strategy not in ('A','B','C','undo'):
        raise ValueError(strategy)
    # tree=None: the low-level source routines used here never read a reference tree.
    e = Replay(ids,x,labels,weights,None,20261123,FOCUS)
    stack = [Frame('',0,len(ids),0,math.inf)]
    ordered = {}
    boundaries = {}
    shadow_record = None
    hits = 0
    while stack:
        frame = stack.pop()
        target = frame.path == FOCUS
        if target:
            target_guard(e,frame,ordered)
            boundaries['entry'] = state(e,stack+[frame])
            hits += 1
        override = target and strategy in ('B','C')
        node, children = step(e,frame,override)
        node['event'] = len(ordered) + 1
        ordered[frame.path] = node
        if override:
            assert not children and node['class']==2 and not node['searched']
        if target and strategy == 'C':
            shadow_record = shadow_and_restore(e,frame,stack)
        stack.extend(children)
        # Semantic boundary, following whichever descendants were really built.
        if frame.path.startswith(FOCUS) and (not stack or not stack[-1].path.startswith(FOCUS)):
            boundaries['exit'] = state(e,stack)
            boundaries['next_outside_path'] = stack[-1].path if stack else None
            boundaries['after_actual_event'] = node['event']
    assert hits==1 and len(boundaries)==4
    return {'strategy':strategy,'nodes':list(ordered.values()),'boundary':boundaries,
            'shadow':shadow_record,'overrides':sum(n['forced'] for n in ordered.values()),
            'input_weight_order_le_f64_sha256':hashlib.sha256(np.asarray(weights,dtype='<f8').tobytes()).hexdigest()}


def class_and_path(nodes, x, collapse=False):
    route = []
    path = ''
    while True:
        node = nodes[path]
        route.append(path)
        if node['feature'] < 0 or (collapse and path == FOCUS):
            return (2 if collapse and path==FOCUS else node['class']), route
        feature = node['feature']
        path += 'L' if float(x[feature]) <= float.fromhex(node['threshold']) else 'R'


def native_paths(snapshot, x_train, train_ids):
    '''Recompute reference membership by traversing the two archived child pointers.'''
    stack = [('',0,np.arange(len(train_ids)))]
    out = {}
    while stack:
        path, i, selected = stack.pop()
        f = int(snapshot['feature'][i])
        t = float(snapshot['threshold'][i])
        out[path] = dict(event=i+1, feature=f, threshold=hx(t),
                         enter_ids=train_ids[selected].tolist(), **{'class':int(snapshot['class'][i])})
        if f >= 0:
            go_left = np.asarray(x_train[selected,f],dtype=np.float32).astype(np.float64) <= t
            stack.append((path+'R',int(snapshot['children_right'][i]),selected[~go_left]))
            stack.append((path+'L',int(snapshot['children_left'][i]),selected[go_left]))
    return out


def predict_tree(tree, q, qids, collapse=False):
    return {int(i):class_and_path(tree, xx, collapse) for i,xx in zip(qids, np.asarray(q,np.float32),strict=True)}
