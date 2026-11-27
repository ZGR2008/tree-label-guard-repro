"""Faithful dense, finite, single-output Gini replay up to the registered node only.
Uses the pinned binary's paired sort and checks its RNG helper. The arithmetic loops
mirror sklearn 1.7.2 source, rather than substituting an algebraic Gini shortcut.
See SOURCE_NOTES.md and sources/sklearn-LICENSE.txt for source/attribution.
"""
import sys
import math
from sklearn.tree._partitioner import _py_sort
from sklearn.utils._random import _our_rand_r_py
from libcase import *

EPS=float(np.finfo(np.float64).eps)
FEATURE_THRESHOLD=np.float32(1e-7)

def hx(value):
    return float(value).hex()

def pack_mass(values):
    return [hx(k) for k in values]

class Criterion:
    """Preserve sample order for node totals, updates, reverse resets and subtractions."""
    def __init__(self,idx,y,w,nclasses):
        self.y,self.w,self.k=y,w,nclasses
        self.total=[0.]*self.k
        self.wn=0.
        for i in idx:
            self.total[y[i]]+=w[i]
            self.wn+=w[i]
        self.reset()

    def reset(self):
        self.pos=0
        self.left=[0.]*self.k
        self.wl=0.
        self.right=self.total.copy()
        self.wr=self.wn

    def update(self,ordered,p,step_log=False):
        previous=self.pos
        direction='forward' if p-previous<=len(ordered)-p else 'reverse'
        if direction=='forward':
            move=ordered[previous:p]
            sign=1
        else:
            self.left=self.total.copy()
            self.wl=self.wn
            move=ordered[p:][::-1]
            sign=-1
        steps=[]
        for i in move:
            c=self.y[i]; w=self.w[i]
            if sign==1:
                self.left[c]+=w; self.wl+=w
            else:
                self.left[c]-=w; self.wl-=w
            if step_log:
                steps.append({'position0':int(i),'class_internal':c,'sample_w':hx(w),'left_total_after':hx(self.wl),'left_class_after':hx(self.left[c])})
        self.wr=self.wn-self.wl
        self.right=[t-l for t,l in zip(self.total,self.left)]
        self.pos=p
        return direction,steps

    @staticmethod
    def impurity(counts,mass):
        square_sum=0.
        for c in counts:
            square_sum+=c*c
        return 1.-square_sum/(mass*mass)

    def child_scores(self):
        gl=self.impurity(self.left,self.wl)
        gr=self.impurity(self.right,self.wr)
        return gl,gr,-self.wr*gr-self.wl*gl

    def snapshot(self):
        return {'parent_weight':hx(self.wn),'parent_class_sums':pack_mass(self.total),'left_weight':hx(self.wl),
                'left_class_sums':pack_mass(self.left),'right_weight':hx(self.wr),'right_class_sums':pack_mass(self.right),
                'right_sum_of_squares':hx(sum_squares(self.right)),'right_weight_squared':hx(self.wr*self.wr),
                'right_ratio_before_subtraction':hx(sum_squares(self.right)/(self.wr*self.wr))}

def sum_squares(v):
    t=0.
    for c in v:t+=c*c
    return t

class Replay:
    def __init__(self,ids,x,y,w,tree,seed,focus):
        self.ids=ids
        self.x=np.ascontiguousarray(x,dtype=np.float32)
        classes,encoded=np.unique(y,return_inverse=True)
        self.classes=classes.tolist();self.y=encoded.tolist();self.w=list(map(float,w))
        self.w_all=0.
        for wi in self.w:self.w_all+=wi
        self.order=np.arange(len(x),dtype=np.intp)
        self.features=list(range(x.shape[1]))
        self.constants=[-1]*x.shape[1]
        self.state=int(np.random.RandomState(seed).randint(0,2147483647))
        self.tree=tree;self.focus=focus;self.prefix=[];self.counter=0;self.target={};self.parent_witness={}
        self.parent_path=focus[:-1]

    def draw(self,lo,hi):
        old=self.state
        u=old or 1
        u=(u^((u<<13)&0xffffffff))&0xffffffff
        u^=u>>17
        u=(u^((u<<5)&0xffffffff))&0xffffffff
        self.state=u
        word=u&0x7fffffff
        assert word==_our_rand_r_py(old)
        return lo+word%(hi-lo)

    def split(self,smp,crit,nknown,ip,record):
        # A slice is a view into the splitter's globally mutable sample array.
        fs=self.features
        fi=len(fs); drawn=found=0; ntotal=nknown
        best_proxy=-math.inf; best=None; candidates=[]; visit=[]
        while fi>ntotal:
            fj=self.draw(drawn,fi-found)
            if fj<nknown:
                if record:visit.append({'feature':FEATURES[fs[fj]],'status':'ancestor_constant'})
                fs[drawn],fs[fj]=fs[fj],fs[drawn]
                drawn+=1
                continue
            fj+=found; f=fs[fj]
            vals=np.ascontiguousarray(self.x[smp,f])
            _py_sort(vals,smp,len(smp))
            if vals[-1]<=np.float32(vals[0]+FEATURE_THRESHOLD):
                fs[fj],fs[ntotal]=fs[ntotal],fs[fj]
                found+=1;ntotal+=1
                if record:visit.append({'feature':FEATURES[f],'status':'constant_after_sort','ordered_ids':self.ids[smp].tolist()})
                continue
            fi-=1;fs[fi],fs[fj]=fs[fj],fs[fi]
            if record:visit.append({'feature':FEATURES[f],'status':'evaluated','ordered_ids':self.ids[smp].tolist()})
            crit.reset()
            p=0
            while p<len(smp):
                while p+1<len(smp) and vals[p+1]<=np.float32(vals[p]+FEATURE_THRESHOLD):p+=1
                prev=p;p+=1
                if p==len(smp):continue
                direction,_=crit.update(smp,p)
                assert crit.wl>0 and crit.wr>0
                il,ir,proxy=crit.child_scores()
                threshold=float(vals[prev])/2.0+float(vals[p])/2.0
                if threshold==float(vals[p]) or not math.isfinite(threshold):threshold=float(vals[prev])
                updated=proxy>best_proxy
                if record:
                    candidates.append({'visit':len(candidates)+1,'feature':FEATURES[f],'threshold_hex':threshold.hex(),'pos':p,
                        'direction':direction,'left_weight':hx(crit.wl),'right_weight':hx(crit.wr),'left_class_sums':pack_mass(crit.left),
                        'right_class_sums':pack_mass(crit.right),'gini_left':hx(il),'gini_right':hx(ir),'proxy':hx(proxy),'strictly_updates_best':updated})
                if updated:
                    best_proxy=proxy;best=(f,threshold,p)
        final=None
        if best is not None:
            f,threshold,p=best
            # _partitioner.pyx:262-269 uses end-1, with the last remaining element implicit.
            i=0; end=len(smp)-1
            while i<end:
                if float(self.x[smp[i],f])<=threshold:i+=1
                else:
                    a,b=int(smp[i]),int(smp[end]);smp[i],smp[end]=b,a;end-=1
            assert (self.x[smp[:p],f].astype(float)<=threshold).all() and (self.x[smp[p:],f].astype(float)>threshold).all()
            crit.reset()
            direction,steps=crit.update(smp,p,step_log=record)
            il,ir,_=crit.child_scores()
            gain=(crit.wn/self.w_all)*(ip-(crit.wr/crit.wn*ir)-(crit.wl/crit.wn*il))
            final={'feature':FEATURES[f],'f':f,'threshold_hex':hx(threshold),'pos':p,'left_impurity':hx(il),'right_impurity':hx(ir),
                   'gain':hx(gain),'best_proxy':hx(best_proxy)}
            if record:
                final.update({'direction':direction,'samples_after_final_partition':self.ids[smp].tolist(),
                              'steps':steps,'final_accumulators':crit.snapshot()})
        fs[:nknown]=self.constants[:nknown]
        self.constants[nknown:ntotal]=fs[nknown:ntotal]
        return best,final,ntotal,visit,candidates

    def run(self):
        stack=[('',0,len(self.order),0,math.inf)]
        while stack:
            path,start,end,nknown,ip=stack.pop()
            node=self.counter;self.counter+=1
            smp=self.order[start:end]
            criterion=Criterion(smp,self.y,self.w,len(self.classes))
            if not path:ip=criterion.impurity(criterion.total,criterion.wn)
            fresh=criterion.impurity(criterion.total,criterion.wn)
            state=self.state
            detail=path in (self.parent_path,self.focus)
            info={'id':node,'path':path,'samples':len(smp),'inherited_impurity_hex':hx(ip),'fresh_node_impurity_hex':hx(fresh),
                  'rng_before':state,'wn':hx(criterion.wn),'enter_ids':self.ids[smp].tolist(),'known_constant_count':nknown}
            if detail:info.update({'features_before':self.features.copy(),'known_constants_before':self.constants[:nknown],'class_sums':pack_mass(criterion.total)})
            must_stop=len(smp)<2 or ip<=EPS
            if not must_stop:
                best,final,ntotal,visit,tests=self.split(smp,criterion,nknown,ip,detail)
                leaf=best is None or float.fromhex(final['gain'])+EPS<0
            else:
                best=final=None;visit=[];tests=[];leaf=True;ntotal=nknown
            actual=desc(self.tree,node)
            observed={'kind':'leaf'} if leaf else {'kind':'split','feature':final['feature'],'f':final['f'],'threshold_hex':final['threshold_hex']}
            info.update({'rng_after':self.state,'searched':not must_stop,'actual':actual,'replay':observed,'matches_snapshot':actual==observed})
            if detail:
                info.update({'feature_visits':visit,'candidate_trace':tests,'final':final,'class_order':self.classes})
            self.prefix.append({k:v for k,v in info.items() if k not in ('feature_visits','candidate_trace','final')})
            if actual!=observed:
                raise ValueError(f'Prefix differs at node {node}, path {path}, replay={observed}, archived={actual}')
            if path==self.parent_path:self.parent_witness=info
            if path==self.focus:
                self.target=info
                return
            if not leaf:
                mid=start+best[2]
                stack.extend([(path+'R',mid,end,ntotal,float.fromhex(final['right_impurity'])),
                              (path+'L',start,mid,ntotal,float.fromhex(final['left_impurity']))])
        raise ValueError('Missing target')

def baseline():
    ids,_,x,_,y,u,v,_=matrices()
    trees=snapshots();loc=readj(OUT/'first_structure.json')
    records={}
    for name,w in [('B1',u),('scaled',v)]:
        rp=Replay(ids,x,y,w,trees[name],20261123,loc['path']);rp.run()
        savej(OUT/(name+'_replay.json'),{'mechanism':'source replay with compiled paired sort and checked RNG','prefix':rp.prefix,'parent':rp.parent_witness,'target':rp.target})
        rec=rp.target; par=rp.parent_witness
        records[name]={'prefix_structures_reproduced':len(rp.prefix),'focus_rng_in':rec['rng_before'],'focus_rng_out':rec['rng_after'],
            'focus_inherited':rec['inherited_impurity_hex'],'focus_fresh':rec['fresh_node_impurity_hex'],'focus_eps':hx(EPS),
            'focus_searched':rec['searched'],'focus_choice':rec['replay'],'parent_final':par['final']['final_accumulators'],
            'parent_final_update':par['final']['direction'],'focus_incoming_from':par['path'],'focus_visits':len(rec['candidate_trace'])}
    savej(OUT/'replay_summary.json',records)
    print(json.dumps(records,indent=2))

if __name__=='__main__':baseline()
