import csv, itertools, random
from collections import defaultdict, Counter

def load(p):
    rows=[]
    with open(p) as f:
        for r in csv.DictReader(f):
            try: rows.append((r['sentence1'].strip().lower(), r['sentence2'].strip().lower(), int(float(r['is_duplicate']))))
            except: pass
    return rows

tr = load('data/quora-paraphrase-train.csv')
dv = load('data/quora-paraphrase-dev.csv')
print(f"train pairs {len(tr)}  dev pairs {len(dv)}")

# ---------- union-find over TRAIN duplicate edges only ----------
parent={}
def find(x):
    parent.setdefault(x,x)
    while parent[x]!=x:
        parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[ra]=rb

pos_edges=[(a,b) for a,b,y in tr if y==1]
neg_edges=[(a,b) for a,b,y in tr if y==0]
for a,b in pos_edges: union(a,b)
for a,b,y in tr: find(a); find(b)

comp=defaultdict(list)
for q in parent: comp[find(q)].append(q)
sizes=Counter(len(v) for v in comp.values())
print(f"\n--- TRAIN duplicate graph ---")
print(f"questions {len(parent)}  components {len(comp)}")
print(f"component size distribution (size:count), top 10: {sorted(sizes.items())[:10]}")
big=[v for v in comp.values() if len(v)>=3]
print(f"components with >=3 questions: {len(big)}  (largest = {max(len(v) for v in comp.values())})")

# transitive closure: all pairs inside a component that are NOT already labeled pairs
existing=set()
for a,b,y in tr: existing.add(frozenset((a,b)))
new_pos=0
for v in comp.values():
    n=len(v)
    if n<3: continue
    if n>60: continue   # skip giant components (likely noise)
    for a,b in itertools.combinations(v,2):
        if frozenset((a,b)) not in existing: new_pos+=1
print(f"NEW positive pairs derivable by transitive closure (train only): {new_pos}")
print(f"  vs existing train positives: {len(pos_edges)}  -> would change balance from "
      f"{len(pos_edges)/len(tr):.3f} to {(len(pos_edges)+new_pos)/(len(tr)+new_pos):.3f} positive")

# hard negatives: a in comp(X), b in comp(Y), X!=Y, but a-b appeared as a labeled NEGATIVE
# -> cross-component pairs where components are "near" each other
cross=0
for a,b in neg_edges:
    if find(a)!=find(b): cross+=1
print(f"labeled negatives that cross components: {cross}")

# derived hard negatives: if a~b (same comp) and (b,c) labeled NOT dup, then (a,c) must NOT be dup
derived_neg=0
comp_members=defaultdict(list)
for q in parent: comp_members[find(q)].append(q)
for b,c in neg_edges:
    rb=find(b)
    sz=len(comp_members[rb])
    if 2<=sz<=60: derived_neg += sz-1
print(f"NEW negative pairs derivable (a~b, b!~c => a!~c): {derived_neg}")
