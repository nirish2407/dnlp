import csv
from collections import defaultdict, Counter

def load(p):
    rows=[]
    with open(p) as f:
        for r in csv.DictReader(f):
            try: rows.append((r['sentence1'].strip().lower(), r['sentence2'].strip().lower(), int(float(r['is_duplicate']))))
            except: pass
    return rows

tr=load('data/quora-paraphrase-train.csv'); dv=load('data/quora-paraphrase-dev.csv')

parent={}
def find(x):
    parent.setdefault(x,x)
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[ra]=rb

for a,b,y in tr:
    find(a); find(b)
    if y==1: union(a,b)

# adjacency of TRAIN negatives
neg=defaultdict(set)
for a,b,y in tr:
    if y==0: neg[a].add(b); neg[b].add(a)

comp=defaultdict(set)
for q in parent: comp[find(q)].add(q)

# ---- TEST 1: transitive-closure POSITIVES validated against dev labels ----
tp=fp=0
for a,b,y in dv:
    if a in parent and b in parent and find(a)==find(b):
        # train's closure says these are duplicates
        if y==1: tp+=1
        else: fp+=1
print("=== TEST 1: closure says DUPLICATE, dev says? ===")
print(f"  agree (dev=1): {tp}   disagree (dev=0): {fp}   n={tp+fp}")
if tp+fp: print(f"  >> transitive-closure PRECISION on dev = {tp/(tp+fp):.4f}")

# ---- TEST 2: derived NEGATIVES (a~b in train, b!~c in train) validated on dev ----
tn=fn=0
for a,c,y in dv:
    if a not in parent or c not in parent: continue
    if find(a)==find(c): continue
    ra=comp[find(a)]
    hit = any(c in neg[m] for m in ra) if len(ra)<=100 else False
    if hit:
        if y==0: tn+=1
        else: fn+=1
print("\n=== TEST 2: derived rule says NOT-duplicate, dev says? ===")
print(f"  agree (dev=0): {tn}   disagree (dev=1): {fn}   n={tn+fn}")
if tn+fn: print(f"  >> derived-negative PRECISION on dev = {tn/(tn+fn):.4f}")

# ---- TEST 3: does precision degrade with component size? ----
print("\n=== TEST 3: closure precision by component size ===")
buckets=defaultdict(lambda:[0,0])
for a,b,y in dv:
    if a in parent and b in parent and find(a)==find(b):
        s=len(comp[find(a)])
        k = 2 if s<=2 else 3 if s<=3 else 5 if s<=5 else 10 if s<=10 else 20 if s<=20 else 999
        buckets[k][0]+= (y==1); buckets[k][1]+=1
for k in sorted(buckets):
    ok,n=buckets[k]
    lbl = f"<={k}" if k!=999 else ">20"
    print(f"  comp size {lbl:>5}: precision {ok/n:.4f}  (n={n})")

# ---- TEST 4: how many dev pairs share a question with train? (leak-free sanity) ----
trq=set(parent)
both=sum(1 for a,b,y in dv if a in trq and b in trq)
one=sum(1 for a,b,y in dv if (a in trq)^(b in trq))
print(f"\n=== TEST 4: dev pairs with both questions seen in train: {both} ({both/len(dv):.1%}); exactly one: {one} ({one/len(dv):.1%})")
