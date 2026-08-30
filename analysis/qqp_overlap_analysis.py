import csv, itertools, random, statistics
from collections import defaultdict

def load(p):
    rows=[]
    with open(p) as f:
        for r in csv.DictReader(f):
            try: rows.append((r['sentence1'].strip().lower(), r['sentence2'].strip().lower(), int(float(r['is_duplicate']))))
            except: pass
    return rows
tr=load('data/quora-paraphrase-train.csv'); dv=load('data/quora-paraphrase-dev.csv')

def jac(a,b):
    A,B=set(a.split()),set(b.split())
    return len(A&B)/max(1,len(A|B))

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
comp=defaultdict(list)
for q in parent: comp[find(q)].append(q)
existing={frozenset((a,b)) for a,b,y in tr}

direct_pos=[jac(a,b) for a,b,y in tr if y==1]
direct_neg=[jac(a,b) for a,b,y in tr if y==0]

derived=[]
for v in comp.values():
    if not (3<=len(v)<=60): continue
    for a,b in itertools.combinations(v,2):
        if frozenset((a,b)) not in existing: derived.append(jac(a,b))

def stats(x,name):
    x=sorted(x)
    print(f"  {name:<28} n={len(x):>6}  mean={statistics.mean(x):.3f}  median={x[len(x)//2]:.3f}  "
          f"p10={x[len(x)//10]:.3f}  frac(<0.4)={sum(1 for v in x if v<0.4)/len(x):.3f}")

print("=== Jaccard word overlap ===")
stats(direct_pos,"train positives (labeled)")
stats(derived,   "train positives (DERIVED)")
stats(direct_neg,"train negatives (labeled)")

# how separable is the label by overlap alone? -> size of the shortcut
best=(0,0)
for t in [i/100 for i in range(5,100,5)]:
    acc=(sum(1 for v in direct_pos if v>=t)+sum(1 for v in direct_neg if v<t))/(len(direct_pos)+len(direct_neg))
    if acc>best[1]: best=(t,acc)
print(f"\n=== The shortcut, quantified ===")
print(f"  Best single-threshold Jaccard classifier on TRAIN: acc={best[1]:.4f} at t={best[0]}")
dp=[jac(a,b) for a,b,y in dv if y==1]; dn=[jac(a,b) for a,b,y in dv if y==0]
acc=(sum(1 for v in dp if v>=best[0])+sum(1 for v in dn if v<best[0]))/(len(dp)+len(dn))
print(f"  Same threshold on DEV: acc={acc:.4f}   (your BERT baseline = 0.7788, majority = 0.6299)")
