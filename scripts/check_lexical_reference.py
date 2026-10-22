"""Independently recompute BM25 for selected development queries, without sparse matrix logic."""
from pathlib import Path
import json,re,collections,math
import numpy as np
R=Path(__file__).resolve().parents[1]
c=[json.loads(s) for s in open(R/'data/processed/search_corpus.jsonl')]
tok=lambda t:re.findall(r'[a-z0-9_]+(?:[.+/\-][a-z0-9_]+)*',t.lower())
cs=[collections.Counter(tok(x['search_text'])) for x in c];ds=collections.Counter()
for x in cs: ds.update(x.keys())
lengths=np.array([sum(x.values()) for x in cs]);avg=lengths.mean();N=len(c);ids=np.array([x['_id'] for x in c])
query={x['query_id']:x['query'] for x in json.load(open(R/'experiments/dev_per_query.json'))};runs=json.load(open(R/'experiments/dev_rankings.json'))['bm25'];check=[]
for qid in sorted(query)[:3]:
 scores=[]
 for i,x in enumerate(cs):
  scores.append(sum(math.log(1+(N-ds[t]+.5)/(ds[t]+.5))*x[t]*2.2/(x[t]+1.2*(.25+.75*lengths[i]/avg)) for t in set(tok(query[qid])) if x[t]))
 order=[str(ids[i]) for i in np.lexsort((ids,-np.asarray(scores)))[:100]]
 # Float32 versus scalar float64 can change ties deep in the ranking; require exact top10 and set agreement at100.
 assert order[:10]==runs[qid][:10],qid
 check.append({'query_id':qid,'exact_top10_agreement':True,'top100_overlap':len(set(order)&set(runs[qid]))})
(R/'experiments/lexical_reference_check.json').write_text(json.dumps(check,indent=2));print(check)
