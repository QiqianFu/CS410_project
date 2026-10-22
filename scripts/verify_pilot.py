import json,pathlib,csv,hashlib,collections
import numpy as np
from sklearn.metrics import ndcg_score
R=pathlib.Path(__file__).resolve().parents[1];E=R/'experiments'
for x in json.load(open(R/'data/manifest.json'))['files']:
 assert hashlib.sha256((R/x['path']).read_bytes()).hexdigest()==x['sha256']
dev=set(json.load(open(R/'data/splits/dev_ids.json')));hold=set(json.load(open(R/'data/splits/holdout_ids.json')))
assert not dev&hold
rel=collections.defaultdict(set)
for x in csv.DictReader(open(R/'data/splits/dev_qrels.tsv'),delimiter='\t'):rel[x['query-id']].add(x['corpus-id'])
runs=json.load(open(E/'dev_rankings.json'));rows={x['query_id']:x for x in json.load(open(E/'dev_per_query.json'))}
maxerr=0
for name,rs in runs.items():
 assert set(rs)==dev and not set(rs)&hold
 for qid,order in rs.items():
  assert len(order)==len(set(order)) and 100 <= len(order) <= 200
  universe=list(order)+sorted(rel[qid]-set(order));ranking={x:len(order)-i for i,x in enumerate(order)}
  truth=np.array([[int(x in rel[qid]) for x in universe]])
  scores=np.array([[ranking.get(x,0) for x in universe]])
  independent=float(ndcg_score(truth,scores,k=10))
  maxerr=max(maxerr,abs(independent-rows[qid][name]['nDCG@10']))
assert maxerr<1e-10
v=np.load(E/'corpus_embeddings.npy',mmap_mode='r');assert v.shape==(47382,384) and np.isfinite(v).all()
assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4)
rng=np.random.default_rng(410);arr=np.array([x['hybrid']['nDCG@10']-x['dense']['nDCG@10'] for x in rows.values()]);bs=np.mean(arr[rng.integers(0,len(arr),size=(10000,len(arr)))],axis=1)
res={'checks_passed':['raw SHA256 manifests','development and holdout disjoint','only development queries scored','unique candidate lists with at least 100 results','independent sklearn nDCG agreement','finite L2-normalized 47382 x 384 embeddings'],'maximum_ndcg_difference':maxerr,'dev_hybrid_minus_dense_ndcg_mean':float(arr.mean()),'dev_paired_bootstrap_95pct_interval':list(np.percentile(bs,[2.5,97.5])),'bootstrap_samples':10000,'seed':410,'note':'Development-only uncertainty, not held-out significance or proof of generalization.'}
(E/'verification.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
