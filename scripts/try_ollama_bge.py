"""Bounded development smoke test, not a full-corpus retrieval benchmark.

Compare local Ollama BGE-M3 with cached MiniLM on exactly the same reduced pool.
Never scores holdout queries. Results deliberately stored separately from full pilot.
"""
from pathlib import Path
import json, urllib.request, time, hashlib, csv, collections, math
import numpy as np
from sklearn.metrics import ndcg_score

R = Path(__file__).resolve().parents[1]
E = R / 'experiments/bge_m3'
E.mkdir(exist_ok=True)
def api(endpoint, payload=None):
    req = urllib.request.Request('http://127.0.0.1:11434/api/' + endpoint,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=180))

model = 'bge-m3:latest'
tag = next(m for m in api('tags')['models'] if m['name'] == model)
local = json.load(open(E / 'local_model.json'))
assert local['tag']['digest'] == tag['digest']
corpus = [json.loads(l) for l in open(R/'data/processed/search_corpus.jsonl')]
dev = set(json.load(open(R/'data/splits/dev_ids.json')))
queries = {x['_id']:x['text'] for x in map(json.loads,open(R/'data/processed/queries.jsonl')) if x['_id'] in dev}
rels = collections.defaultdict(set)
for row in csv.DictReader(open(R/'data/splits/dev_qrels.tsv'),delimiter='\t'):
    rels[row['query-id']].add(row['corpus-id'])
positive_ids = set().union(*rels.values())
# Hash order makes the distractor sample reproducible and independent of scores.
sample = sorted(corpus, key=lambda x: hashlib.sha256(('410:'+x['_id']).encode()).hexdigest())[:2000]
pool_ids = positive_ids | {x['_id'] for x in sample}
indices = [i for i,x in enumerate(corpus) if x['_id'] in pool_ids]
pool = [corpus[i] for i in indices]
ids = np.array([x['_id'] for x in pool])
texts = [x['search_text'] for x in pool]
config = {'date':'2026-10-05','scope':'Reduced candidate pool smoke test only; not comparable to full-corpus pilot',
    'query_count':len(dev),'selection':'2,000 SHA256-ranked corpus documents, seed prefix 410:, union all development positives',
    'candidate_count':len(pool),'judged_positive_document_count':len(positive_ids),
    'model':model,'digest':tag['digest'],'ollama_version':local['version'],
    'bge_context':512,'bge_truncate':True,'bge_instruction_prefix':None,
    'minilm_context':256,'dimension':1024,'batch_size':32,'search':'exact cosine, float32 normalized vectors',
    'limitations':['Positive-enriched reduced pool has fewer distractors and optimistic scores.',
        'Different model families, tokenizers, context limits and runtimes; this is not an isolated encoder ablation.',
        'Only dense BGE output is used; no learned sparse weights or ColBERT retrieval.',
        'No holdout scores and no full-corpus BGE index.']}
fingerprint = hashlib.sha256((json.dumps(config,sort_keys=True)+json.dumps(pool)).encode()).hexdigest()
config['fingerprint'] = fingerprint
(E/'smoke_config.json').write_text(json.dumps(config,indent=2))
(E/'candidate_ids.json').write_text(json.dumps(ids.tolist()))

def embed(texts):
    out = api('embed', {'model':model,'input':texts,'truncate':True,
        'options':{'num_ctx':512},'keep_alive':'10m'})
    v = np.asarray(out['embeddings'], dtype=np.float32)
    assert v.shape == (len(texts),1024) and np.isfinite(v).all()
    norms = np.linalg.norm(v,axis=1,keepdims=True)
    assert np.all(norms > 0)
    return v/norms

parts = E/'batches';parts.mkdir(exist_ok=True)
start = time.perf_counter();chunks=[];cached_batches=0
for i in range(0,len(texts),32):
    path = parts/f'{fingerprint[:12]}_{i:05d}.npy'
    if path.exists(): v=np.load(path);cached_batches+=1
    else:
        v=embed(texts[i:i+32]);np.save(path,v)
    chunks.append(v)
    if i%320 == 0: print(f'Encoded {min(i+32,len(texts))}/{len(texts)} documents',flush=True)
bge = np.concatenate(chunks)
encoding_seconds = time.perf_counter()-start
np.save(E/'smoke_corpus_embeddings.npy',bge)
mini = np.load(R/'experiments/corpus_embeddings.npy',mmap_mode='r')[indices]

# Use the exact same pinned MiniLM encoder and cap as the original experiment.
import os
os.environ['HF_HOME']=str(R/'models/cache')
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(4)
m=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',
    revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',device='mps',local_files_only=True)
m.max_seq_length=256
for qid in sorted(queries)[:3]: embed([queries[qid]]); m.encode(queries[qid],normalize_embeddings=True)

def metric(order, rel):
    hits=[int(ids[i] in rel) for i in order]
    return {'MRR@10':next((1/(r+1) for r,h in enumerate(hits[:10]) if h),0),
        'Recall@10':sum(hits[:10])/len(rel),'Recall@100':sum(hits[:100])/len(rel),
        'nDCG@10':sum(h/math.log2(r+2) for r,h in enumerate(hits[:10]))/sum(1/math.log2(r+2) for r in range(min(len(rel),10)))}
rows=[];rankings={name:{} for name in ['minilm','bge_m3']};timings={name:[] for name in rankings};maxerr=0;raw_score_tie_differences=[]
for n,qid in enumerate(sorted(queries)):
    row={'query_id':qid,'query':queries[qid]}
    # Alternate order to avoid always placing one runtime first.
    for name in (['bge_m3','minilm'] if n%2 else ['minilm','bge_m3']):
        t=time.perf_counter()
        v=embed([queries[qid]])[0] if name=='bge_m3' else m.encode(queries[qid],normalize_embeddings=True)
        scores=(bge if name=='bge_m3' else mini)@v
        full_order=np.lexsort((ids,-scores));order=full_order[:100]
        timings[name].append((time.perf_counter()-t)*1000)
        row[name]=metric(order,rels[qid]);rankings[name][qid]=ids[order].tolist()
        truth=np.array([[int(i in rels[qid]) for i in ids]])
        # Encode our documented document-ID tie break for the independent scorer.
        # sklearn's raw float score sort can place exactly tied documents differently.
        deterministic_scores=np.empty(len(ids));deterministic_scores[full_order]=np.arange(len(ids),0,-1)
        reference=float(ndcg_score(truth,deterministic_scores[None,:],k=10,ignore_ties=True))
        raw_reference=float(ndcg_score(truth,scores[None,:],k=10,ignore_ties=True))
        if abs(raw_reference-row[name]['nDCG@10'])>1e-6:
            raw_score_tie_differences.append({'query_id':qid,'method':name,'raw_sort_ndcg':raw_reference,
                'id_tiebreak_ndcg':row[name]['nDCG@10'],'top_scores':scores[order[:10]].tolist()})
        maxerr=max(maxerr,abs(reference-row[name]['nDCG@10']))
    rows.append(row)
    if n%50==0:print(f'Compared {n+1}/{len(queries)} development queries',flush=True)
assert maxerr < 1e-6
assert set(rankings['bge_m3']) == dev
result={'config':config,'corpus_encoding_wall_seconds_this_run':encoding_seconds,
    'cached_batches_reused':cached_batches,'total_batches':len(chunks),
    'corpus_encoding_note':'This-run wall time includes cache reads and newly encoded batches only; it is not cold indexing cost when caches are reused.',
    'metrics':{},'independent_ndcg_max_error':maxerr,'raw_score_tie_differences':raw_score_tie_differences,
    'timing_scope':'Warm batch-one query encoding, normalization, exact score and top100 sort on reduced pool. BGE includes local HTTP. No UI, startup or index construction. Alternate method order; one pass.'}
for name in rankings:
    result['metrics'][name]={k:float(np.mean([r[name][k] for r in rows])) for k in rows[0][name]}
    result['metrics'][name].update({'p50_ms':float(np.percentile(timings[name],50)),'p95_ms':float(np.percentile(timings[name],95))})
rng=np.random.default_rng(410)
d=np.array([r['bge_m3']['nDCG@10']-r['minilm']['nDCG@10'] for r in rows])
ci=np.percentile(d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1),[2.5,97.5])
result['exploratory_ndcg_difference']={'bge_minus_minilm':float(d.mean()),'paired_bootstrap_95pct':ci.tolist()}
for name,value in [('smoke_results',result),('smoke_per_query',rows),('smoke_rankings',rankings)]:
    (E/f'{name}.json').write_text(json.dumps(value,indent=2))
print(json.dumps(result,indent=2),flush=True)
