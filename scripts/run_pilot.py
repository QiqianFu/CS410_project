"""Development-only feasibility pilot. Never reads holdout query text or labels.
Use raw documents for display; search version uses title-only for suspected duplicate boilerplate.
"""
import os
os.environ['HF_HOME']=str(__import__('pathlib').Path(__file__).resolve().parents[1]/'models/cache')
os.environ['TOKENIZERS_PARALLELISM']='false'
import pathlib,json,csv,re,html,math,time,hashlib,platform,collections,urllib.request
import numpy as np
from scipy.sparse import csc_matrix
from sentence_transformers import SentenceTransformer
import torch
R=pathlib.Path(__file__).resolve().parents[1]; E=R/'experiments';E.mkdir(exist_ok=True)
torch.set_num_threads(4)
MODEL='sentence-transformers/all-MiniLM-L6-v2'
rev='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
config={'model':MODEL,'revision':rev,'max_tokens':256,'normalization':'L2','corpus_text':'title + body; suspected duplicate notice => title only','bm25_k1':1.2,'bm25_b':0.75,'idf':'ln(1+(N-df+0.5)/(df+0.5))','rrf_k':60,'candidate_depth_per_branch':100,'query_split':'project dev 214 only','status':'prespecified before metrics','device':'mps' if torch.backends.mps.is_available() else 'cpu'}
(E/'pilot_config.json').write_text(json.dumps(config,indent=2))
c=[json.loads(x) for x in open(R/'data/processed/corpus.jsonl')]; dev=set(json.load(open(R/'data/splits/dev_ids.json')))
q={x['_id']:x['text'] for x in map(json.loads,open(R/'data/processed/queries.jsonl')) if x['_id'] in dev}
rels=collections.defaultdict(set)
for x in csv.DictReader(open(R/'data/splits/dev_qrels.tsv'),delimiter='\t'):rels[x['query-id']].add(x['corpus-id'])
ids=np.array([x['_id'] for x in c]);titles={x['_id']:x['title'] for x in c}
def clean(x):
 s=x['text'];flag=bool(re.search(r'possible duplicate|(?:unix\.)?stackexchange\.com/questions/\d+',s,re.I))
 # Flattened notices have no dependable end delimiter. Conservative title-only fallback.
 if flag:s=''
 s=html.unescape(re.sub(r'<[^>]+>',' ',s))
 return (x['title']+'\n'+s).strip(),flag
pairs=[clean(x) for x in c];texts=[x[0] for x in pairs]
(E/'sanitized_doc_ids.json').write_text(json.dumps([c[i]['_id'] for i,x in enumerate(pairs) if x[1]],indent=2))
with open(R/'data/processed/search_corpus.jsonl','w') as f:
 for x,t in zip(c,texts):f.write(json.dumps({'_id':x['_id'],'search_text':t})+'\n')
def tok(t):return re.findall(r'[a-z0-9_]+(?:[.+/\-][a-z0-9_]+)*',t.lower())
start=time.perf_counter(); counts=[collections.Counter(tok(t)) for t in texts]; lens=np.array([sum(x.values()) for x in counts]);avg=float(lens.mean());df=collections.Counter()
for x in counts:df.update(x.keys())
vocab={t:i for i,t in enumerate(sorted(df))};ri=[];co=[];vals=[];N=len(c)
for i,ct in enumerate(counts):
 for term,freq in ct.items():
  idf=math.log(1+(N-df[term]+.5)/(df[term]+.5));score=idf*freq*2.2/(freq+1.2*(.25+.75*lens[i]/avg))
  ri.append(i);co.append(vocab[term]);vals.append(score)
mat=csc_matrix((np.array(vals,dtype=np.float32),(ri,co)),shape=(N,len(vocab)))
index_sec=time.perf_counter()-start
print('BM25 ready',index_sec,'vocab',len(vocab),flush=True)
def sparse(query):
 terms=[vocab[t] for t in sorted(set(tok(query))) if t in vocab]
 return np.asarray(mat[:,terms].sum(axis=1)).ravel() if terms else np.zeros(N)
def top(scores,k=100):return np.lexsort((ids,-scores))[:k]
print('Loading encoder',MODEL,rev,flush=True)
model=SentenceTransformer(MODEL,revision=rev,device=config['device'],trust_remote_code=False)
model.max_seq_length=256
lens_tok=[]
for i in range(0,len(texts),256):lens_tok.extend(len(x) for x in model.tokenizer(texts[i:i+256],truncation=False,verbose=False)['input_ids'])
print('Token audit',np.percentile(lens_tok,[50,90,95,99]),'truncated',sum(x>256 for x in lens_tok),flush=True)
key=hashlib.sha256((rev+json.dumps(config,sort_keys=True)+''.join(texts)).encode()).hexdigest()
meta=E/'embedding_meta.json';vecfile=E/'corpus_embeddings.npy'
if vecfile.exists() and meta.exists() and json.load(open(meta))['key']==key:
 emb=np.load(vecfile);encode_sec=json.load(open(meta))['encode_sec']
else:
 start=time.perf_counter();emb=model.encode(texts,batch_size=128,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True);encode_sec=time.perf_counter()-start
 np.save(vecfile,emb);meta.write_text(json.dumps({'key':key,'encode_sec':encode_sec,'shape':list(emb.shape),'bytes':emb.nbytes}))
print('Encoding complete',encode_sec,flush=True)
# Dedicated warmups excluded from timings.
for text in list(q.values())[:3]:model.encode(text,normalize_embeddings=True);sparse(text)
results=[];timings={m:[] for m in ['bm25','dense','hybrid']};examples=[];run={m:{} for m in timings}
def metrics(order,rel):
 hits=[int(ids[i] in rel) for i in order[:10]]
 return {'MRR@10':next((1/(i+1) for i,h in enumerate(hits) if h),0),'Recall@10':sum(hits)/len(rel),'nDCG@10':sum(h/math.log2(i+2) for i,h in enumerate(hits))/sum(1/math.log2(i+2) for i in range(min(len(rel),10)))}
for num,qid in enumerate(sorted(q)):
 text=q[qid];t=time.perf_counter();a=sparse(text);ao=top(a);t1=time.perf_counter();v=model.encode(text,normalize_embeddings=True);b=emb@v;bo=top(b);t2=time.perf_counter()
 scores=collections.defaultdict(float)
 for order in [ao,bo]:
  for rank,i in enumerate(order,1):scores[int(i)]+=1/(60+rank)
 ho=sorted(scores,key=lambda i:(-scores[i],ids[i]));t3=time.perf_counter()
 timings['bm25'].append(t1-t);timings['dense'].append(t2-t1);timings['hybrid'].append(t3-t)
 row={'query_id':qid,'query':text}
 for name,order in [('bm25',ao),('dense',bo),('hybrid',ho)]:
  row[name]=metrics(order,rels[qid]);run[name][qid]=[str(ids[i]) for i in order]
 results.append(row)
 if num<5:examples.append({'query_id':qid,'query':text,'relevant_ids':sorted(rels[qid]),'results':{name:[{'id':str(ids[i]),'title':titles[ids[i]],'judged_relevant':ids[i] in rels[qid]} for i in order[:5]] for name,order in [('bm25',ao),('dense',bo),('hybrid',ho)]}})
 if num%50==0:print('Evaluated dev',num,flush=True)
summary={'scope':'214 project development queries against full 47,382-document corpus; no holdout scoring','n_queries':len(q),'n_documents':N,'environment':{'platform':platform.platform(),'torch':torch.__version__,'device':config['device'],'torch_threads':4},'index_seconds':index_sec,'encode_seconds':encode_sec,'embedding_bytes':emb.nbytes,'token_lengths':{'p50':float(np.percentile(lens_tok,50)),'p90':float(np.percentile(lens_tok,90)),'p95':float(np.percentile(lens_tok,95)),'p99':float(np.percentile(lens_tok,99)),'over_256':sum(x>256 for x in lens_tok),'total':len(lens_tok)},'sanitized_title_only':sum(x[1] for x in pairs),'metrics':{},'timing_note':'Single warm pass, batch-one queries; includes preprocessing/encoding/scoring/top-k; hybrid sequential sum plus fusion. Excludes startup, index building, document rendering and network. Development feasibility measurement, not production SLA.'}
for name in timings:
 summary['metrics'][name]={m:float(np.mean([x[name][m] for x in results])) for m in ['MRR@10','Recall@10','nDCG@10']}
 summary['metrics'][name].update({'p50_ms':float(np.percentile(timings[name],50)*1000),'p95_ms':float(np.percentile(timings[name],95)*1000)})
(E/'pilot_results.json').write_text(json.dumps(summary,indent=2));(E/'dev_per_query.json').write_text(json.dumps(results,indent=2));(E/'dev_rankings.json').write_text(json.dumps(run));(E/'dev_search_examples.json').write_text(json.dumps(examples,indent=2))
print(json.dumps(summary,indent=2))
