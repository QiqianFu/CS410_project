import pathlib,json,csv,re,hashlib,collections,random
import pyarrow.parquet as pq
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]
c=pq.read_table(R/'data/raw/corpus.parquet').to_pylist(); q=pq.read_table(R/'data/raw/queries.parquet').to_pylist()
rels=list(csv.DictReader(open(R/'data/raw/test.tsv'),delimiter='\t'))
print('schemas',c[0].keys(),q[0].keys(),rels[0]);print('sample',c[0],q[0])
ci={str(x['_id']):x for x in c}; qi={str(x['_id']):x for x in q}
qr=collections.defaultdict(set)
for x in rels:
 if int(x['score'])>0:qr[x['query-id']].add(x['corpus-id'])
assert len(ci)==len(c) and len(qi)==len(q)
assert all(x in qi for x in qr) and all(d in ci for rr in qr.values() for d in rr)
for name,rows in [('corpus',c),('queries',q)]:
 with open(R/f'data/processed/{name}.jsonl','w') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
# group queries sharing any judged positive or normalized exact query text
parent={x:x for x in qr}
def find(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
def union(a,b):parent[find(a)]=find(b)
seen={}; seen_text={}
for x in sorted(qr):
 for d in qr[x]:
  if d in seen:union(x,seen[d])
  seen[d]=x
 t=' '.join(qi[x]['text'].lower().split())
 if t in seen_text:union(x,seen_text[t])
 seen_text[t]=x
for x in qr:
 for d in qr[x]:
  if d in qr:union(x,d)
groups=collections.defaultdict(list)
for x in qr:groups[find(x)].append(x)
g=list(groups.values());random.Random(410).shuffle(g)
dev=[];test=[];target=round(len(qr)*.2)
for group in g:
 if len(dev)<target:dev.extend(group)
 else:test.extend(group)
for name,ids in [('dev',dev),('holdout',test)]:
 (R/f'data/splits/{name}_ids.json').write_text(json.dumps(sorted(ids),indent=2))
 with open(R/f'data/splits/{name}_qrels.tsv','w') as f:
  f.write('query-id\tcorpus-id\tscore\n')
  for x in sorted(ids):
   for d in sorted(qr[x]): f.write(f'{x}\t{d}\t1\n')
assert not set().union(*(qr[x] for x in dev)) & set().union(*(qr[x] for x in test))
stats={'corpus_count':len(c),'query_count':len(q),'qrels_count':len(rels),'judged_queries':len(qr),'label_counts':dict(collections.Counter(x['score'] for x in rels)), 'query_corpus_id_overlap':len(set(ci)&set(qi)), 'self_relevance_pairs':sum(x in qr[x] for x in qr),'missing_ids':0,'duplicate_corpus_ids':len(c)-len(ci),'duplicate_query_ids':len(q)-len(qi),'query_empty_title':sum(not x.get('title','') for x in q),'query_empty_text':sum(not x.get('text','') for x in q),'empty_corpus_title':sum(not x.get('title','') for x in c),'empty_corpus_text':sum(not x.get('text','') for x in c),'same_title_corpus':sum(v-1 for v in collections.Counter(x['title'].strip().lower() for x in c).values() if v>1),'duplicate_full_text_extras':sum(v-1 for v in collections.Counter((x['title']+' '+x['text']).strip().lower() for x in c).values() if v>1),'qrel_positive_counts':dict(collections.Counter(len(x) for x in qr.values())),'corpus_whitespace_words_percentiles':dict(zip(['min','p50','p90','p95','p99','max'],[float(x) for x in np.percentile([len((x['title']+' '+x['text']).split()) for x in c],[0,50,90,95,99,100])])),'dev_count':len(dev),'holdout_count':len(test),'components':len(g),'largest_component':max(map(len,g)),'split_seed':410,'split_method':'Connected components over shared positive IDs, query-to-query positives and normalized identical query text; seeded group shuffle; ~20% dev, remainder untouched holdout; project-defined split of BEIR test, NOT official BEIR dev.'}
patterns={'possible_duplicate':r'possible duplicate','stackexchange_question_url':r'(?:unix\.)?stackexchange\.com/questions/\d+','html_tag':r'</?(?:p|pre|code|a|blockquote)(?:\s|>)','duplicate_word':r'\bduplicate\b'}
stats['text_pattern_counts']={k:sum(bool(re.search(p,x['text'],re.I)) for x in c) for k,p in patterns.items()}
(R/'research/data_audit.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
# only development examples exposed in the readable sample
with open(R/'research/dev_examples.json','w') as f:
 json.dump([{'query':qi[x],'positive_documents':[ci[d] for d in sorted(qr[x])]} for x in sorted(dev)[:5]],f,indent=2)
