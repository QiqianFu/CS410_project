"""Download pinned, public BEIR Unix artifacts. Does not execute dataset code."""
import urllib.request, hashlib, json, pathlib, datetime
ROOT=pathlib.Path(__file__).resolve().parents[1]
FILES=[
 ('BeIR/cqadupstack','e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c','unix/corpus/corpus-00000-of-00001.parquet','corpus.parquet'),
 ('BeIR/cqadupstack','e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c','unix/queries/queries-00000-of-00001.parquet','queries.parquet'),
 ('BeIR/cqadupstack-qrels','13595a9f221256a9a21e91c8b0fed3563382b6a7','unix/test.tsv','test.tsv'),
 ('BeIR/cqadupstack','e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c','README.md','dataset_card.md'),
 ('BeIR/cqadupstack-qrels','13595a9f221256a9a21e91c8b0fed3563382b6a7','README.md','qrels_card.md')]
manifest=[]
for repo,rev,name,out in FILES:
 u=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}'
 p=ROOT/'data/raw'/out
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part')
  with urllib.request.urlopen(u,timeout=120) as r,open(tmp,'wb') as w:
   while chunk:=r.read(1024*1024): w.write(chunk)
  tmp.replace(p)
 manifest.append(dict(path=str(p.relative_to(ROOT)),url=u,revision=rev,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 print(out,p.stat().st_size,flush=True)
(ROOT/'data/manifest.json').write_text(json.dumps({'downloaded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':manifest},indent=2))
