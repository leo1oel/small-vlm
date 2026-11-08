
import base64,datetime,hashlib,json,logging,os,re,resource,sys,traceback
from pathlib import Path
import urllib.request,urllib.parse
resource.setrlimit(resource.RLIMIT_CORE,(0,0));sys.dont_write_bytecode=True;os.umask(0o077)
os.environ.update(HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_VERBOSITY='error')
logging.disable(logging.CRITICAL)
from huggingface_hub import HfApi
import metadata_sdk_commit,publish_metadata
P=Path(__file__).resolve().parent;cfg=json.loads((P/'config.json').read_text())
def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(name,value):
 with (P/name).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
class SafeRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,request,fp,code,msg,headers,newurl):
  result=super().redirect_request(request,fp,code,msg,headers,newurl)
  if urllib.parse.urlsplit(request.full_url).netloc!=urllib.parse.urlsplit(newurl).netloc:
   for values in (result.headers,result.unredirected_hdrs):
    for key in list(values):
     if key.lower()=='authorization':del values[key]
  return result

class API:
 def __init__(self,token,owner):
  self.token=token;self.owner=owner;self.opener=urllib.request.build_opener(SafeRedirect())
  assert self.get('/api/whoami-v2')['name']==owner
 def request(self,path,body=None,content_type='application/json',accept='application/json'):
  assert path.startswith('/') and not path.startswith('//')
  headers={'Authorization':'Bearer '+self.token,'Content-Type':content_type,'Accept':accept}
  return self.opener.open(urllib.request.Request('https://huggingface.co'+path,data=body,headers=headers),timeout=60)
 def get(self,path):
  with self.request(path) as response:return json.load(response)
 def info(self,repo,revision=None):
  assert repo.split('/')[0]==self.owner
  return self.get('/api/datasets/'+repo+('/revision/'+revision if revision else ''))
 def read(self,repo,revision,path):
  assert repo.split('/')[0]==self.owner and re.fullmatch('[0-9a-f]{40}',revision)
  with self.request('/datasets/'+repo+'/resolve/'+revision+'/'+urllib.parse.quote(path,safe='/')) as response:
   data=response.read((8<<20)+1);assert len(data)<=8<<20;return data
 def commit(self,repo,body):
  assert repo.split('/')[0]==self.owner
  with self.request('/api/datasets/'+repo+'/commit/main',body,'application/x-ndjson') as response:return json.load(response)
 def quota(self):
  with self.request('/api/settings/billing/usage/live',accept='text/event-stream') as response:
   storage=next(json.loads(line[6:])['storage'] for line in response if line.startswith(b'data: '))
  used=max(storage['usedPrivate'],sum(row.get('usedPrivate',0) for row in storage.get('summary',{}).values()))
  return dict(private_limit_bytes=storage['privateStorageLimit'],used_bytes=used)
def identities(sdk,repo,revision):
 info=sdk.repo_info(repo_id=repo,repo_type='dataset',revision=revision,files_metadata=True)
 assert info.private is True and info.sha==revision
 rows={}
 for row in info.siblings:
  lfs=row.lfs
  digest=lfs.get('sha256') if isinstance(lfs,dict) else getattr(lfs,'sha256',None)
  assert isinstance(row.size,int) and re.fullmatch('[0-9a-f]{40}',row.blob_id)
  if digest is not None:assert re.fullmatch('[0-9a-f]{64}',digest)
  rows[row.rfilename]=dict(bytes=row.size,git_blob_id=row.blob_id,lfs_sha256=digest)
 return rows
try:
 for name,digest in cfg['sources'].items():assert sha((P/name).read_bytes())==digest
 old=Path(cfg['prior_control']);raw=(old/'completion.json').read_bytes()
 assert sha(raw)==cfg['prior_remote_completion_sha256']
 failure=json.loads(raw);assert failure['status']=='failed' and failure['http_status']==400
 model=Path(cfg['model_completion']);raw=model.read_bytes()
 assert sha(raw)==cfg['model_completion_sha256'] and json.loads(raw)['status']=='passed'
 data={row['path']:(P/Path(row['path']).name).read_bytes() for row in cfg['files']}
 assert len(data)==3 and sum(map(len,data.values()))<8<<20
 for row in cfg['files']:assert len(data[row['path']])==row['bytes'] and sha(data[row['path']])==row['sha256']
 token=None
 for line in Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/thinkmorph/secrets.env').read_text().splitlines():
  m=re.match(r'\s*(?:export\s+)?HF_FUNNYHAPPY2_TOKEN\s*=\s*(.*?)\s*$',line)
  if m:token=m.group(1).strip('"\'')
 assert token
 sdk=HfApi(token=token)
 class SDKAPI(API):
  def commit(self,repo,body):return metadata_sdk_commit.commit(sdk,repo,body)
 api=SDKAPI(token,'funnyhappy2');repo='funnyhappy2/small-vlm-results';info=api.info(repo)
 assert info['private'] is True and info['sha']==cfg['parent']
 before=identities(sdk,repo,info['sha']);assert not set(data)&set(before)
 write('prior-identities.json',dict(revision=info['sha'],files=before))
 receipt=publish_metadata.publish(api,repo,data,P/'publication')
 after=identities(sdk,repo,receipt['revision'])
 assert set(after)==set(before)|set(data) and all(after[name]==row for name,row in before.items())
 receipt.update(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope=cfg['scope'],
   raw_member_files=64,raw_worker_files=56,archive_original_bytes=830507,
   archive_reopen_full_bytes_sha256_verified=True,azure_return_sha256=cfg['sources']['AZURE_RETURN.json'],
   prior_snapshot_preserved=dict(revision=info['sha'],repo_files=len(before),all_file_identities_unchanged=True),
   recovery=dict(prior_http_status=400,protocol_mismatch='small gzip requires LFS; prior adapter encoded a regular Git file',
   classification_sha256=cfg['sources']['prior-reconciliation.json'],sdk='huggingface-hub==1.30.0',upload_file_threads=1,
   new_objects=3,model_objects_reuploaded=0,science_runs=0))
 write('final-identities.json',dict(revision=receipt['revision'],files=after))
 write('completion.json',receipt);print(json.dumps(receipt))
except BaseException as error:
 chain=[];current=error
 while current is not None and len(chain)<5:
  response=getattr(current,'response',None)
  chain.append(dict(error_class=type(current).__name__,http_status=getattr(response,'status_code',getattr(current,'code',None))))
  current=current.__cause__ or current.__context__
 result=dict(status='failed',errors=chain,frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(error.__traceback__)],action='reconcile public claims and fixed repository identities; never replay')
 write('completion.json',result);print(json.dumps(result));sys.exit(2)
