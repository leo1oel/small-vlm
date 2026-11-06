"""Restore exact manifest bytes to a NEW local review directory; never submit jobs."""
import argparse,hashlib,json,lzma
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',help='A package listed in references.json')
    parser.add_argument('destination',type=Path,help='A new directory that does not exist')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    index=json.loads((root/'references.json').read_text())
    entries=[x for x in index['references'] if x['package']==args.package]
    if not entries:parser.error('unknown package')
    if args.destination.exists():parser.error('destination already exists; preserve it')
    pending=[]
    for x in entries:
        b=(root/x['artifact']).read_bytes()
        assert len(b)==x['stored_bytes'] and hashlib.sha256(b).hexdigest()==x['stored_sha256']
        raw=lzma.decompress(b)
        assert len(raw)==x['raw_bytes'] and hashlib.sha256(raw).hexdigest()==x['raw_sha256']
        assert Path(x['raw_name']).name==x['raw_name']
        pending.append((x['raw_name'],raw))
    args.destination.mkdir(parents=True,exist_ok=False)
    for name,raw in pending:
        with (args.destination/name).open('xb') as f:f.write(raw)
    print(json.dumps({'status':'verified','package':args.package,'files':len(pending)}))

if __name__=='__main__':main()
