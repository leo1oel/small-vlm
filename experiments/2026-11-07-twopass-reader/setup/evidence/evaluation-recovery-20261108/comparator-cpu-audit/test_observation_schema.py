"""Exercise the exact schema predicates in the labelled CPU validator."""
import ast,json
from pathlib import Path
import numpy as np
source=Path(__file__).with_name('validate_eval_v2.py')
tree=ast.parse(source.read_text());predicates={}
for n in ast.walk(tree):
 if isinstance(n,ast.Assert):
  s=ast.unparse(n.test)
  if "header.get('self_distill_path', 'single')" in s:predicates['header']=compile(ast.Expression(n.test),str(source),'eval')
  if "judge['counts'].shape" in s:predicates['judge']=compile(ast.Expression(n.test),str(source),'eval')
assert set(predicates)=={'header','judge'}
def header(value,path):
 return eval(predicates['header'],{'header':value,'path':path,'cp':Path('/cp')})
def judge(images,counts):
 return eval(predicates['judge'],{'judge':{'images':np.zeros(images),'counts':np.zeros(counts)}})
base={'checkpoint':'/cp','dtype':'fp32'}
assert header(base,'single')
assert not header(base,'two_pass')
assert header(dict(base,self_distill_path='two_pass'),'two_pass')
assert not header(dict(base,self_distill_path='two_pass'),'single')
assert judge((300,),(3,300,3))
assert not judge((299,),(3,299,3))
assert not judge((300,),(2,300,3))
assert not judge((300,),(3,300,2))
assert not judge((300,1),(3,300,3))
report={'status':'passed','fixture_checks':9,'scope':'exact validator schema predicates; no model or scientific changes'}
Path(__file__).with_name('schema-validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
