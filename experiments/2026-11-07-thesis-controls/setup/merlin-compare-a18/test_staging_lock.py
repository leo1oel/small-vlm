import ast,unittest
from pathlib import Path
class StagingLockTests(unittest.TestCase):
 def test_runtime_and_input_copy_share_lock(self):
  tree=ast.parse((Path(__file__).parent/'worker.py').read_text());matches=[]
  for node in ast.walk(tree):
   if not isinstance(node,ast.With):continue
   if not any(isinstance(item.context_expr,ast.Call) and isinstance(item.context_expr.func,ast.Name) and item.context_expr.func.id=='DirLock' for item in node.items):continue
   calls=[x for statement in node.body for x in ast.walk(statement) if isinstance(x,ast.Call)]
   runtime=[x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='run' and x.args and isinstance(x.args[0],ast.Constant) and x.args[0].value=='runtime']
   copies=[x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='copy_inputs']
   if runtime and copies:matches.append(node)
  self.assertEqual(len(matches),1)
if __name__=='__main__':unittest.main()
