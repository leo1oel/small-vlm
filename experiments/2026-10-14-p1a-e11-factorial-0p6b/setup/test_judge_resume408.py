"""Offline regression: resume calls only missing images and preserves prior JSONL bytes."""
import argparse
import json
import sys
import types
import pytest
import devtools.eval_capeval_judge as judge

@pytest.mark.parametrize('invalid', [False, True])
def test_resume_preserves_rows_and_rejects_mismatched_caption(tmp_path, monkeypatch, invalid):
    units = [{
        'image_id': str(i), 'model_id': 'test-model', 'caption': f'caption-{i}',
        'checklist_items': ['item'], 'image_path': f'{i}.jpg',
        'absolute_image_path': f'/test/{i}.jpg', 'domain': 'test',
    } for i in range(2)]
    old = {**units[0], 'status': 'ok', 'yes1': 1, 'no1': 0, 'not_mentioned1': 0,
           'total1': 1, 'gt_verdicts': [{'item_index': 0, 'verdict': 'yes', 'reasoning': 'test'}]}
    if invalid:
        old['caption'] = 'changed'
    prefix = (json.dumps(old, separators=(',', ':')) + '\n').encode()
    (tmp_path/'evaluate.jsonl').write_bytes(prefix)
    def prepare(args):
        (tmp_path/'prepared.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in units))
    modules = {
        'capeval.metrics.aggregate': {'cmd_metrics': lambda args: None},
        'capeval.metrics.report': {'cmd_report': lambda args: None},
        'capeval.score.prepare': {'cmd_prepare': prepare},
        'capeval.score.evaluate': {
            'build_single_pass_user_prompt': lambda caption, items: caption,
            'normalize_verdict_list': lambda verdicts: (1,0,0),
            'parse_single_pass_json': lambda raw,n: ({'verdicts':['yes'],'reasonings':['test']},None),
        },
        'capeval.score.io': {
            'SINGLE_PASS_SYSTEM': 'test',
            'iter_jsonl': lambda p: (json.loads(l) for l in open(p) if l.strip()),
        },
    }
    for name,attrs in modules.items():
        module=types.ModuleType(name)
        for k,v in attrs.items():setattr(module,k,v)
        monkeypatch.setitem(sys.modules,name,module)
    for name in ['AZURE_OPENAI_ENDPOINT','AZURE_OPENAI_API_VERSION','AZURE_OPENAI_API_KEY','AZURE_OPENAI_DEPLOYMENT']:
        monkeypatch.setenv(name, 'https://example.invalid' if name.endswith('ENDPOINT') else 'test')
    args=argparse.Namespace(benchmark_root=tmp_path,captions=tmp_path/'captions.json',model_name='test-model',output_dir=tmp_path,judge_model='test',workers=8,max_completion_tokens=8192,output_retries=5,limit=2)
    monkeypatch.setattr(judge,'parse_args',lambda:args)
    calls=[]
    def request(url,headers,system,prompt,tokens):
        calls.append(prompt)
        return json.dumps({'gt_verdicts':[{'item_index':0,'verdict':'yes','reasoning':'test'}]}),'test'
    monkeypatch.setattr(judge,'request_judgment',request)
    if invalid:
        with pytest.raises(ValueError,match='existing evaluation changed'):
            judge.main()
        assert calls==[] and (tmp_path/'evaluate.jsonl').read_bytes()==prefix
    else:
        judge.main()
        assert calls==['caption-1']
        data=(tmp_path/'evaluate.jsonl').read_bytes()
        assert data.startswith(prefix) and len(data.splitlines())==2
        assert json.loads((tmp_path/'judge_metadata.json').read_text())['num_images']==2
