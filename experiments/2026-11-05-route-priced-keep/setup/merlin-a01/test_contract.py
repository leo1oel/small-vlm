import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contract import ARMS, HEAD, ANCHOR, PRICES, expected_weights, sha, validate_checkpoint_config, validate_release_gate
from metric_guard import Guard, GateFailure, parse_record
from eval_gate import validate as validate_eval
import submit

def model(arm):
    d={'image_depth_router':True}
    for k,v in {'penalty_weight':PRICES[arm],'grad_floor':0,'straight_through':False,'soft_keys':False,'gating':'soft','anneal_start':.03,'anneal_end':.132351,'temperature_end':.05,'schedule_steps':22667,'penalty_layer_weights':expected_weights(arm)}.items(): d['image_depth_router_'+k]=v
    return d

class ContractTests(unittest.TestCase):
    def test_four_configs_and_wrong_strength(self):
        for arm in ARMS:
            d=model(arm); validate_checkpoint_config(arm,d)
            d['image_depth_router_penalty_weight']=.03
            with self.assertRaises(AssertionError): validate_checkpoint_config(arm,d)

    def test_held_weights_and_default_profile(self):
        d=model(ARMS[-1]); d['image_depth_router_penalty_layer_weights']=expected_weights(ARMS[0])
        with self.assertRaises(AssertionError): validate_checkpoint_config(ARMS[-1],d)
        d=model(ARMS[0]); d['image_depth_router_straight_through']=True
        with self.assertRaises(AssertionError): validate_checkpoint_config(ARMS[0],d)

    def test_release_requires_all_four_and_exact_bindings(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); evidence=p/'evidence.json'; evidence.write_text('{}')
            gate=p/'gate.json'
            d=dict(head=HEAD,status='passed',formal_allowed=True,eligible_arms=ARMS,smokes={a:{} for a in ARMS},bindings=[dict(path=str(evidence),sha256=sha(evidence))])
            gate.write_text(json.dumps(d)); validate_release_gate(gate,sha(gate))
            evidence.write_text('{"changed":true}')
            with self.assertRaises(AssertionError): validate_release_gate(gate,sha(gate))
            evidence.write_text('{}'); d['eligible_arms']=ARMS[:-1]; gate.write_text(json.dumps(d))
            with self.assertRaises(AssertionError): validate_release_gate(gate,sha(gate))

    def test_score_all_conditions_and_router_required(self):
        rows=[dict(key=str(i),target_tokens=3,correct_nll_sum=3.,correct_eos_nll=1.,shuffled_nll_sum=5.,shuffled_eos_nll=1.,blank_nll_sum=7.,blank_eos_nll=1.) for i in range(20)]
        data=dict(checkpoint='/cp',self_distill_path='single',sdpa_backend='math',rows=rows,aggregate=dict(conditions=['correct','shuffled','blank'],caption_token_weighted_nll=[1.,2.,3.]),image_depth_router=dict(keep_fraction_per_layer=[1.]*28))
        passed=dict(checkpoint='/cp',scores=[dict(output='/score.json',sha256='bound',path='single',nll=1.)])
        validate_eval(95,ARMS[0],passed,[],lambda *a:data)
        for mutation in ['keep','path','math','tokens']:
            d=copy.deepcopy(data)
            if mutation=='keep':d['image_depth_router']['keep_fraction_per_layer'][0]=.5
            elif mutation=='path':d['checkpoint']='/wrong'
            elif mutation=='math':d['sdpa_backend']='flash'
            else:d['rows'][0]['target_tokens']=1
            with self.assertRaises(AssertionError):validate_eval(95,ARMS[0],passed,[],lambda *a:d)

    def test_submit_exactly_once(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); cfgpath=p/'cfg.json'; cfgpath.write_text('{}'); manifest=p/'manifest.json';manifest.write_text('{}')
            cfg=dict(control=str(p/'control'),kind='smoke',arm=ARMS[0])
            def validate(_):
                assert not Path(cfg['control']).exists()
                return cfg,manifest
            reply=type('Reply',(),dict(returncode=0,stdout='https://x/development/instance/jobs/1234567890abcdef',stderr=''))()
            with patch.object(submit,'validate',side_effect=validate),patch.object(submit.subprocess,'run',return_value=reply) as native,contextlib.redirect_stdout(io.StringIO()):
                submit.submit(cfgpath)
                with self.assertRaises(AssertionError):submit.submit(cfgpath)
                self.assertEqual(native.call_count,1)

    def test_unknown_submission_is_retained_not_retried(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); cfgpath=p/'cfg.json';cfgpath.write_text('{}'); manifest=p/'manifest.json';manifest.write_text('{}')
            cfg=dict(control=str(p/'control'),kind='smoke',arm=ARMS[0])
            reply=type('Reply',(),dict(returncode=1,stdout='',stderr='unstructured failure'))()
            with patch.object(submit,'validate',return_value=(cfg,manifest)),patch.object(submit.subprocess,'run',return_value=reply) as native:
                with self.assertRaises(RuntimeError):submit.submit(cfgpath)
                self.assertTrue((p/'control/submission-unknown.json').exists())
                self.assertEqual(native.call_count,1)

if __name__=='__main__':unittest.main()
