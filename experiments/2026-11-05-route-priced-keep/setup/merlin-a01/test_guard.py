import unittest
import json
from metric_guard import Guard, GateFailure, relative, parse_record, startup_record

def stream(metrics,nonfinite=()):return 'svlm-public-training-metrics: '+json.dumps(dict(schema=1,metrics=metrics,nonfinite_fields=list(nonfinite)))

def row(**kw):return dict(loss=6.,grad_norm=1.,peak_memory_allocated_gib=30.,**kw)
class Checks(unittest.TestCase):
    def test_anchor_match(self):self.assertEqual(relative({'loss':6.0001},{'loss':6},1e-4)['loss']['tolerance'],1e-4)
    def test_anchor_mismatch(self):
        with self.assertRaises(GateFailure):relative({'loss':6.1},{'loss':6},1e-4)
    def test_metrics_only(self):
        self.assertIsNone(parse_record('private arbitrary output'))
        with self.assertRaises(GateFailure):parse_record(stream(dict(loss=6.,grad_norm=2.,step=1,secret='never-publish')))
    def test_nonfinite(self):
        for token in ['nan','inf','-inf']:
            r=parse_record(stream(dict(loss=token,grad_norm=1.,step=1),['loss']))
            with self.assertRaises(GateFailure):Guard(89,'n-selfdistill-own',False).update(r)
    def test_never_eval_calls(self):
        self.assertIsNone(parse_record("{'loss': __import__('os'), 'grad_norm': 1.0}"))
        with self.assertRaises(GateFailure):parse_record('svlm-public-training-metrics: '+"{'loss': __import__('os')}")
    def test_sequence(self):
        with self.assertRaises(GateFailure):Guard(89,'a',False).update(row(step=2))
    def test_memory(self):
        r=row();r['peak_memory_allocated_gib']=80
        with self.assertRaises(GateFailure):Guard(93,'n-reader',True).update(r)
    def test_router_smoke(self):
        r=row(route_gate=.95257413,route_penalty_weight=0,**{f'route_keep_l{i:02}':1. for i in range(1,29)})
        g=Guard(95,'x-route-floor',True)
        for _ in range(4):g.update(r)
        r['route_keep_l28']=0
        with self.assertRaises(GateFailure):g.update(r)
    def test_reader_spike(self):
        g=Guard(93,'n-reader',False)
        for i in range(199):
            r=row();r['grad_norm']=11 if i==0 else 1;g.update(r)
        with self.assertRaises(GateFailure):g.update(row())
    def test_router_grad(self):
        g=Guard(95,'x-route-floor',False)
        for _ in range(680):g.update(row(route_keep=1.))
        r=row(route_keep=1.);r['grad_norm']=1001
        with self.assertRaises(GateFailure):g.update(r)
    def test_router_window(self):
        g=Guard(95,'x-route-floor',False)
        for _ in range(680):g.update(row(route_keep=1.))
        r=row(route_keep=1.);r['grad_norm']=11
        for _ in range(30):g.update(r)
        with self.assertRaises(GateFailure):g.update(r)
    def test_collapse(self):
        g=Guard(95,'x-route-floor',False)
        for _ in range(2267):g.update(row(route_keep=.02))
        with self.assertRaises(GateFailure):g.update(row(route_keep=.02))
    def test_startup(self):
        self.assertEqual(startup_record('• self_distill_teacher: 2.2M (100.0% of 2.2M) [trainable]')['state'],'trainable')
        self.assertEqual(startup_record('• separate_image_reader: 448 (100.0% of 448) [trainable]')['count'],'448 (100.0% of 448)')
        self.assertFalse(startup_record("Training throughput levers applied: {'slice_image_padding': 1}; skipped: ['flex_attention (source-routed attention readers keep SDPA)']")['flex_applied'])
        self.assertTrue(startup_record("Training throughput levers applied: {'flex_attention': 1}; skipped: none")['flex_applied'])
if __name__=='__main__':unittest.main()
