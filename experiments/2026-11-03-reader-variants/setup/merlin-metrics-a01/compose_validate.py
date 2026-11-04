"""CPU-only composition of the approved launcher; never executes submit or train."""
import argparse, importlib.util, json, os, sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

cfg=json.loads(Path(sys.argv[1]).read_text());repo=Path(cfg['repo'] if len(sys.argv)<3 else sys.argv[2])
sys.path[:0]=[str(repo/'devtools'),str(repo/'src')]
import campaign
schema_spec=importlib.util.spec_from_file_location('small_vlm_schema',repo/'src/vlm/config/config_schema.py');schema=importlib.util.module_from_spec(schema_spec);sys.modules[schema_spec.name]=schema;schema_spec.loader.exec_module(schema);schema.register_configs()
os.environ.update(VLM_CLUSTER='merlin',VLM_RUNS_ROOT=cfg['root']+'/runs',VLM_CHECKPOINTS=cfg['shared_root']+'/checkpoints',VLM_HF_HOME=cfg['shared_root']+'/hf',VLM_DATASETS=cfg['shared_root']+'/datasets',VLM_RECAP_WDS=cfg['shared_root']+'/datasets/encoder-recap-clean-v1')
records=[]
for arm in cfg['smoke_arms']:
 for mode in ['smoke','full']:
    parser=argparse.ArgumentParser();campaign._common(parser)
    a=parser.parse_args([arm,'--size','0.6b','--seed','42','--mode',mode,'--root',cfg['campaign_root']])
    plan=campaign.make_plan(a,4,4)
    with initialize_config_dir(config_dir=str(repo/'src/vlm/config'),version_base=None):c=compose(config_name=plan.config,overrides=plan.overrides)
    t=c.trainer;d=c.dataset
    assert (plan.world,plan.nproc,plan.grad_accum,plan.token_budget,plan.max_steps,plan.seed)==(4,4,2,8000,22667,42)
    assert plan.throughput=='default' and plan.segment_steps==(4 if mode=='smoke' else None)
    assert t.max_steps==22667 and t.gradient_accumulation_steps==2 and d.batch_token_budget==8000 and d.stream_seed_offset==0
    assert t.seed==42 and t.warmup_steps==.03 and t.lr_scheduler_type=='cosine' and t.bf16 and t.deepspeed is None and not t.compile_decoder_layers
    assert all(float(t.learning_rate[k])==2e-5 for k in ['language_model_learning_rate','connector_learning_rate','visual_encoder_learning_rate','default_lr'])
    assert t.logging_steps==1 and t.max_grad_norm==1 and t.adam_beta1==.9 and t.adam_beta2==.999
    assert not t.save_only_model and t.attn_implementation==('sdpa' if arm.startswith('x-') else 'sdpa_xmodal')
    if cfg['pr']==89:
        assert c.model.self_distill.teacher_norms and c.model.self_distill.teacher_connector
    if cfg['pr']==93 and arm=='n-reader-gains':
        assert c.model.separate_image_reader.reader_lr_multiplier==10
    if cfg['pr']==94 and arm!='x-dist':
        r=c.model.image_depth_router
        expected={'x-route-anneal':(0,False,False),'x-route-floor':(.05,False,False),'x-route-straight':(.05,True,False),'x-route-straight-keys':(.05,True,True),'x-route-priced':(0,False,False)}[arm]
        assert (r.grad_floor,r.straight_through,r.soft_keys)==expected
        assert r.gating=='soft' and r.temperature_end==.05 and r.anneal_start==.03 and r.anneal_end==.132351
        assert r.penalty_weight==.03 and r.penalty_start==.03 and r.penalty_ramp==.07
        assert len(r.penalty_layer_weights)==(28 if arm=='x-route-priced' else 0)
    records.append(dict(arm=arm,mode=mode,plan=plan.__dict__,trainer=OmegaConf.to_container(t,resolve=True),model=OmegaConf.to_container(c.model,resolve=True),dataset=OmegaConf.to_container(d,resolve=True)))
print(json.dumps(dict(status='passed',pr=cfg['pr'],head=cfg['head'],records=records),indent=2))
