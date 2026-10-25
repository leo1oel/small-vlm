import json,math,hashlib
from pathlib import Path

def validate(out, world, step, exclusion_sha):
    cp=Path(out)/f'checkpoint-{step}'
    read=lambda n:json.loads((cp/n).read_text())
    state=read('trainer_state.json');complete=read('checkpoint_complete.json');manifest=read('vision_distill_config.json')
    assert state['global_step']==complete['global_step']==step and complete['world_size']==world
    c=manifest['training_contract'];ga=1024//(world*128)
    assert c['max_steps']==12520 and c['seed']==42 and c['world_size']==world and c['per_device_train_batch_size']==128 and c['gradient_accumulation_steps']==ga
    assert c['bf16'] is True and c['fp16'] is False and c['warmup_steps']==376
    assert c['language_model_lr']==3e-4 and c['connector_lr']==1e-3
    m=manifest['dataset_mixture'];assert m['weights']==dict(imagenet=.25,cc12m=.25,places365=.25,docmatix=.125,websight=.125)
    assert m['micro_batches_per_rank']==12520*ga and m['total_expected_images_global']==12520*1024
    assert m['exclusion']['sha256']==exclusion_sha and m['exclusion']['count']==7004909 and m['exclusion']['hamming_radius']==2
    streams=[]
    for rank in range(world):
        name=f'hf_stream_state_rank{rank}.json';d=read(name)
        assert d['topology']['world_size']==world and d['topology']['batch_size']==128
        assert d['loader_state']['micro_batches']==step*ga
        streams.append(dict(rank=rank,micro_batches=d['loader_state']['micro_batches'],sha256=hashlib.sha256((cp/name).read_bytes()).hexdigest(),stats=d['loader_state']['stats']))
    rows=[x for x in state['log_history'] if 'loss' in x];assert rows and rows[-1]['step']==step
    for x in rows:
        assert math.isfinite(x['loss']) and math.isfinite(x['grad_norm'])
    if step==4:assert [x['step'] for x in rows]==[1,2,3,4]
    return dict(status='passed',checkpoint=str(cp),step=step,world_size=world,training_contract=c,dataset_mixture=m,stream_states=streams,rows=rows if step==4 else [rows[-1]],manifest_sha256=hashlib.sha256((cp/'vision_distill_config.json').read_bytes()).hexdigest())
