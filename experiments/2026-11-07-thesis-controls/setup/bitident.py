"""Outputs of the default model paths, for an exact before/after comparison (SMA-66).

Run once with PYTHONPATH on the base tree and once on this branch; the tests directory
on the path supplies the tiny-model fixtures. Covers every comparator path this
experiment reuses: N-dist (N-none shares its code path), R-CE, R-SEP, S, S with a zero
KL weight, S-own, and SMA-65's P and P+R, each with its training loss and logged
components, every gradient, its logits and greedy generation on every path it has.
"""

import sys

import torch

out_path = sys.argv[1]

from test_caption_structure import tiny_model  # noqa: E402
from test_route_selfdistill import batch, native, own_teacher, self_distilled  # noqa: E402
from test_twopass_reader import plain_two_pass, with_reader  # noqa: E402

from vlm.inference.eval import set_self_distill_eval_path  # noqa: E402

torch.use_deterministic_algorithms(True)


def run(name, build, paths):
    model = build()
    torch.manual_seed(0)
    data = batch()
    model.train()
    output = model(**data)
    output.loss.backward()
    record = {f"{name}/loss": output.loss.detach()}
    for key, value in getattr(model, "_last_ce_components", {}).items():
        record[f"{name}/component/{key}"] = value.detach().clone()
    for pname, parameter in model.named_parameters():
        if parameter.grad is not None:
            record[f"{name}/grad/{pname}"] = parameter.grad.detach().clone()
    model.eval()
    for path in paths:
        if path != "none":
            set_self_distill_eval_path(model, path)
        with torch.no_grad():
            record[f"{name}/logits/{path}"] = model(**data).logits
            generated = model.generate(
                inputs=data["input_ids"][:, :1],
                images=data["images"],
                image_position_ids=data["image_position_ids"],
                min_new_tokens=4,
                max_new_tokens=4,
                do_sample=False,
                return_dict_in_generate=True,
                output_logits=True,
            )
        record[f"{name}/generate/{path}"] = torch.stack(generated.logits)
    return record


def p_plus_r():
    torch.manual_seed(11)
    return with_reader(plain_two_pass(), perturb=True)


records = {}
records.update(run("n-dist", native, ["none"]))
records.update(run("r-ce", tiny_model, ["none"]))
records.update(run("r-sep", lambda: tiny_model(source_conditional_separate_sources=True), ["none"]))
records.update(run("s", self_distilled, ["single", "two_pass"]))
records.update(
    run("s-kl0", lambda: self_distilled(self_distill_kl_weight=0.0), ["single", "two_pass"])
)
records.update(run("s-own", lambda: own_teacher()[1], ["single", "two_pass"]))
records.update(run("p", plain_two_pass, ["single", "two_pass"]))
records.update(run("p+r", p_plus_r, ["single", "two_pass"]))
torch.save(records, out_path)
print(f"{len(records)} tensors -> {out_path}")
