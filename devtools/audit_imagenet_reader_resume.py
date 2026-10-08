"""Compare restored parameters and logits on the same real inputs and device."""

import argparse
import contextlib
import json
from pathlib import Path

import torch
from imagenet_reader_contract import Samples, audit_source, build, collate, imagenet_layout


def backward_audit(model, root, data):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    state = torch.load(
        root / "smoke/checkpoint-2/pytorch_model.bin",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    del state
    model.train()
    batch = {k: v.cuda() for k, v in collate([data[i] for i in range(4)]).items()}
    report = {}
    for backend in ("default", "math"):
        reference, reference_logits = {}, None
        largest = (0.0, "")
        logits_difference = 0.0
        for repeat in range(2):
            torch.manual_seed(42)
            model.zero_grad(set_to_none=True)
            context = (
                sdpa_kernel(SDPBackend.MATH) if backend == "math" else contextlib.nullcontext()
            )
            with context, torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch)
                output.loss.backward()
            if repeat == 0:
                reference_logits = output.logits.detach().cpu()
            else:
                logits_difference = (
                    (reference_logits - output.logits.detach().cpu()).abs().max().item()
                )
            for name, parameter in model.named_parameters():
                if repeat == 0:
                    reference[name] = (
                        None if parameter.grad is None else parameter.grad.cpu().clone()
                    )
                else:
                    assert (reference[name] is None) == (parameter.grad is None), name
                    if parameter.grad is not None:
                        delta = (reference[name] - parameter.grad.cpu()).abs().max().item()
                        if delta > largest[0]:
                            largest = delta, name
        report[backend] = dict(
            max_gradient_difference=largest[0],
            parameter=largest[1],
            max_logit_difference=logits_difference,
        )
        print(backend, report[backend], flush=True)
    (root / "backward-audit.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backward-only", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(4)
    model, _ = build(args.arm, 42)
    initialization = audit_source(model)
    model = model.cuda().eval()
    _, val, _ = imagenet_layout(Path("/gpfs/datasets/imagenet"))
    data = Samples(val[:32], 42, False)
    if args.backward_only:
        backward_audit(model, args.root, data)
        return
    states = [
        torch.load(
            args.root / mode / "final/pytorch_model.bin",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        for mode in ("smoke", "resume")
    ]
    assert states[0].keys() == states[1].keys()
    max_delta = 0.0
    for name, value in states[0].items():
        difference = (value.float() - states[1][name].float()).abs().max().item()
        max_delta = max(max_delta, difference)
    outputs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for state in (*states, states[0]):
            model.load_state_dict(state, strict=True)
            rows = []
            for start in range(0, 32, 8):
                batch = {
                    k: v.cuda()
                    for k, v in collate([data[i] for i in range(start, start + 8)]).items()
                }
                rows.append(model(**batch).logits.float().cpu())
            outputs.append(torch.cat(rows))
    difference = (outputs[0] - outputs[1]).abs()
    repeat = (outputs[0] - outputs[2]).abs().max().item()
    model.float()
    precise = []
    with torch.inference_mode():
        for state in states:
            model.load_state_dict(state, strict=True)
            rows = []
            for start in range(0, 32, 8):
                batch = {
                    k: v.cuda()
                    for k, v in collate([data[i] for i in range(start, start + 8)]).items()
                }
                rows.append(model(**batch).logits.cpu())
            precise.append(torch.cat(rows))
    report = dict(
        arm=args.arm,
        initialization=initialization,
        max_parameter_difference=max_delta,
        max_logit_difference=difference.max().item(),
        mean_logit_difference=difference.mean().item(),
        repeat_forward_max_difference=repeat,
        top1_changes=int((outputs[0].argmax(-1) != outputs[1].argmax(-1)).sum()),
        fp32_max_logit_difference=(precise[0] - precise[1]).abs().max().item(),
        fp32_top1_changes=int((precise[0].argmax(-1) != precise[1].argmax(-1)).sum()),
    )
    torch.save(outputs, args.root / "resume-audit-logits.pt")
    (args.root / "resume-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
