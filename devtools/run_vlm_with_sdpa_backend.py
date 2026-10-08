"""Launch VLM with an optional, job-local CUDA SDPA backend override."""

import os

import torch


def configure_sdpa_backends() -> None:
    """Disable only cuDNN SDPA when requested by the launch environment."""
    disable_cudnn = os.environ.get("VLM_DISABLE_CUDNN_SDPA") == "1"
    checkpoint_chunked_ce = os.environ.get("VLM_CHECKPOINT_CHUNKED_CE") == "1"
    if disable_cudnn:
        torch.backends.cuda.enable_cudnn_sdp(False)
    states = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "memory_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
    }
    print(
        f"SDPA backend override requested={disable_cudnn} enabled={states}; "
        f"checkpoint_chunked_ce={checkpoint_chunked_ce}",
        flush=True,
    )
    if disable_cudnn and states["cudnn"]:
        raise RuntimeError("VLM_DISABLE_CUDNN_SDPA=1 did not disable the cuDNN SDPA backend")


if __name__ == "__main__":
    configure_sdpa_backends()

    from vlm.vlm import main_cli

    main_cli()
