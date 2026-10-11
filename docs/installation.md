# Installing uv and Python

This project is set up to use [**uv**](https://docs.astral.sh/uv/), the new package
manager for Python. `uv` replaces traditional use of `pyenv`, `pipx`, `poetry`, `pip`,
etc. This is a quick cheat sheet on that:

On macOS or Linux, if you don't have `uv` installed, a quick way to install it:

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For macOS, you prefer [brew](https://brew.sh/) you can install or upgrade uv with:

```shell
brew update
brew install uv
```

See [uv's docs](https://docs.astral.sh/uv/getting-started/installation/) for more
installation methods and platforms.

Now you can use uv to install a current Python environment:

```shell
uv python install 3.13 # Or pick another version.
```

## GPU launches need a CUDA toolkit (nvcc) on PATH

A bare compute node often has the CUDA driver/runtime but no CUDA *toolkit*, and a
GPU launch then crashes at Trainer init with `FileNotFoundError: .../nvcc` — **even
when `trainer.deepspeed=null`**.
The cause is that `accelerate` imports `deepspeed` whenever it is installed
(independent of any `deepspeed=null` config), and deepspeed's import-time op-compat
check shells out to `nvcc`, so a missing toolkit fails the whole `Trainer.__init__`.
Put a toolkit on PATH before launching; on Tillicum the launchers run
`module load gcc/13.4.0 cuda/13.0.0` (CUDA is only visible after the gcc module).
A minor toolkit-vs-torch version mismatch is fine here: no deepspeed ops are built
when `deepspeed=null`, so the check only needs *an* nvcc to be present.

## Known venv patches (re-apply after reinstalling these packages)

- `antlr4-python3-runtime==4.9.3` (pinned by omegaconf 2.3) is not Python 3.13
    compatible out of the box. After any reinstall, re-apply:

    ```bash
    grep -rl "typing.io" .venv/lib/python3.13/site-packages/antlr4/ \
      | xargs sed -i 's/from typing.io import/from typing import/'
    ```

- `lpips`, which the generation arm's perceptual loss needs, is the opt-in `gen` dependency group (`uv sync --group gen`).
    The perceptual loss also loads DINOv2 through torch.hub, so an offline node needs it cached under a pinned `TORCH_HOME` first; `load_model` builds both nets and fails there when either is missing.

- `lmms-eval` (S2 benchmark eval harness) is the opt-in `eval` dependency group,
    installed editable from a `v0.7.2` source clone so the extensionless
    `_default_template_yaml` task files that a wheel drops are present.
    Setup, the `uv sync --no-group dev --group eval` command and the rationale are in
    [evaluation-harnesses.md](evaluation-harnesses.md) and the `eval` group comments in
    `pyproject.toml`.
    Because the committed `uv.lock` pins that clone as an editable path source, a
    non-frozen `uv sync` re-validates it and fails ("Distribution not found")
    anywhere the clone is absent — even for the base env, since uv checks every
    lock source regardless of group.
    So off-cluster, or before you clone lmms-eval, install the base env strictly
    from the lock with `uv sync --frozen` (or export `UV_FROZEN=1`, as CI does).
