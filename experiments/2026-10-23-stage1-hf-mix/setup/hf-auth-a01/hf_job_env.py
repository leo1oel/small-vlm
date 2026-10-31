"""Job-start HF authentication using the approved code's 1Password loader.

Only the reference template and a value-free receipt are files. The resolved token
travels through the op pipe and child environment, never argv or a token cache.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import stat
import subprocess
import sys

HEAD = 'ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce'
REFERENCE = 'op://small-vlm-runners/HF_TOKEN/password'
TEMPLATE = Path(__file__).with_name('hf-token.env')


def authenticated_environment(base, loader, template=TEMPLATE):
    env = dict(base)
    old_template = env.get('VLM_OP_ENV_FILE')
    # Never retain an inherited/legacy HF value or fall back to a cached token.
    for key in ('HF_TOKEN', 'HF_TOKEN_PATH', 'OP_SERVICE_ACCOUNT_TOKEN'):
        env.pop(key, None)
    env['VLM_OP_ENV_FILE'] = str(template)
    loaded = loader(['HF_TOKEN'], environ=env)
    value = env.get('HF_TOKEN', '')
    if loaded != ['HF_TOKEN'] or not value or any(c.isspace() for c in value):
        raise RuntimeError('HF_TOKEN was not freshly resolved from 1Password')
    # Training launchers still need the approved full template for W&B/Azure.
    if old_template is None:
        env.pop('VLM_OP_ENV_FILE', None)
    else:
        env['VLM_OP_ENV_FILE'] = old_template
    env.update(HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0', CAMPAIGN_HUB_ONLINE='1')
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--loader-sha256', required=True)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('child command required')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip() != HEAD:
        raise RuntimeError('approved checkout identity changed')
    if subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('approved checkout is dirty')
    source = args.repo / 'devtools/op_secrets.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != args.loader_sha256:
        raise RuntimeError('approved loader changed')
    references = [line.strip() for line in TEMPLATE.read_text().splitlines() if line.strip() and not line.startswith('#')]
    if references != ['HF_TOKEN=' + REFERENCE]:
        raise RuntimeError('unexpected secret reference')
    token_file = Path(os.environ['VLM_OP_TOKEN_FILE'])
    token_stat = token_file.stat()
    if not stat.S_ISREG(token_stat.st_mode) or stat.S_IMODE(token_stat.st_mode) != 0o600:
        raise RuntimeError('runner service-account file must have mode 600')
    if args.receipt.exists():
        raise FileExistsError('job authentication already consumed')
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('approved_op_secrets', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = authenticated_environment(os.environ, module.load_secrets)
    if any(env['HF_TOKEN'] in arg for arg in command):
        raise RuntimeError('secret must not appear in child argv')
    with args.receipt.open('x') as f:
        json.dump({'status': 'resolved', 'provider': '1Password', 'variable': 'HF_TOKEN', 'reference': REFERENCE,
                   'approved_head': HEAD, 'loader_sha256': args.loader_sha256,
                   'transport': 'pipe to environment only', 'compute_hub_access_verified': False}, f, indent=2)
        f.write('\n')
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Do not include exception messages, op stderr or environment values.
        print(json.dumps({'status': 'failed', 'phase': 'hf-job-auth', 'error_class': type(error).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
