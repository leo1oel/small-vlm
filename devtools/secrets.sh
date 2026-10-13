# shellcheck shell=bash
# Sourced through devtools/cluster_env.sh, so every launcher can load its API keys
# (docs/running-experiments.md#secrets).
#
# vlm_load_secrets [REQUIRED_VAR...]
#   Exports the runner's secrets (WANDB_API_KEY, the Azure judge keys, AZURE_SAS_TOKEN, ...).
#   With a 1Password service-account token ($OP_SERVICE_ACCOUNT_TOKEN, else the file
#   $VLM_OP_TOKEN_FILE, default ~/.config/op/runners-token), it resolves the secret
#   references in $VLM_OP_ENV_FILE (default devtools/runner-secrets.env) with
#   `op run --env-file` and exports each one the environment leaves unset, so a value
#   exported before `sbatch` still wins. With a token but no `op` CLI, or when `op` fails,
#   it fails (status 1) with the reason. Without a token it sources $VLM_ENV_FILE
#   (default $REPO/.env), for a runner whose keys were issued to it directly. It also
#   fails when a REQUIRED_VAR is still empty afterwards.
#
#   Values only ever pass through a pipe into this shell's environment: the token goes
#   to `op` in its environment, never on a command line, and nothing is written to disk
#   or printed; messages name keys, never values.

vlm_op_bin() {
  if [[ -n "${VLM_OP:-}" ]]; then
    command -v "$VLM_OP" 2>/dev/null
  elif command -v op &>/dev/null; then
    command -v op
  elif [[ -x "$HOME/.local/bin/op" ]]; then
    echo "$HOME/.local/bin/op"
  else
    return 1
  fi
}

# Exports the KEY=value lines read from stdin, skipping keys the environment already
# sets, and counts them in _VLM_SECRETS_EXPORTED. It must run in the calling shell, so it
# reads a process substitution, never a pipe or $(...); a here-string could spill the
# values to a temporary file.
_vlm_export_env_lines() {
  local line key value
  _VLM_SECRETS_EXPORTED=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    if [[ -n "$value" && -z "${!key:-}" ]]; then
      export "$key=$value"
      _VLM_SECRETS_EXPORTED=$((_VLM_SECRETS_EXPORTED + 1))
    fi
  done
}

# Loads the 1Password secrets into the environment. Status 0 when loaded, 1 when there is
# no token (the caller falls back to .env), 2 when the token is there but loading failed.
_vlm_load_op() {
  local bin token token_file template listing line printer keys=()
  token="${OP_SERVICE_ACCOUNT_TOKEN:-}"
  token_file="${VLM_OP_TOKEN_FILE:-$HOME/.config/op/runners-token}"
  if [[ -z "$token" && -r "$token_file" ]]; then
    token="$(<"$token_file")"
  fi
  [[ -n "$token" ]] || return 1
  template="${VLM_OP_ENV_FILE:-${REPO:-.}/devtools/runner-secrets.env}"
  if ! bin="$(vlm_op_bin)"; then
    echo "vlm_load_secrets: found a 1Password token but no op CLI; install it (e.g. ~/.local/bin/op) or name it with VLM_OP" >&2
    return 2
  fi
  if [[ ! -r "$template" ]]; then
    echo "vlm_load_secrets: no secret-reference template $template" >&2
    return 2
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)= ]] && keys+=("${BASH_REMATCH[1]}")
  done <"$template"
  # The token reaches op through its environment only, and is not exported to the job.
  # The child prints only the template's keys, and refuses a value that spans lines.
  # shellcheck disable=SC2016 # expanded by the child shell
  printer='nl=$1; shift; for k; do v="${!k:-}"; if [[ "$v" == *"$nl"* ]]; then echo "$k spans lines" >&2; exit 1; fi; printf "%s=%s\n" "$k" "$v"; done'
  if ! listing="$(OP_SERVICE_ACCOUNT_TOKEN="$token" "$bin" run --env-file "$template" --no-masking -- \
    bash -c "$printer" _ $'\n' "${keys[@]}")"; then
    echo "vlm_load_secrets: op could not resolve $template with the 1Password token" >&2
    return 2
  fi
  _vlm_export_env_lines < <(printf '%s\n' "$listing")
  echo "vlm_load_secrets: exported $_VLM_SECRETS_EXPORTED secrets from 1Password ($template)" >&2
}

vlm_load_secrets() {
  local env_file="${VLM_ENV_FILE:-${REPO:-.}/.env}" name missing=() status=0
  # A second call (vlm_wandb_env after the launcher's own) only checks REQUIRED_VAR.
  if [[ -z "${_VLM_SECRETS_LOADED:-}" ]]; then
    _vlm_load_op || status=$?
    if ((status == 0)); then
      _VLM_SECRETS_LOADED=1password
    elif ((status == 2)); then
      return 1
    elif [[ -f "$env_file" ]]; then
      local allexport=0
      [[ $- == *a* ]] && allexport=1
      set -a
      # shellcheck source=/dev/null
      source "$env_file" >/dev/null 2>&1
      ((allexport)) || set +a
      _VLM_SECRETS_LOADED="$env_file"
      echo "vlm_load_secrets: loaded $env_file" >&2
    elif (($#)); then
      echo "vlm_load_secrets: no 1Password token (\$OP_SERVICE_ACCOUNT_TOKEN or ${VLM_OP_TOKEN_FILE:-~/.config/op/runners-token}) and no $env_file" >&2
    fi
  fi
  for name in "$@"; do
    [[ -n "${!name:-}" ]] || missing+=("$name")
  done
  if ((${#missing[@]})); then
    echo "vlm_load_secrets: missing ${missing[*]}; see docs/running-experiments.md#secrets" >&2
    return 1
  fi
}
