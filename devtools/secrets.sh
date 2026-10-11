# shellcheck shell=bash
# Sourced through devtools/cluster_env.sh, so every launcher can load its API keys
# (docs/running-experiments.md#secrets).
#
# vlm_load_secrets [REQUIRED_VAR...]
#   Exports the runner's secrets (WANDB_API_KEY, the Azure judge keys, AZURE_SAS_TOKEN, ...).
#   With a Bitwarden Secrets Manager access token ($BWS_ACCESS_TOKEN, else the file
#   $VLM_BWS_TOKEN_FILE, default ~/.config/bws/token) and the `bws` CLI, it reads the
#   secrets of project $VLM_BWS_PROJECT_ID (set by the cluster profile) and exports each
#   one the environment leaves unset, so a value exported before `sbatch` still wins.
#   Without Bitwarden, or when `bws` fails, it falls back to sourcing $VLM_ENV_FILE
#   (default $REPO/.env), the behavior before Bitwarden. It fails (status 1) only when
#   a REQUIRED_VAR is still empty afterwards.
#
#   Values only ever pass through a pipe into this shell's environment: the token goes
#   to `bws` in its environment, never on a command line, and nothing is written to disk
#   or printed; messages name keys, never values.

vlm_bws_bin() {
  if [[ -n "${VLM_BWS:-}" ]]; then
    command -v "$VLM_BWS" 2>/dev/null
  elif command -v bws &>/dev/null; then
    command -v bws
  elif [[ -x "$HOME/.local/bin/bws" ]]; then
    echo "$HOME/.local/bin/bws"
  else
    return 1
  fi
}

# Exports the KEY="value" lines of `bws secret list --output env` read from stdin,
# skipping keys the environment already sets, and counts them in _VLM_SECRETS_EXPORTED.
# It must run in the calling shell, so it reads a process substitution, never a pipe or
# $(...); a here-string could spill the values to a temporary file.
_vlm_export_bws_env() {
  local line key value
  _VLM_SECRETS_EXPORTED=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=\"(.*)\"$ ]] || continue
    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    if [[ -z "${!key:-}" ]]; then
      export "$key=$value"
      _VLM_SECRETS_EXPORTED=$((_VLM_SECRETS_EXPORTED + 1))
    fi
  done
}

# Loads the profile's Bitwarden project into the environment; status 1 when unavailable.
_vlm_load_bws() {
  local bin token token_file listing
  [[ -n "${VLM_BWS_PROJECT_ID:-}" ]] || return 1
  bin="$(vlm_bws_bin)" || return 1
  token="${BWS_ACCESS_TOKEN:-}"
  token_file="${VLM_BWS_TOKEN_FILE:-$HOME/.config/bws/token}"
  if [[ -z "$token" && -r "$token_file" ]]; then
    token="$(<"$token_file")"
  fi
  [[ -n "$token" ]] || return 1
  # The token reaches bws through its environment only, and is not exported to the job.
  if ! listing="$(BWS_ACCESS_TOKEN="$token" "$bin" secret list "$VLM_BWS_PROJECT_ID" --output env --color no)"; then
    echo "vlm_load_secrets: bws could not read project $VLM_BWS_PROJECT_ID; falling back to .env" >&2
    return 1
  fi
  _vlm_export_bws_env < <(printf '%s\n' "$listing")
  echo "vlm_load_secrets: exported $_VLM_SECRETS_EXPORTED secrets from Bitwarden project $VLM_BWS_PROJECT_ID" >&2
}

vlm_load_secrets() {
  local env_file="${VLM_ENV_FILE:-${REPO:-.}/.env}" name missing=()
  # A second call (vlm_wandb_env after the launcher's own) only checks REQUIRED_VAR.
  if [[ -z "${_VLM_SECRETS_LOADED:-}" ]] && _vlm_load_bws; then
    _VLM_SECRETS_LOADED=bitwarden
  elif [[ -z "${_VLM_SECRETS_LOADED:-}" && -f "$env_file" ]]; then
    local allexport=0
    [[ $- == *a* ]] && allexport=1
    set -a
    # shellcheck source=/dev/null
    source "$env_file" >/dev/null 2>&1
    ((allexport)) || set +a
    _VLM_SECRETS_LOADED="$env_file"
    echo "vlm_load_secrets: loaded $env_file" >&2
  elif [[ -z "${_VLM_SECRETS_LOADED:-}" ]] && (($#)); then
    echo "vlm_load_secrets: no Bitwarden token (\$BWS_ACCESS_TOKEN or ~/.config/bws/token) and no $env_file" >&2
  fi
  for name in "$@"; do
    [[ -n "${!name:-}" ]] || missing+=("$name")
  done
  if ((${#missing[@]})); then
    echo "vlm_load_secrets: missing ${missing[*]}; see docs/running-experiments.md#secrets" >&2
    return 1
  fi
}
