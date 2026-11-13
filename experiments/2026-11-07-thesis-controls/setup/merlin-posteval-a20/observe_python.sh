# Only wraps Python exception reporting; interpreter and scientific arguments stay fixed.
python() { "$VLM_OBSERVER_REAL_PYTHON" -u "$VLM_OBSERVER_SCRIPT" "$@"; }
export -f python
