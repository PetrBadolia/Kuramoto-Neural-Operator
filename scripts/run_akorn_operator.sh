#!/usr/bin/env bash
set -euo pipefail

task="${1:-all}"
config_root="configs/akorn_operator"

if [[ "${task}" == "all" ]]; then
  mapfile -t configs < <(find "${config_root}" -maxdepth 1 -type f \
    -name 'rpb_*_akorn_operator.yaml' | sort)
else
  config="${config_root}/rpb_${task}_akorn_operator.yaml"
  if [[ ! -f "${config}" ]]; then
    echo "Unknown task '${task}' or missing config: ${config}" >&2
    exit 2
  fi
  configs=("${config}")
fi

if [[ "${#configs[@]}" -eq 0 ]]; then
  echo "No AKOrN-Op configs found. Generate them first:" >&2
  echo "  python scripts/generate_akorn_operator_configs.py" >&2
  exit 2
fi

resume_flag="--resume"
case "${RPB_RESUME:-1}" in
  0|false|FALSE|no|NO) resume_flag="--no-resume" ;;
esac

"${PYTHON_BIN:-python}" examples/train_from_yaml.py "${resume_flag}" "${configs[@]}"
