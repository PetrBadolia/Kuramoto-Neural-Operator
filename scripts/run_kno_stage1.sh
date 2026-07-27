#!/usr/bin/env bash
set -euo pipefail

task="${1:-all}"
config_root="configs/kno/stage1"

if [[ "${task}" == "all" ]]; then
  pattern="${config_root}/rpb_kno_s1_*.yaml"
else
  pattern="${config_root}/rpb_kno_s1_${task}.yaml"
fi

mapfile -t configs < <(compgen -G "${pattern}" | sort || true)
if [[ "${#configs[@]}" -eq 0 ]]; then
  echo "No KNO stage-1 configs matched task=${task}." >&2
  echo "Run: python scripts/generate_kno_stage1.py" >&2
  exit 2
fi

resume_flag="--resume"
case "${RPB_RESUME:-1}" in
  0|false|FALSE|no|NO) resume_flag="--no-resume" ;;
esac

"${PYTHON_BIN:-python}" examples/train_from_yaml.py "${resume_flag}" "${configs[@]}"
