#!/usr/bin/env bash
set -euo pipefail

task="${1:-all}"
model="${2:-all}"
model="${model//-/_}"
config_root="configs/baselines/stage2"

task_pattern="${task}"
model_pattern="${model}"
[[ "${task}" == "all" ]] && task_pattern="*"
[[ "${model}" == "all" ]] && model_pattern="*"

mapfile -t configs < <(find "${config_root}" -mindepth 2 -maxdepth 2 -type f \
  -path "${config_root}/${task_pattern}/rpb_baselines_s2_*_${model_pattern}.yaml" | sort)

if [[ "${#configs[@]}" -eq 0 ]]; then
  echo "No stage-2 configs matched task=${task} model=${model}." >&2
  echo "Generate currently complete pairs with: python scripts/generate_baseline_stage2.py --allow-partial" >&2
  exit 2
fi

resume_flag="--resume"
case "${RPB_RESUME:-1}" in
  0|false|FALSE|no|NO) resume_flag="--no-resume" ;;
esac

"${PYTHON_BIN:-python}" examples/train_from_yaml.py "${resume_flag}" "${configs[@]}"
