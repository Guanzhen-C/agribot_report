#!/usr/bin/env bash
set -eu
if [[ "${1:-}" != -u || "${2:-}" != -m || "${3:-}" != experiments.orbot_baseline.run ]]; then
    printf 'Use camera_entry.sh as AGRIBOT_VISION_PYTHON only with the existing OrBot runner.\n' >&2
    exit 2
fi
shift 3
trial="$(dirname "${BASH_SOURCE[0]}")/camera_trial.py"
export ROS_LOG_DIR="$(mktemp -d /tmp/orbot-camera-ros.XXXXXX)"
exec "$AGRIBOT_VISION_RUNTIME_ROOT/vision_venv/bin/python3" -u "$trial" "$@"
