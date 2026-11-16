#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Run a yolo-burn command under the Khronos Vulkan validation layer (core + synchronization validation)
# and summarise the messages. Usage: scripts/vk_validate.sh target/release/yolo-burn val --weights ... --data ...
set -euo pipefail
log=$(mktemp)
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_VALIDATE_BEST_PRACTICES=0
"$@" >"$log" 2>&1 || echo "command exited non-zero"
echo "validation errors:   $(grep -c '^Validation Error' "$log" || true)"
echo "validation warnings: $(grep -c '^Validation Warning' "$log" || true)"
grep -h -A3 '^Validation \(Error\|Warning\)' "$log" | grep -o 'MessageID = 0x[0-9a-f]*' | sort | uniq -c | sort -rn | head -10 || true
grep -h '^Validation Error' -A4 "$log" | head -40 || true
echo "full log: $log"
