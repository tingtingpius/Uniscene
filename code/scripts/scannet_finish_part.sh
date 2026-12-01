#!/usr/bin/env bash
set -euo pipefail
file=$3
[[ "$file" == *.part ]] && mv -f "$file" "${file%.part}"
