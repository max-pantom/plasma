#!/bin/sh
exec "$(dirname "$0")/../../data/venv/bin/python" "$(dirname "$0")/ref_cli.py" "$@"
