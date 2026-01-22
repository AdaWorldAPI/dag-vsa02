#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# DAG-VSA Entrypoint - Hydrates from GitHub backup if empty, then starts server
# ═══════════════════════════════════════════════════════════════════════════════

set -e

echo "=== DAG-VSA02 Starting ==="
echo "LANCE_DB_PATH: ${LANCE_DB_PATH:-/data/lancedb}"

# Check if LanceDB needs hydration
if [ -z "$(ls -A /data/lancedb 2>/dev/null)" ]; then
    echo "LanceDB is empty, will hydrate after server starts..."
    export HYDRATE_ON_START=1
else
    echo "LanceDB has data, skipping hydration"
    export HYDRATE_ON_START=0
fi

# Start the server (hydration happens via /backup/hydrate endpoint after init)
exec python main.py
