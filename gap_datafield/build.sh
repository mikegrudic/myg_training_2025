#!/bin/sh
# Build one .prg per field into bin/. Needs developer_key.der, and the Connect IQ SDK: monkeyc on PATH, or else the
# SDK selected in the SDK Manager.
set -e
cd "$(dirname "$0")"
if ! command -v monkeyc >/dev/null 2>&1; then
    cfg="$HOME/Library/Application Support/Garmin/ConnectIQ/current-sdk.cfg"
    [ -f "$cfg" ] || { echo "monkeyc not found: put the SDK's bin on PATH, or pick an SDK in the SDK Manager" >&2; exit 1; }
    PATH="$(cat "$cfg")bin:$PATH"
fi
for v in lap run roll grade vam; do
    monkeyc -d enduro3 -f $v.jungle -o bin/Gap_$v.prg -y developer_key.der -w
done
