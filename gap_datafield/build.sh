#!/bin/sh
# Build one .prg per field into bin/. Needs the Connect IQ SDK on PATH and developer_key.der.
set -e
cd "$(dirname "$0")"
for v in lap run roll grade; do
    monkeyc -d enduro3 -f $v.jungle -o bin/Gap_$v.prg -y developer_key.der -w
done
