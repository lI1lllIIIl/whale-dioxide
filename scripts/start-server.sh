#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
server_dir="$AIMC_ROOT/servers/aimc-1.20.4"
if [[ ! -x "$JAVA_HOME/bin/java" || ! -f "$server_dir/server.jar" ]]; then
  printf '%s\n' 'The isolated Java 17 runtime and Minecraft server have not been installed.' >&2
  exit 1
fi
if ! grep -Eq '^eula=true[[:space:]]*$' "$server_dir/eula.txt"; then
  printf '%s\n' 'Read https://www.minecraft.net/en-us/eula and set eula=true in servers/aimc-1.20.4/eula.txt only if you agree.' >&2
  exit 2
fi
cd -- "$server_dir"
exec "$JAVA_HOME/bin/java" -XX:ActiveProcessorCount=2 -Xms512M -Xmx2G -jar server.jar nogui
