#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
instance="${AIMC_INSTANCE:-0}"
version="${AIMC_MINECRAFT_VERSION:-1.21.11}"
case "$version" in
  1.21.11) java_major=21 ;;
  1.20.4) java_major=17 ;;
  *) printf 'Unsupported Minecraft version: %s\n' "$version" >&2; exit 1 ;;
esac
export JAVA_HOME="$AIMC_ROOT/.runtime/java$java_major"
suffix=""
if [[ "$instance" != "0" ]]; then suffix="-$instance"; fi
server_dir="$AIMC_ROOT/servers/aimc-$version$suffix"
if [[ ! -x "$JAVA_HOME/bin/java" ]]; then
  printf 'The isolated Java %s runtime has not been installed.\n' "$java_major" >&2
  exit 1
fi
if ! grep -Eq '^eula=true[[:space:]]*$' "$server_dir/eula.txt"; then
  printf 'Read https://www.minecraft.net/en-us/eula and set eula=true in %s/eula.txt only if you agree.\n' "$server_dir" >&2
  exit 2
fi
cd -- "$server_dir"
exec python3 "$AIMC_ROOT/scripts/minecraft_assets.py" --root "$AIMC_ROOT" --server "$server_dir" --version "$version"
