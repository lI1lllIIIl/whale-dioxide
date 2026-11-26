"""Build the target loot observer for the official Minecraft 1.20.4 experiment server."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile


def agent_path(root):
    sources = sorted(Path(__file__).with_name("loot_ledger").glob("*.java"))
    signature = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    cache = root / ".runtime" / "interrupt-loot-1.20.4"
    output = cache / (signature + ".jar")
    if output.is_file():
        return output
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        build = Path(temporary)
        subprocess.run(["javac", "-source", "17", "-target", "17",
                        "--add-exports", "java.base/jdk.internal.org.objectweb.asm=ALL-UNNAMED",
                        "-d", str(build), *map(str, sources)], check=True)
        jar_path = build / "agent.jar"
        with zipfile.ZipFile(jar_path, "w", compression=zipfile.ZIP_DEFLATED) as jar:
            jar.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\nPremain-Class: aimc.loot.LootAgent\n\n")
            for file in sorted(build.rglob("*.class")):
                jar.write(file, file.relative_to(build).as_posix())
        jar_path.replace(output)
    return output


def observe_loot(command, root, server, *, receipt=None):
    agent = agent_path(root)
    if receipt is not None:
        from training.interrupt_metrics import atomic_json
        atomic_json(receipt, dict(source_sha256=agent.stem, jar_sha256=hashlib.sha256(agent.read_bytes()).hexdigest(),
                                  player_kill_stat="minecraft:killed"))
    return [command[0], "--add-exports=java.base/jdk.internal.org.objectweb.asm=ALL-UNNAMED",
            f"-javaagent:{agent}={server.resolve() / 'target-loot-ledger.json'}", *command[1:]]
