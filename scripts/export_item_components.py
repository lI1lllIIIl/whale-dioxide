"""Regenerate native item component defaults using an installed vanilla server JAR.

Data generation bootstraps registries only; it never starts a game server/world.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def export(installation, output):
    installation = Path(installation).resolve()
    metadata=json.loads((installation/'installation.json').read_text())
    if metadata.get('minecraft_version') != '1.21.11': raise ValueError('Use the pinned 1.21.11 installation')
    jars = sorted(p for p in installation.rglob('*.jar') if p.name != 'server.jar')
    if not jars: raise ValueError('Use an existing expanded vanilla 1.21.11 installation')
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run(['java','-cp',':'.join(str(p) for p in jars),'net.minecraft.data.Main',
            '--reports','--output',temporary],check=True,timeout=60)
        reports=Path(temporary)/'reports'
        items=json.loads((reports/'items.json').read_text())
        registry=json.loads((reports/'registries.json').read_text())
        templates, indices, by_item = [], {}, {}
        for name,entry in items.items():
            key=json.dumps(entry['components'],sort_keys=True,separators=(',',':'))
            if key not in indices: indices[key]=len(templates); templates.append(entry['components'])
            by_item[name]=indices[key]
        result=dict(minecraft_version='1.21.11',source='vanilla net.minecraft.data.Main --reports',
            server_sha256=hashlib.sha256((installation/'server.jar').read_bytes()).hexdigest(),
            component_types=sorted(registry['minecraft:data_component_type']['entries']),items=by_item,templates=templates)
        Path(output).write_text(json.dumps(result,separators=(',',':'),ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('installation');p.add_argument('output')
    a=p.parse_args();export(a.installation,a.output)
