"""Restore original local research inputs into gitignored paths; never download.

This is for the author/local full audit, not a raw-data redistribution workflow.
Copies only data/ and experiments/ from the local backup. Refuses any conflicting
existing destination and verifies the backup manifest before copying.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    a = p.parse_args()
    src = a.source.resolve()
    manifest = json.loads((src/'original_files.json').read_text('utf8'))
    work = []
    for row in manifest:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in ('data','experiments'):
            raise ValueError('Invalid manifest path')
        source, target = src/rel, ROOT/rel
        if source.is_symlink() or not source.resolve().is_relative_to(src):
            raise ValueError('Invalid source location')
        if digest(source) != row['sha256']:
            raise ValueError(f'Backup content changed: {rel}')
        if target.exists() and digest(target) != row['sha256']:
            raise ValueError(f'Refusing to overwrite different content: {rel}')
        if not target.exists():
            work.append((source,target))
    for source,target in work:
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    print(f'Restored {len(work)} original local files; they must remain gitignored. No network access.')


if __name__ == '__main__':
    main()
