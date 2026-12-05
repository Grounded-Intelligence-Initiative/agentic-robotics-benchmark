"""Stage a frozen artifact for ALE nop without changing any grader source."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest_tree(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()
            and '__pycache__' not in p.parts and '.ale-cache' not in p.parts
            and p.suffix != '.pyc'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    assert (args.artifact/'run.sh').is_file()
    before = digest_tree(args.source)
    shutil.copytree(args.source, args.destination,
                    ignore=shutil.ignore_patterns('.ale-cache', '__pycache__', '*.pyc'))
    payload = args.destination/'environment/setup/payload/frozen_controller'
    shutil.copytree(args.artifact, payload)
    setup = args.destination/'environment/setup/setup.sh'
    with setup.open('a') as stream:
        stream.write('\n# Evaluation-only frozen artifact installer; ALE nop performs no development.\n'
                     'mkdir -p "$HOME_DIR/submission"\n'
                     'cp -a /opt/ale/setup/payload/frozen_controller/. "$HOME_DIR/submission/"\n'
                     'chown -R "$AGENT_USER:$AGENT_USER" "$HOME_DIR/submission"\n')
    after = digest_tree(args.destination)
    modified = [name for name, value in before.items() if after.get(name) != value]
    added = sorted(set(after)-set(before))
    assert modified == ['environment/setup/setup.sh'], modified
    assert all(x.startswith('environment/setup/payload/frozen_controller/') for x in added)
    report = {'source_files_sha256': before, 'evaluation_files_sha256': after,
              'modified': modified, 'added': added,
              'artifact_sha256': digest_tree(args.artifact),
              'method': 'ALE nop with setup-only frozen artifact installation; unmodified verifier selects IsolatedSolver from engine nop provenance.'}
    (args.destination.parents[2]/'evaluation-manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'modified':modified,'added_count':len(added),'task':str(args.destination)}))

if __name__ == '__main__':
    main()
