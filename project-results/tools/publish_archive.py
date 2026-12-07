"""Push an isolated archive-only commit, using a fast-forward update on refresh."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BUNDLE = Path(__file__).resolve().parents[1]
ROOT = BUNDLE.parent
BRANCH = 'codex/corneal-imaging-results'
REF = 'refs/heads/' + BRANCH
MARKER = BUNDLE / 'local/published-commit'


def git(*args, cwd=ROOT):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def remote_head():
    refs = git('ls-remote', '--heads', 'origin', REF)
    return refs.split()[0] if refs else None


def publish(refresh, require_complete_report):
    if require_complete_report:
        status = json.loads((BUNDLE / 'data/status.json').read_text())
        report = json.loads((BUNDLE / 'report/edition.json').read_text())
        runs = status['lighting_runs']
        directions = status['demos']['direction_models']
        if (runs['scored'] != runs['planned'] or report['completed_lighting_runs'] != runs['planned']
                or directions != report['direction_checkpoints']):
            raise ValueError('Publish requires the complete scored matrix and matching report and direction gallery.')
    subprocess.run([sys.executable, str(BUNDLE / 'tools/verify_archive.py')], check=True)
    current = remote_head()
    if refresh:
        if not MARKER.is_file() or current != MARKER.read_text().strip():
            raise ValueError(f'{BRANCH} changed after the last archive was pushed. Local outputs are ready.')
        git('fetch', 'origin', REF)
        base = git('rev-parse', 'FETCH_HEAD')
        if base != current:
            raise ValueError(f'{BRANCH} changed during the fetch. Local outputs are ready.')
    else:
        if current:
            raise ValueError(f'{BRANCH} already exists. Use the recorded archive refresh path.')
        git('fetch', 'origin', 'main')
        base = git('rev-parse', 'FETCH_HEAD')
    author = git('show', '-s', '--format=%an%x00%ae', base).split('\0')
    with TemporaryDirectory(prefix='corneal-archive-publish-') as tmp:
        w = Path(tmp) / 'checkout'
        git('worktree', 'add', '--detach', str(w), base)
        try:
            dest = w / BUNDLE.name
            dest.mkdir(exist_ok=True)
            subprocess.run(['rsync', '-a', '--delete', '--exclude=/local/', '--exclude=__pycache__/',
                            str(BUNDLE) + '/', str(dest) + '/'], check=True)
            git('add', '--all', '--', BUNDLE.name, cwd=w)
            paths = git('diff', '--cached', '--name-only', cwd=w).splitlines()
            if not paths:
                print(f'{BRANCH} already matches the archive.')
                return
            if any(not p.startswith(BUNDLE.name + '/') or '/local/' in p for p in paths):
                raise ValueError('Stage contains paths outside the portable archive.')
            msg = ('Publish expanded SIGGRAPH report and final corneal imaging evaluations' if require_complete_report
                   else 'Refresh corneal imaging archive with completed evaluations' if refresh
                   else 'Archive corneal imaging experiments, figure data, and film demos')
            git('-c', f'user.name={author[0]}', '-c', f'user.email={author[1]}', 'commit', '-m', msg, cwd=w)
            commit = git('rev-parse', 'HEAD', cwd=w)
            subprocess.run(['git', 'push', 'origin', f'HEAD:{REF}'], cwd=w, check=True)
            if remote_head() != commit:
                raise RuntimeError('Remote archive commit did not verify.')
            MARKER.parent.mkdir(exist_ok=True)
            MARKER.write_text(commit + '\n')
            print(f'Verified {commit} at {BRANCH}')
        finally:
            git('worktree', 'remove', '--force', str(w))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--refresh', action='store_true')
    p.add_argument('--require-complete-report', action='store_true')
    args = p.parse_args()
    publish(args.refresh, args.require_complete_report)
