#!/usr/bin/env python3
"""After an Alexandria run finishes: copy outputs and extract metrics."""
import os, sys, json, subprocess
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: scripts/copy_and_metrics.py <run_tag>")
        sys.exit(1)
    tag = sys.argv[1]
    run_dir = Path(f'runs/{tag}')
    wiki_src = Path('library/wiki')
    wiki_dst = run_dir / 'wiki'
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'Copying {wiki_src} -> {wiki_dst}')
    subprocess.run(['rsync', '-a', '--delete', str(wiki_src)+'/', str(wiki_dst)], check=True)
    # Also copy parameters? We'll rely on user to save params.txt separately.
    # Extract metrics
    out_json = run_dir / 'metrics.json'
    cmd = ['python3', 'scripts/extract_metrics.py', '--core-dir', str(wiki_dst/'hybrid_core_all'), '--topics-dir', str(wiki_dst/'topics'), '--name', tag]
    print(f'Running metrics: {" ".join(cmd)}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print('Metrics extraction failed:', result.stderr)
        sys.exit(1)
    # The script prints to stdout; the values are already shown. We could also parse and write JSON, but for now stdout is enough.

if __name__ == '__main__':
    main()
