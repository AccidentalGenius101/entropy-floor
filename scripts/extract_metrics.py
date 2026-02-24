#!/usr/bin/env python3
"""Extract Alexandria experiment metrics."""
import os, json, csv, re
from pathlib import Path

def get_topic_count(topics_dir):
    files = [f for f in os.listdir(topics_dir) if f.endswith('.md') and not f.startswith('_')]
    return len(files)

def get_entity_coverage(core_dir):
    # Use entity_cluster_coverage.csv to compute: assigned = entities with promoted_clusters > 0
    coverage_csv = Path(core_dir) / 'entity_cluster_coverage.csv'
    if not coverage_csv.exists():
        return None, None, None
    with open(coverage_csv) as f:
        reader = csv.DictReader(f)
        total = 0
        assigned = 0
        for row in reader:
            total += 1
            try:
                pc = int(row.get('promoted_clusters', 0))
            except:
                pc = 0
            if pc > 0:
                assigned += 1
    if total == 0:
        return None, None, None
    return assigned, total, (assigned/total)

def get_claim_conflicts(core_dir):
    conflicts_md = Path(core_dir) / '_review_claim_conflicts.md'
    if not conflicts_md.exists():
        return None, None
    with open(conflicts_md) as f:
        lines = f.readlines()
    table_rows = [l for l in lines if l.strip().startswith('|')]
    n_conflicts = max(0, len(table_rows) - 2)
    # Also total claims from claims.json
    claims_json = Path(core_dir) / 'claims.json'
    total_claims = None
    if claims_json.exists():
        with open(claims_json) as f:
            data = json.load(f)
        total_claims = len(data) if isinstance(data, dict) else None
    return n_conflicts, total_claims

def get_topic_sizes(topics_dir):
    sizes = []
    singleton_le2_count = 0
    for fname in os.listdir(topics_dir):
        if fname.endswith('.md') and not fname.startswith('_'):
            with open(os.path.join(topics_dir, fname)) as f:
                text = f.read()
            evidence_count = text.count('\n> ')
            if evidence_count == 0:
                evidence_count = text.count('> ')
            sizes.append(evidence_count)
            if evidence_count <= 2:
                singleton_le2_count += 1
    total = len(sizes)
    if total == 0:
        return None, None, None, None, None
    avg = sum(sizes) / total
    var = sum((x-avg)**2 for x in sizes) / total
    singleton_le2_rate = singleton_le2_count / total
    # also count topics with size >=5
    large5_count = sum(1 for s in sizes if s >= 5)
    return avg, var, singleton_le2_rate, total, large5_count

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--core-dir', default='/home/crepe10o/.openclaw/workspace/library/wiki/hybrid_core_all', help='Directory containing core Alexandria outputs (entities, claims, etc.)')
    parser.add_argument('--topics-dir', default='/home/crepe10o/.openclaw/workspace/library/wiki/topics', help='Directory containing topic markdown files')
    parser.add_argument('--name', default='run', help='Label for this run (e.g., mild_floor0)')
    args = parser.parse_args()

    print(f'=== Metrics for {args.name} (core={args.core_dir}, topics={args.topics_dir}) ===')
    topic_count = get_topic_count(args.topics_dir)
    print(f'Topic count: {topic_count}')

    assigned, total, coverage = get_entity_coverage(args.core_dir)
    print(f'Entity assigned: {assigned}, total: {total}, coverage: {coverage:.3f}' if coverage is not None else 'Entity coverage: N/A')

    n_conflicts, total_claims = get_claim_conflicts(args.core_dir)
    if n_conflicts is not None:
        print(f'Claim conflicts (approx): {n_conflicts}')
        if total_claims:
            print(f'Total claims: {total_claims}')
            print(f'Conflict rate (approx): {n_conflicts/total_claims:.4f}' if total_claims else 'Conflict rate: N/A')
    else:
        print('Claim conflicts: N/A')

    avg_size, var_size, singleton_le2_rate, n_topics, large5_count = get_topic_sizes(args.topics_dir)
    if avg_size is not None:
        print(f'Avg topic size: {avg_size:.2f}, variance: {var_size:.2f}')
        print(f'Singleton rate (<=2): {singleton_le2_rate:.3f}')
        print(f'Topics with size>=5: {large5_count}')
        print(f'Topics scanned: {n_topics}')
    else:
        print('Topic size stats: N/A')

