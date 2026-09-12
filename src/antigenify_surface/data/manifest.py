"""Validate immutable corpus provenance rows before experiments."""
import datetime
import re
from urllib.parse import urlparse

FIELDS = ('structure_id','accession','chain','sequence','canonical_protein_id','sequence_cluster','structure_hash','graph_path','source_url','access_date','license_note','preparation_hash')


def validate_manifest(rows):
    if not isinstance(rows,list) or not rows:
        raise ValueError('manifest must be a nonempty list')
    seen = set()
    for row in rows:
        missing = [key for key in FIELDS if not isinstance(row.get(key),str) or not row[key].strip()]
        if missing:
            raise ValueError(f'missing/non-string manifest fields: {missing}')
        if row['structure_id'] in seen:
            raise ValueError('structure_id must be unique')
        seen.add(row['structure_id'])
        if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+',row['sequence']):
            raise ValueError('sequence must be canonical uppercase amino acids')
        for key in ('structure_hash','preparation_hash'):
            if not re.fullmatch('[0-9a-f]{64}',row[key]):
                raise ValueError(f'{key} must be SHA256')
        datetime.date.fromisoformat(row['access_date'])
        if urlparse(row['source_url']).scheme not in {'https','http'}:
            raise ValueError('source_url must be an HTTP(S) URL')
