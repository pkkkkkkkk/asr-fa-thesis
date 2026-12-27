"""Reuse audited plain R1 blocks without starting another model or copying private data."""
import json
from pathlib import Path

from audit_concurrency_attribution import audit_block, load_reference_texts, verify_setup_assets
from project_config import ROOT
from run_encoder_real_profile import sha


class Controls:
    def __init__(self, source, hashes):
        self.root = Path(source).resolve()
        assert self.root.is_relative_to(ROOT/'results')
        self.meta = json.loads((self.root/'setup.json').read_text())
        report = json.loads((self.root/'audit-summary.json').read_text())
        assert report['audited'] and report['npu_variant'] == 'pooled'
        assert report['stage'] == self.meta['stage'] == 'stage2'
        assert report['total_formal_requests'] == 480
        assert self.meta['repeat_guard'] and self.meta['asr_dry']
        verify_setup_assets(self.meta)
        assert all(hashes[p] == digest for p, digest in self.meta['sha256'].items())
        self.hashes = hashes
        for p in (self.root/'setup.json', self.root/'audit-summary.json', Path(__file__)):
            hashes[str(p)] = sha(p)

    def link(self, destination, spec):
        keys = ('round', 'encoder', 'npu_variant', 'path_mode', 'fa_mode', 'fa_serial',
                'fa_lock_policy', 'concurrency', 'slots', 'sample_ids')
        assert spec['path_mode'] == 'R1' and spec['fa_lock_policy'] == 'plain'
        original, = [s for s in self.meta['blocks'] if all(s[k] == spec[k] for k in keys)]
        path = self.root/original['block_id']
        assert json.loads((path/'start.json').read_text())['block_spec'] == original
        records, ev = audit_block(path, original, self.meta, verify_assets=False,
                                  ref_texts=load_reference_texts())
        assert len(records) == 40 and ev['bridge']['ipc_clean']
        for file in path.rglob('*'):
            if file.is_file():
                self.hashes[str(file)] = sha(file)
        (destination/spec['block_id']).symlink_to(path, target_is_directory=True)
