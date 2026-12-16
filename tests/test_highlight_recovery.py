import json
from pathlib import Path

import numpy as np
import pytest

from coronahdr.highlight_recovery import centers, has_seam, mix
from coronahdr import desktop_jobs as jobs
from coronahdr.job_settings import read_settings


def test_isolated_detector_seam_and_finite_support():
    mask = np.zeros((300,300), bool)
    mask[149:152,249:252] = True
    mask[145:155,40:65] = True
    mask[149:152,149:152] = True
    assert list(centers(mask,[150,150,100])) == [(250,150)]
    base = np.ones((3,3,3))
    total = np.ones(mask[:3,:3].shape)
    existing = np.zeros_like(total)
    existing[1,0] = 1.
    use = np.zeros_like(existing,dtype=bool)
    use[1,1] = True
    assert not has_seam(base[...,0],existing,use)
    base[1,0,0] = 3
    assert has_seam(base[...,0],existing,use)
    result, share = mix(base,total,base*2,total,use)
    assert np.count_nonzero(share) == 1
    assert np.array_equal(result[~use],base[~use])
    total[1,1] = 0
    assert not mix(base,total,base*2,total,use)[1].any()


@pytest.mark.parametrize('mode,fmt,changed', [('aesthetic','tiff',True),('both','fits',True),
                                               ('both','both',True),('aesthetic','both',False)])
def test_companion_publication(mode,fmt,changed,tmp_path,monkeypatch):
    lights = tmp_path/'Lights'
    lights.mkdir()
    raw = lights/'image.NEF'
    raw.write_bytes(b'fixture')
    monkeypatch.setattr('coronahdr.folder_import.discover',lambda *args:[raw])
    path,job = jobs.create_folder_job({'light':lights},mode=mode,temporary=tmp_path,
        destination=tmp_path/'output',output_format=fmt,highlight_recovery=True)
    assert read_settings(job['settings_path'])[1]['highlight_recovery']
    job['highlight_pixels'] = int(changed)
    path.write_text(json.dumps(job))
    result = Path(job['result'])
    result.mkdir()
    (result/'report.json').write_text('{}')
    for item in (('scientific','aesthetic') if mode=='both' else ('aesthetic',)):
        folder = result/item if mode=='both' else result
        folder.mkdir(exist_ok=True)
        (folder/'report.json').write_text('{}')
        for ext in ('fits','tiff'):
            (folder/f'master.{ext}').write_bytes(b'measured')
            if item=='aesthetic' and changed:
                (folder/'highlights_sources.csv').write_bytes(b'sources')
                for stem in ('highlights','highlights_mask'):
                    (folder/f'{stem}.{ext}').write_bytes(stem.encode())
    jobs.publish_job(path)
    published = json.loads(path.read_text())
    assert jobs.is_published(published)
    names = set(published['published_files'])
    expected = {f'CoronaHDR_aesthetic_{stem}.{ext}' for stem in ('highlights','highlights_mask')
                for ext in ('fits','tiff') if changed and fmt in ('both',ext)}
    if changed:
        expected.add('CoronaHDR_aesthetic_highlights_sources.csv')
    assert {name for name in names if 'highlights' in name} == expected
    for name in names-expected:
        assert (Path(job['destination'])/name).read_bytes() == b'measured'


def test_red_transfer_holds_out_center_and_checks_visibility():
    from coronahdr.highlight_recovery import recover_red
    target = np.full((32,32,3),12.)
    donor = target/1.5
    use = np.zeros(target.shape[:2],bool)
    use[16,16] = True
    target[use,0] = 9.
    dim = donor.copy()
    dim[use,1:] *= .2
    low = donor.copy()
    low[use,0] *= .5
    rejected = [(1,donor,~use),(2,dim,~use|use),(3,low,~use|use)]
    fallback,idx,score,_ = recover_red(target,~use,use,rejected)
    assert np.array_equal(fallback,target)
    assert (idx==-1).all() and not score.any()
    result,idx,score,_ = recover_red(target,~use,use,rejected+[(0,donor,np.ones_like(use))])
    assert np.allclose(result,12)
    assert idx[16,16]==0 and score[16,16]==pytest.approx(1)
