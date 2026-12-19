import csv
import json
from pathlib import Path

import numpy as np
import pytest

from coronahdr.alignment_report import pose_fields, records, write_reports
from coronahdr.model import Frame
from coronahdr.reference_choice import rank_frames, choose
from coronahdr.rigid import matrix_yx


def fixture_report():
    shape = (100, 160)
    matrix = matrix_yx(shape, [7, -3], .25)
    return dict(reference=0,source_shape_yx=shape,inputs=[
        dict(path=f'/hidden/{name}',metadata=dict(exposure_s=.25)) for name in ('ref','moving','=formula','skip')],
        accepted_indices=[0,1],recovered_indices=[1],
        transformations=[dict(index=0,shift_dy_dx=[0,0]),dict(index=1,matrix_yx=matrix.tolist())],
        rotation_refinement={'1':dict(status='rotated',translation_yx=np.eye(3).tolist(),
            candidate_angle_deg=.9,coverage_rollback='restored previous pose')},
        alignment_rows=[dict(index=2,status='rejected',reason='no match'),dict(index=3,status='accepted')],
        warnings=['</script><img src=x>'])


def test_final_center_pose_and_unavailable():
    report=fixture_report()
    rows=list(records(report,report,'aesthetic'))
    assert [r['status'] for r in rows]==['reference','recovered','rejected','excluded']
    assert [rows[1][k] for k in ('x_px','y_px','angle_deg')]==pytest.approx([-3,7,.25])
    assert rows[1]['candidate_deg']==-.9 and rows[1]['reason']=='restored previous pose'
    assert rows[2]['angle_deg'] is None
    assert pose_fields(dict(shift_dy_dx=[9,2]),None)[:3]==(2,9,0)
    assert pose_fields(report['transformations'][1],None)[:2]==(None,None)


def test_offline_both_reports_survive_cleanup(tmp_path,capsys):
    destination=tmp_path/'output'
    destination.mkdir()
    root=tmp_path/'scratch'
    for mode in ('scientific','aesthetic'):
        folder=root/mode
        folder.mkdir(parents=True)
        (folder/'report.json').write_text(json.dumps(fixture_report()))
    path=root/'job.json'
    path.write_text(json.dumps(dict(destination=str(destination),result=str(root),hdr_mode='both')))
    (root/'alignment').mkdir()
    (root/'alignment'/'pair-bad.json').write_text('{}')
    write_reports(path,12)
    write_reports(path,20)
    assert 'Could not save' in capsys.readouterr().out
    root.rename(tmp_path/'moved')
    page=(destination/'CoronaHDR_alignment.html').read_text(encoding='utf8')
    assert '</script><img' not in page and '/hidden/' not in page
    assert '"seconds":12' in page and '"pairs":[]' in page
    with (destination/'CoronaHDR_alignment.csv').open(encoding='utf8') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==8 and rows[2]['filename']=="'=formula"
    assert rows[2]['angle_deg']=='' and rows[4]['mode']=='scientific'


def candidates():
    rng=np.random.default_rng(42)
    a=rng.uniform(100,300,(100,120))
    images=[]
    for i,signal in enumerate((a,np.full_like(a,150.),a)):
        meta=dict(state='linear_mono', exposure_s=2.**i, white_level=1000., low_signal=0.,
            black_level=64.,black_subtracted=True,response_group='fixed',lunar_disk=None)
        images.append(Frame(signal,meta,Path(str(i))))
    return rank_frames(images,[dict(metadata=f.metadata,path=str(f.path)) for f in images],
        dict(frames=[{}]*3,processing={},reference=1),4)


def test_ranking_and_choice(monkeypatch,tmp_path):
    rows=candidates()
    assert rows==candidates()
    assert all(0<=r['score']<=100 for r in rows)
    assert next(r for r in rows if r['automatic'])['index']==1
    assert len({r['quality']['detail'] for r in rows})>1
    monkeypatch.setenv('CORONAHDR_INTERACTIVE','1')
    monkeypatch.setenv('CORONAHDR_ALIGNMENT_DIR',str(tmp_path))
    monkeypatch.setattr('builtins.input',lambda:'0')
    assert choose(rows)==0
    monkeypatch.setattr('builtins.input',lambda:'null')
    with pytest.raises(ValueError):
        choose(rows)


def test_picker_compares_and_selects(monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication,QComboBox,QDialog,QSlider,QCheckBox,QPushButton
    from coronahdr.desktop_reference import pick_reference
    app=QApplication.instance() or QApplication([])
    rows=candidates()
    def compare(dialog):
        a,b=dialog.findChildren(QComboBox)
        assert b.currentData()==(1 if rows[0]['automatic'] else next(i for i,r in enumerate(rows) if r['automatic']))
        assert all(button.toolTip() for button in dialog.findChildren(QPushButton))
        for expanded in (False, True):
            dialog.findChild(QCheckBox).setChecked(expanded)
            for menu in (a, b):
                assert all(menu.itemData(i, Qt.ItemDataRole.ToolTipRole) for i in range(menu.count()))
        a.setCurrentIndex(2)
        dialog.findChild(QSlider).setValue(3)
        return 1
    monkeypatch.setattr(QDialog,'exec',compare)
    assert pick_reference(None,rows)==rows[2]['index']
    app.processEvents()


def test_picked_reference_survives_resume_but_can_be_changed(tmp_path, monkeypatch):
    from coronahdr.pipeline import run_manifest
    from coronahdr.synthetic import make_scene
    manifest = make_scene(tmp_path/'inputs')
    recipe = json.loads(manifest.read_text())
    recipe['processing'] = dict(mode='disk', tile_rows=35, registration_bin=1,
        canvas='union', bridges=False, geometry_photometry=False, rejection_policy='exclude',
        reference_mode='pick')
    choices = iter([1, 2])
    monkeypatch.setattr('coronahdr.reference_choice.choose',lambda rows:next(choices))
    for label, expected in [('first',1),('resumed',1),('fresh',2)]:
        manifest.write_text(json.dumps(recipe))
        report = run_manifest(manifest,tmp_path/label,prepare_only=True)
        assert report['reference']==expected
        assert report['recipe']['reference']==expected
        assert report['registration']['transformations'][str(expected)]['reference']
        assert sum(r['automatic'] for r in report['reference_ranking'])==1
        options = recipe['processing']
        options['cache_from']=str(tmp_path/label/'preparation')
        if label=='resumed':
            options['choose_again']=options['cache_from']
        monkeypatch.setattr('coronahdr.streaming.prepare_disk_inputs',lambda *args:pytest.fail('Repeated preparation'))


def test_inverse_sampling_angle_and_fallback():
    report=fixture_report()
    decision=report['rotation_refinement']['1']
    decision.update(passes=[dict(stage=1,angle_deg=-.25,selected=True)],
                    stack_pass=dict(selected=False,candidate_angle_deg=-.9))
    row=list(records(report,report,'aesthetic'))[1]
    assert row['applied_pass']==1
    assert row['passes'][0]['clockwise_deg']==pytest.approx(row['angle_deg'])
    decision['status']='translation_fallback'
    report['transformations'][1]=dict(index=1,shift_dy_dx=[1.,2.])
    row=list(records(report,report,'aesthetic'))[1]
    assert row['applied_pass'] is None and row['angle_deg']==0


def test_fresh_picker_does_not_inherit_manual_reference(tmp_path, monkeypatch):
    from coronahdr.canon import prepare_canon
    cache = tmp_path/'preparation'
    cache.mkdir()
    recipe = dict(reference=2,processing=dict(registration_roi_xywh=[0,0,320,320]))
    inputs = [dict(metadata=dict(exposure_s=t)) for t in (.001,.01,.1)]
    (cache/'report.json').write_text(json.dumps(dict(recipe=recipe,inputs=inputs,picked_reference=2)))
    def run(manifest, *args, **kwargs):
        chosen = json.loads(manifest.read_text())
        assert chosen['reference']==1
        assert chosen['processing']['automatic_reference']==1
        assert chosen['processing']['choose_again']
        return {}
    monkeypatch.setattr('coronahdr.pipeline.run_manifest',run)
    monkeypatch.setattr('coronahdr.canon.write_translation_review',lambda *args:None)
    prepare_canon({},tmp_path,tmp_path/'new',pick_reference=True,reference_cache=cache)


def test_clipped_inner_corona_reduces_usable_score(monkeypatch):
    a = np.full((224,224),250.)
    y,x = np.indices(a.shape)
    clipped = np.where(np.hypot(y-112,x-112)<46,1100.,a)
    meta = dict(state='linear_mono',exposure_s=1.,white_level=1000.,low_signal=0.,
                black_level=64.,black_subtracted=True,response_group='fixed',lunar_disk=[112,112,35])
    frames = [Frame(im,meta.copy(),Path(str(i))) for i,im in enumerate([a,clipped])]
    inputs = [dict(metadata=meta,path=str(i)) for i in range(2)]
    recipe = dict(frames=[{},{}],reference=1,processing={})
    monkeypatch.setattr('coronahdr.performance.workers_for', lambda *args, **kwargs: 1)
    serial = rank_frames(frames, inputs, recipe, 1)
    monkeypatch.setattr('coronahdr.performance.workers_for', lambda *args, **kwargs: 2)
    ranked = rank_frames(frames, inputs, recipe, 1)
    assert ranked == serial
    assert ranked[0]['index']==0
    assert ranked[1]['inner_fraction'] < .05
    assert ranked[1]['field_fraction'] > .85
    assert ranked[1]['quality']['usable'] < ranked[0]['quality']['usable']


def test_cross_exposure_agreement_penalizes_lost_bracket():
    from coronahdr.reference_choice import bracket_support
    field=np.arange(256,dtype=float)
    bad=field.copy()
    bad[:210]=np.nan
    scores=bracket_support([field,bad,field+10,field*3],[1,1,2,4])
    assert scores==[100,0,100,100]
    assert bracket_support([field,field],[1,1])==[None,None]
