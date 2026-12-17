import csv
import json
import time

import pytest

from coronahdr import performance, profiling


def test_profile_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv('CORONAHDR_PROFILE', raising=False)
    with profiling.profile(tmp_path) as session:
        assert session is None
    assert not list(tmp_path.iterdir())


def test_nested_stage_and_worker_metrics_survive_failure(tmp_path, monkeypatch):
    monkeypatch.setenv('CORONAHDR_PROFILE', '1')
    monkeypatch.setattr(profiling, 'counters', lambda: dict(rss=1234, read_bytes=4096, write_bytes=0))
    monkeypatch.setattr(performance, 'available_memory', lambda: 1024**3)

    @profiling.operation('square')
    def task(n):
        return n*n

    with pytest.raises(ValueError, match='interrupted'):
        with profiling.profile(tmp_path) as session:
            with performance.stage('parent'):
                with performance.stage('child</script>'):
                    profiling.workers('square', 2)
                    assert list(performance.ordered_map(task, range(4), 2)) == [0, 1, 4, 9]
                    session.sample()
                    raise ValueError('interrupted')
    assert profiling._active is None
    report = json.loads((tmp_path/'performance.json').read_text())
    assert report['workers'] == {'square': 2}
    assert report['sampling_error'] is None
    assert len(report['samples']) >= 2
    with (tmp_path/'performance.csv').open() as stream:
        rows = {r['name']: r for r in csv.DictReader(stream)}
    assert rows['square']['calls'] == '4'
    assert rows['parent']['sampled_peak_rss'] == '1234'
    assert 'child</script>' not in (tmp_path/'performance.html').read_text()


def test_resource_backoff_preserves_order(monkeypatch):
    from threading import get_ident
    monkeypatch.setattr(performance, '_pressure', lambda: (True, 0))

    def item(i):
        time.sleep(.002)
        return i, get_ident()

    results = list(performance.ordered_map(item, range(10), 4))
    assert len(set(t for _, t in results)) == 1
    assert [i for i, _ in results] == list(range(10))


def test_reporting_error_does_not_change_job_result(monkeypatch, tmp_path):
    monkeypatch.setenv('CORONAHDR_PROFILE', '1')
    target = tmp_path/'file'
    target.write_text('keep')
    with profiling.profile(target):
        pass
    assert target.read_text() == 'keep'
