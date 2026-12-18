import os

from coronahdr.performance import detector_workers


def test_detector_workers_obey_memory_cpu_and_work_limits(monkeypatch):
    import coronahdr.performance as performance
    monkeypatch.setattr(os, 'cpu_count', lambda: 10)
    if os.name == 'nt':
        from types import SimpleNamespace
        monkeypatch.setattr(performance.psutil, 'virtual_memory', lambda: SimpleNamespace(total=24*1024**3))
    else:
        monkeypatch.setattr(os, 'sysconf', lambda key: {'SC_PHYS_PAGES': 24*1024**3//4096, 'SC_PAGE_SIZE': 4096}[key])
    monkeypatch.setattr(performance, 'available_memory', lambda: 16*1024**3)
    assert detector_workers((3728, 5600), 26) == 2
    assert detector_workers((5000, 7300), 63) == 1
    assert detector_workers((96, 96), 1) == 1
    monkeypatch.setattr(performance, 'available_memory', lambda: 1024**3)
    assert detector_workers((3728, 5600), 26) == 1
    monkeypatch.setattr(os, 'cpu_count', lambda: 1)
    assert detector_workers((96, 96), 20) == 1
    def unavailable(*args):
        raise ValueError("memory unavailable")
    if os.name == 'nt':
        monkeypatch.setattr(performance.psutil, 'virtual_memory', unavailable)
    else:
        monkeypatch.setattr(os, 'sysconf', unavailable)
    assert detector_workers((96, 96), 20) == 1


def test_integration_rows_respect_memory_and_user_limit(monkeypatch):
    from coronahdr import performance
    for available, expected in [(None, 64), (64*1024**2, 32), (32*1024**3, 96)]:
        monkeypatch.setattr(performance, 'available_memory', lambda: available)
        assert performance.integration_rows(6000, 96) == expected
        assert performance.integration_rows(6000, 32) == 32


def test_stage_reports_even_when_work_fails(capsys):
    import pytest
    from coronahdr.performance import stage
    with pytest.raises(ValueError):
        with stage('test'):
            raise ValueError('failure')
    output = capsys.readouterr().out
    assert 'PERFORMANCE test:' in output and 'process_peak_rss=' in output
    assert ' bytes' not in output


def test_worker_log_scales_available_memory(monkeypatch, capsys):
    from coronahdr import performance
    for size, label in [(None, 'unknown'), (0, '0 B'), (1023, '1023 B'), (1024, '1.00 KiB'),
                        (1536*1024, '1.50 MiB'), (8*1024**3, '8.00 GiB'), (1024**4, '1.00 TiB')]:
        monkeypatch.setattr(performance, 'available_memory', lambda: size)
        performance.workers_for('test', 2, 1024)
        assert f'available_memory={label}' in capsys.readouterr().out


def test_preset_limits_and_low_memory_fallback(monkeypatch):
    from coronahdr import performance
    monkeypatch.setattr(os, 'cpu_count', lambda: 10)
    monkeypatch.setattr(performance, 'available_memory', lambda: 10_000)
    for mode, matching, integration, memory in [('automatic', 4, 8, 3), ('balanced', 4, 5, 2),
                                                ('maximum', 6, 8, 3), ('unknown', 4, 8, 3)]:
        monkeypatch.setenv('CORONAHDR_PERFORMANCE', mode)
        assert performance.workers_for('matching', 20, 100) == matching
        assert performance.workers_for('integration', 20, 100, cap=8) == integration
        assert performance.workers_for('test', 20, 2000) == memory
        assert performance.workers_for('light preparation', 20, 100, cap=2) == 2
    monkeypatch.setattr(performance, 'available_memory', lambda: None)
    monkeypatch.setenv('CORONAHDR_PERFORMANCE', 'maximum')
    assert performance.workers_for('matching', 20, 100) == 1


def test_registration_input_workers_scale_with_system_resources(monkeypatch):
    from coronahdr import performance
    monkeypatch.setattr(os, 'cpu_count', lambda: 24)
    task_bytes = 512 << 20
    for mode, cpu_limit, memory_limit in [('automatic', 23, 2), ('balanced', 12, 1),
                                          ('maximum', 23, 2)]:
        monkeypatch.setenv('CORONAHDR_PERFORMANCE', mode)
        monkeypatch.setattr(performance, 'available_memory', lambda: 48 << 30)
        assert performance.workers_for('registration inputs', 30, task_bytes) == cpu_limit
        assert performance.workers_for('registration inputs', 3, task_bytes) == 3
        monkeypatch.setattr(performance, 'available_memory', lambda: 2 << 30)
        assert performance.workers_for('registration inputs', 30, task_bytes) == memory_limit
        monkeypatch.setattr(performance, 'available_memory', lambda: None)
        assert performance.workers_for('registration inputs', 30, task_bytes) == 1
    monkeypatch.setattr(os, 'cpu_count', lambda: 1)
    monkeypatch.setattr(performance, 'available_memory', lambda: 48 << 30)
    assert performance.workers_for('registration inputs', 30, task_bytes) == 1
