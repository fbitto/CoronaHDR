"""Opt-in, process-local measurements. No image data or paths enter the report."""
from collections import defaultdict
from contextlib import contextmanager
import csv
from functools import wraps
import json
import os
from pathlib import Path
import sys
import threading
import time

_active = None


def _mac_usage(pid):
    # Darwin sys/resource.h, rusage_info_v2 (UUID then 18 uint64 fields).
    import ctypes as c
    libc = c.CDLL(None)
    usage = (c.c_uint64 * 20)()
    if libc.proc_pid_rusage(pid, 2, c.byref(usage)):
        raise ProcessLookupError(pid)
    return usage


def process_sample(pid):
    """Return CPU seconds and resident bytes for the desktop's stack worker."""
    if sys.platform == 'darwin':
        import ctypes as c
        usage = _mac_usage(pid)
        # Darwin reports Mach ticks. Apple silicon and Intel have different scales.
        scale = (c.c_uint32 * 2)()
        if c.CDLL(None).mach_timebase_info(c.byref(scale)) or not scale[1]:
            raise OSError('CPU timebase unavailable')
        return (usage[2]+usage[3])*scale[0]/scale[1]/1e9, usage[8]
    if os.name == 'nt':
        import psutil
        try:
            process = psutil.Process(pid)
            cpu = process.cpu_times()
            return cpu.user+cpu.system, process.memory_info().rss
        except psutil.Error as error:
            raise OSError(str(error)) from error
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return ((int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'),
            int(fields[21])*os.sysconf('SC_PAGE_SIZE'))


def _mac_counters():
    import ctypes as c
    libc = c.CDLL(None)
    usage = _mac_usage(os.getpid())
    result = dict(rss=usage[8], footprint=usage[9], read_bytes=usage[18], write_bytes=usage[19])
    for key, name, index in [('swap', b'vm.swapusage', 2),
                             ('pressure', b'kern.memorystatus_vm_pressure_level', 0)]:
        buf = (c.c_uint64 * 4)()
        length = c.c_size_t(c.sizeof(buf))
        if libc.sysctlbyname(name, c.byref(buf), c.byref(length), None, 0) == 0:
            result[key] = buf[index]
    return result


def counters():
    if sys.platform == 'darwin':
        return _mac_counters()
    if os.name == 'nt':
        import psutil
        p = psutil.Process()
        io = p.io_counters()
        return dict(rss=p.memory_info().rss, read_bytes=io.read_bytes,
                    write_bytes=io.write_bytes, swap=psutil.swap_memory().used)
    result = {}
    for file in ('status', 'io', 'meminfo'):
        path = Path('/proc/meminfo' if file == 'meminfo' else '/proc/self/'+file)
        for line in path.read_text().splitlines():
            key, _, value = line.partition(':')
            if key in ('VmRSS', 'SwapTotal', 'SwapFree', 'read_bytes', 'write_bytes'):
                result[key] = int(value.split()[0]) * (1024 if 'kB' in value else 1)
    result['rss'] = result.pop('VmRSS')
    result['swap'] = result.pop('SwapTotal') - result.pop('SwapFree')
    return result


def operation(name):
    """Measure worker thread CPU separately from process-wide stage CPU."""
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            session = _active
            if session is None:
                return fn(*args, **kwargs)
            start, cpu = time.monotonic(), time.thread_time()
            thread = threading.get_ident()
            previous = session.busy.get(thread)
            session.busy[thread] = name
            try:
                return fn(*args, **kwargs)
            finally:
                if previous is None:
                    session.busy.pop(thread, None)
                else:
                    session.busy[thread] = previous
                session.record(name, start, time.thread_time()-cpu)
        return run
    return decorate


def workers(name, count):
    if _active:
        _active.workers[name] = count


def backoff(function, count, *, recovering=False):
    name = getattr(function, '__name__', type(function).__name__)
    if _active:
        _active.worker_changes.append(dict(time_s=time.monotonic()-_active.started, task=name, limit=count))
    status = 'memory pressure recovered' if recovering else 'memory pressure'
    print(f'PERFORMANCE {status}: {name} workers={count}', flush=True)


@contextmanager
def phase(name):
    if not _active:
        yield
        return
    session = _active
    start, cpu = time.monotonic(), time.process_time()
    session.stages.append(name)
    try:
        yield
    finally:
        session.stages.pop()
        session.record(name, start, time.process_time()-cpu, stage=True)


class Profile:
    def __init__(self, directory, role, settings=None):
        self.directory = Path(directory)
        self.role = role
        self.settings = settings or {}
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.wall_start = time.time()
        self.samples, self.stages, self.delays = [], [], []
        self.workers = {}
        self.worker_changes = []
        self.busy = {}
        self.operations = defaultdict(lambda: [0, 0., 0.])
        self.timeline = []
        self.error = None
        self.thread = threading.Thread(target=self.sample_loop, daemon=True, name='performance sampler')

    def record(self, name, start, cpu, stage=False):
        elapsed = time.monotonic()-start
        with self.lock:
            if stage:
                self.timeline.append(dict(name=name, start_s=start-self.started, elapsed_s=elapsed, cpu_s=cpu))
            else:
                row = self.operations[name]
                row[0] += 1
                row[1] += elapsed
                row[2] += cpu

    def sample(self):
        from .performance import available_memory
        now = time.monotonic()-self.started
        sample = dict(time_s=now, cpu_s=time.process_time(), stage=' / '.join(self.stages),
                      threads=threading.active_count(), available=available_memory())
        sample['activities'] = self.busy.copy()
        sample['active_threads'] = len(sample['activities'])
        try:
            sample.update(counters())
        except (OSError, AttributeError, KeyError) as error:
            self.error = str(error)
        if self.role == 'job' and (not self.samples or now-self.last_scan >= 5):
            self.last_scan = now
            size = 0
            for root, _, files in os.walk(self.directory):
                for name in files:
                    try:
                        size += os.stat(os.path.join(root, name), follow_symlinks=False).st_size
                    except OSError:
                        pass
            sample['work_bytes'] = size
        if self.samples:
            prev = self.samples[-1]
            dt = now-prev['time_s']
            if dt > 0:
                for key, label in [('cpu_s', 'cores'), ('read_bytes', 'read_Bps'), ('write_bytes', 'write_Bps')]:
                    if key in sample and key in prev:
                        sample[label] = (sample[key]-prev[key])/dt
        self.samples.append(sample)

    def sample_loop(self):
        try:
            while True:
                start = time.monotonic()
                self.sample()
                if self.stop.wait(max(.01, .5-(time.monotonic()-start))):
                    break
            self.sample()
        except Exception as error:
            self.error = str(error)

    def save(self):
        rows = []
        for item in self.timeline:
            start = item['start_s']
            peak = max((s.get('rss', 0) for s in self.samples
                        if start <= s['time_s'] <= start+item['elapsed_s']), default=0)
            rows.append(dict(kind='stage', calls=1, **item, sampled_peak_rss=peak or None))
        for name, (calls, elapsed, cpu) in sorted(self.operations.items()):
            rows.append(dict(kind='operation', name=name, calls=calls, elapsed_s=elapsed, cpu_s=cpu))
        for row in rows:
            row['cores'] = row['cpu_s']/max(row['elapsed_s'], 1e-9)
        report = dict(role=self.role, pid=os.getpid(), platform=sys.platform, start_epoch=self.wall_start,
                      python=sys.version.split()[0], sample_interval_s=.5,
                      duration_s=time.monotonic()-self.started, logical_cpus=os.cpu_count(),
                      settings=self.settings, samples=self.samples, rows=rows,
                      workers=self.workers, worker_changes=self.worker_changes, sampling_error=self.error,
                      ui_p95_ms=sorted(self.delays)[int(.95*len(self.delays))] if self.delays else None)
        self.directory.mkdir(parents=True, exist_ok=True)
        data = json.dumps(report, allow_nan=False)
        (self.directory/'performance.json').write_text(data, encoding='utf-8')
        with (self.directory/'performance.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['kind','name','calls','start_s','elapsed_s','cpu_s','cores','sampled_peak_rss'])
            writer.writeheader()
            writer.writerows(rows)
        (self.directory/'performance.html').write_text(HTML.replace('__REPORT__', data.replace('<', r'\u003c')), encoding='utf-8')


@contextmanager
def profile(directory, role='job', settings=None):
    global _active
    if os.environ.get('CORONAHDR_PROFILE') != '1' or _active is not None:
        yield None
        return
    session = Profile(directory, role, settings)
    session.thread.start()
    _active = session
    try:
        yield session
    finally:
        _active = None
        session.stop.set()
        session.thread.join(timeout=5)
        try:
            if session.thread.is_alive():
                raise RuntimeError('sampler unavailable')
            session.save()
            print(f'Performance report: {session.directory/"performance.html"}', flush=True)
        except Exception as error:
            print(f'WARNING: Performance report unavailable: {error}', flush=True)


HTML = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CoronaHDR performance</title>
<style>
body{background:#12161c;color:#e5edf5;font:15px system-ui;max-width:1080px;margin:4vw auto;padding:0 20px}
h1{font-size:30px}h2{font-size:18px;margin-top:32px}p,th{color:#a7bac9}
canvas{width:100%;height:220px;background:#1a222e;border-radius:8px;cursor:crosshair}
select{font:inherit;background:#253142;color:#fff;padding:6px;border-radius:5px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #303a45}td:first-child,th:first-child{text-align:left}
output{display:block;color:#86e6e1;min-height:44px;margin:12px 0}
</style>
<h1>CoronaHDR · Performance</h1><p id="summary"></p>
<select id="metric" aria-label="Timeline metric"></select><output id="detail"></output>
<canvas id="chart" width="1600" height="340"></canvas>
<p id="pool"></p><div id="tables"></div>
<p>Stage times include nested stages. Operation CPU measures the calling thread.
Memory peaks are sampled. System swap and pressure include other applications.
Storage counters measure the process across all drives. Job size is sampled every 5 seconds.</p>
<script>
const report=__REPORT__, samples=report.samples, $=id=>document.getElementById(id);
const fmt=x=>x==null?'—':x.toFixed(2), gib=2**30;
$('summary').textContent=report.role+' · PID '+report.pid+' · '+fmt(report.duration_s)+' s · '+report.logical_cpus+' logical cores'+
 (report.ui_p95_ms==null?'':' · UI delay p95 '+fmt(report.ui_p95_ms)+' ms')+(report.sampling_error?' · '+report.sampling_error:'');
$('pool').textContent=Object.entries(report.workers).map(([k,v])=>k+' × '+v).join('   ·   ');
const metrics={cores:['CPU cores',1],rss:['Resident memory GiB',gib],footprint:['Physical footprint GiB',gib],
 available:['System available GiB',gib],swap:['System swap GiB',gib],pressure:['System pressure level',1],
 read_Bps:['Read MiB/s',2**20],write_Bps:['Write MiB/s',2**20],work_bytes:['Job folder GiB',gib],threads:['Python threads',1],
 active_threads:['Threads in measured operations',1]};
for(const [k,[label]] of Object.entries(metrics))if(samples.some(s=>s[k]!=null))$('metric').add(new Option(label,k));
const canvas=$('chart'),ctx=canvas.getContext('2d');
function plot(t){
 const k=$('metric').value;if(!k)return;
 const data=samples.filter(s=>s[k]!=null),[unit,scale]=metrics[k];
 const max=data.reduce((m,s)=>Math.max(m,s[k]),0),x=s=>s.time_s/report.duration_s*1600;
 const point=data.reduce((a,b)=>Math.abs(a.time_s-t)<Math.abs(b.time_s-t)?a:b);
 ctx.clearRect(0,0,1600,340);ctx.strokeStyle='#69dad3';ctx.lineWidth=3;ctx.beginPath();
 for(const s of data)ctx.lineTo(x(s),330-s[k]/(max||1)*310);ctx.stroke();
 ctx.strokeStyle='#ffba55';ctx.beginPath();ctx.moveTo(x(point),0);ctx.lineTo(x(point),340);ctx.stroke();
 $('detail').textContent=fmt(point.time_s)+' s · '+fmt(point[k]/scale)+' '+unit+' · peak '+fmt(max/scale)+' · '+point.stage+
  ' '+[...new Set(Object.values(point.activities))].join(' · ');
}
canvas.onpointermove=e=>plot(e.offsetX/canvas.clientWidth*report.duration_s);$('metric').onchange=()=>plot(0);plot(0);
for(const kind of ['stage','operation']){
 const rows=report.rows.filter(r=>r.kind===kind).sort((a,b)=>b.elapsed_s-a.elapsed_s);
 if(!rows.length)continue;
 const heading=document.createElement('h2'),table=document.createElement('table');
 heading.textContent=kind==='stage'?'Stages · inclusive time':'Operations · summed across threads';
 $('tables').append(heading,table);
 table.innerHTML='<tr><th>Name</th><th>Calls</th><th>Wall s</th><th>CPU s</th><th>CPU / wall</th><th>Peak RSS GiB</th></tr>';
 for(const r of rows){
 const tr=table.insertRow();for(const v of [r.name,r.calls,fmt(r.elapsed_s),fmt(r.cpu_s),fmt(r.cores),r.sampled_peak_rss?fmt(r.sampled_peak_rss/gib):'—'])tr.insertCell().textContent=v;
 tr.cells[2].style.background='linear-gradient(to right,#284857 '+(100*r.elapsed_s/(rows[0].elapsed_s||1))+'%,transparent 0)';
 }}
</script>"""
