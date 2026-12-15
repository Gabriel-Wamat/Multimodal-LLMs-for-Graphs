"""Admit Apuana GPU experiments only when hardware can be allocated immediately."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from uuid import uuid4

from .models import atomic_json, lock, manifest_path, read


UNAVAILABLE = 75
INCOMPATIBLE = 78
CUDA_ACCESS_COOLDOWN_S = 180
GPU_STAGES = {'smoke','bench','calibrate','model','production','scaling','visual-cache'}


def query(*cmd):
    return subprocess.check_output(cmd,text=True,timeout=12).strip()


def fields(line):
    return {w.split('=',1)[0]:w.split('=',1)[1] for w in line.split() if '=' in w}


def allocation_record(job):
    # A query by the numeric ID of Slurm's array placeholder returns every task.
    # Worker shard indices may also set SLURM_ARRAY_TASK_ID outside a native array.
    array = os.environ.get("SLURM_ARRAY_JOB_ID", "")
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    key = job
    if array:
        if not array.isdigit() or not task.isdigit():
            raise RuntimeError("Invalid Slurm array allocation identity")
        key = f"{array}_{task}"
    # Slurm 22.05 preserves literal newlines inside Command even with -o.
    rows = [fields(line) for line in query("scontrol", "show", "job", key, "-o").splitlines()
            if line.startswith("JobId=")]
    records = [r for r in rows if r.get("JobId")==job and
               (not array or (r.get("ArrayJobId")==array and r.get("ArrayTaskId")==task))]
    if len(records)!=1:
        raise RuntimeError("Slurm did not return the running task's own allocation record")
    return records[0]


def gres_count(text):
    hit=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',text)
    return int(hit.group(1)) if hit else 0


def mem_mib(value):
    match=re.fullmatch(r'(\d+(?:\.\d+)?)([KMGT]?)(?:i?B)?',str(value),re.I)
    if not match:raise ValueError(f'Unknown memory quantity: {value}')
    return math.ceil(float(match.group(1))*{'K':1/1024,'M':1,'G':1024,'T':1024**2,'':1}[match.group(2).upper()])


class CUDAAccessError(RuntimeError):
    """A verified Slurm allocation failed during the CUDA device probe, before model loading."""
    def __init__(self, message, *, info, phase, requested, visible, available):
        super().__init__(message)
        self.details={"phase":phase,"requested_gpus":requested,"visible_gpus":visible,
                      "cuda_available":available,"allocated_gpus":gres_count(info.get("AllocTRES") or info.get("TRES",""))}


def concise(value, size=350):
    return " ".join(str(value).split())[:size]


def require_allocation(torch, *, gpu_count=None, sample_memory=False):
    node=socket.gethostname().split('.')[0]
    job=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(r'cluster-node\d+',node) or not job.isdigit():
        raise RuntimeError('A running Apuana Slurm GPU allocation is required')
    info=allocation_record(job)
    if info.get('JobState')!='RUNNING' or gres_count(info.get('AllocTRES') or info.get('TRES',''))<1:
        raise RuntimeError('Slurm did not confirm a running GPU allocation')
    member=info.get('NodeList','')
    if member!=node and node not in query('scontrol','show','hostnames',member).splitlines():
        raise RuntimeError('Process host differs from the allocated nodes')
    granted=gres_count(info.get('AllocTRES') or info.get('TRES',''))
    if gpu_count is not None and gpu_count>granted:
        raise RuntimeError('Slurm granted fewer GPUs than requested')
    count=None
    available=None
    phase='device_count'
    try:
        count=torch.cuda.device_count()
        phase='is_available'
        available=torch.cuda.is_available()
    except (OSError,RuntimeError) as exc:
        raise CUDAAccessError(concise(exc),info=info,phase=phase,requested=gpu_count,
                              visible=count,available=available) from exc
    if count>granted or (gpu_count is not None and count>gpu_count):
        raise RuntimeError('Visible CUDA device count exceeds the requested or allocated GPU count')
    if not available or count<(gpu_count or 1):
        raise CUDAAccessError('Visible CUDA devices do not match the GPU request',info=info,
                              phase='visibility',requested=gpu_count,visible=count,available=available)
    phase='device_properties'
    try:
        devices=[{'name':torch.cuda.get_device_name(i),'bytes':torch.cuda.get_device_properties(i).total_memory}
                 for i in range(count)]
        if sample_memory:
            from .topology import memory_sample
            phase='mem_get_info'
            devices=memory_sample(torch,devices)
        return devices
    except (OSError,RuntimeError) as exc:
        raise CUDAAccessError(concise(exc),info=info,phase=phase,requested=gpu_count,
                              visible=count,available=available) from exc


def smi_status():
    cmd=['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv,noheader']
    try:
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=3,errors='replace')
        return {"returncode":result.returncode,"output":concise(result.stderr+" "+result.stdout,700)}
    except (OSError,subprocess.TimeoutExpired) as exc:
        return {"returncode":None,"error":type(exc).__name__,"output":concise(exc,220)}


def access_log(root,node):
    if not re.fullmatch(r"cluster-node[0-9]+",node):raise ValueError("Invalid Apuana node")
    return root/"manifests/hardware/nodes"/node/"cuda-access.ndjson"


def access_scope(spec,count):
    return f"{count}:{spec.get('python','')}"


def recent_access_failure(root,spec,node,count,known_indices=None):
    # The login dispatcher creates a stable inode before admission. Reopening it avoids
    # negative NFS lookups when compute later publishes the first device failure.
    from .mailbox import state
    channel=access_log(root,node)
    if not channel.is_file():
        channel.parent.mkdir(parents=True,exist_ok=True)
        with channel.open("ab"):pass
    status=state(channel)
    now=time.time()
    for key in ("node",access_scope(spec,count)):
        record=status.get(key)
        if record and 0<=now-record["at"]<CUDA_ACCESS_COOLDOWN_S:
            if known_indices:
                from .gres_health import confirmed_index,event_at
                if confirmed_index(event_at(root,node,record["event"]),known_indices) is not None:
                    continue  # This exact physical failure was handled by the registered-index filter.
            return True
    return False


def record_cuda_failure(root,spec,path,torch,exc):
    from .mailbox import put
    node=socket.gethostname().split('.')[0]
    job=os.environ["SLURM_JOB_ID"]
    smi=smi_status()
    smi_text=smi["output"].lower()
    driver_failure=smi["returncode"] not in (0,None) and any(x in smi_text for x in (
        "failed to initialize nvml","couldn't communicate with the nvidia driver","driver/library version mismatch"))
    scope="node" if driver_failure else access_scope(spec,exc.details["requested_gpus"])
    stamp=time.time()
    diagnostic=dict(state="incompatible",category="cuda_access",host=node,job=job,at=stamp,
                    reason=concise(exc),error_type=type(exc.__cause__ or exc).__name__,**exc.details,
                    torch=str(getattr(torch,"__version__","unknown")),torch_cuda=str(getattr(getattr(torch,"version",None),"cuda",None)),
                    python=sys.version.split()[0],interpreter=spec.get("python"),smi=smi,cooldown_s=CUDA_ACCESS_COOLDOWN_S,
                    visibility_env={k:concise(os.environ[k],150) for k in ("SLURM_JOB_GPUS","SLURM_STEP_GPUS","CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES") if k in os.environ})
    channel=access_log(root,node)
    event=channel.parent/"cuda-access-events"/f"{job}-{uuid4().hex}.json"
    atomic_json(event,diagnostic)
    with lock(channel.with_suffix(".lock")):
        with channel.open("ab"):pass
        put(channel,scope,{"job":job,"at":stamp,"event":str(event.relative_to(root))})
    atomic_json(path.with_suffix(".start.json"),{**diagnostic,"event":str(event.relative_to(root))})
    print(f"GPU preflight on {node}, job {job}: {exc.details['phase']}: {concise(exc)}",flush=True)
    return INCOMPATIBLE


def no_offload(spec):
    if any(spec.get(k) for k in ('cpu_offload_gib','gpu_weight_gib','offload','cpu_offload','disk_offload')):
        raise ValueError('This campaign requires all model weights resident on allocated GPUs')
    if spec.get('stage') not in GPU_STAGES or int(spec.get('gpus',0))<1:
        raise ValueError('An explicit GPU stage and GPU count are required')


def duration_minutes(value):
    if str(value).upper() in ('INFINITE','UNLIMITED'):return math.inf
    day,sep,clock=str(value).partition('-')
    dd,clock=(int(day),clock) if sep else (0,day)
    parts=[int(x) for x in clock.split(':')]
    if len(parts)==1:return dd*1440 + (parts[0]*60 if sep else parts[0])
    if len(parts)==2:
        return dd*1440+(parts[0]*60+parts[1] if sep else parts[0]+parts[1]/60)
    if len(parts)==3:return dd*1440+parts[0]*60+parts[1]+parts[2]/60
    raise ValueError('Invalid Slurm duration')


def candidates(spec,nodes,parts,preference=()):
    no_offload(spec)
    requested=2 if spec['stage']=='scaling' else spec['gpus']
    ram=mem_mib(spec.get('mem','24G'))
    cpu=int(spec.get('cpus',4))
    names={p['PartitionName']:p for p in map(fields,parts.splitlines()) if 'PartitionName' in p}
    preferred=list(preference)
    available=[]
    for line in nodes.splitlines():
        n=fields(line)
        state=n.get('State','').split('+')
        node=n.get('NodeName','')
        if not re.fullmatch(r'cluster-node\d+',node) or not set(state)<={'IDLE','MIXED','CLOUD'}:
            continue
        cpus=int(n.get('CPUEfctv',n.get('CPUTot',0)))-int(n.get('CPUAlloc',0))
        mem=int(n.get('RealMemory',0))-int(n.get('AllocMem',0))
        cu=gres_count(n.get('CfgTRES',''))-gres_count(n.get('AllocTRES',''))
        if cu<requested or mem<ram or cpus<cpu:continue
        opts=[spec['partition']]+[p for p in n.get('Partitions','').split(',') if p.startswith(('short-','long-'))]
        if spec["stage"] in {"smoke","bench","calibrate","scaling"} and "debug" in n.get("Partitions","").split(","):
            opts.append("debug")
        for part in dict.fromkeys(opts):
            if part not in n.get('Partitions','').split(','):continue
            meta=names.get(part,{})
            if meta.get('State')!='UP' or duration_minutes(spec['time'])>duration_minutes(meta['MaxTime']):continue
            qos='complex' if part=='debug' or part.endswith('complex') else 'simple' if part.endswith('simple') else spec['qos']
            allowed=meta.get('AllowQos','').split(',')
            if qos not in allowed and 'ALL' not in allowed:continue
            if requested>({'simple':2,'complex':4}.get(qos,0)):continue
            available.append(dict(node=node,partition=part,qos=qos,free_gpus=cu,free_cpus=cpus,free_ram_mib=mem,
                                  gres=n.get('Gres'),state=n.get('State'),
                                  cpu_features=n.get('ActiveFeatures'),gpu_class='checked inside immediate allocation'))
    return sorted(available,key=lambda r:(r['partition']!=spec['partition'],
        preferred.index(r['node']) if r['node'] in preferred else len(preferred),-r['free_gpus'],r['node']))


def stage_ready(root,spec):
    no_offload(spec)
    stage=spec['stage']
    mp=manifest_path(root,spec['repo_id'])
    if not mp.is_file():return False,'snapshot not ready'
    model=read(mp)
    if model.get('state')!='ready' or not (root/model.get('snapshot','missing')).is_dir():
        return False,'snapshot not ready'
    if spec.get('revision') and spec['revision']!=model['revision']:raise ValueError('Snapshot revision differs')
    if not (root/'data/manifest.json').is_file():return False,'dataset not ready'
    run=root/'runs'/spec['campaign']/spec['slug']
    if (run/"hardware-restart.json").is_file():
        return False,"production scope retired after verified CUDA OOM"
    if stage=='bench':
        marker=run/'smoke/complete.json'
        if not marker.is_file():return False,'smoke incomplete'
        if not (run/'smoke/predictions.jsonl').is_file():raise ValueError('Incomplete smoke journal')
    if stage=='visual-cache':
        from .visual_cache_probe import PROFILES, previous_smoke
        p=PROFILES.get(spec['slug'])
        if not p or (spec['repo_id'],spec.get('revision'),spec['campaign'],spec['gpus'])!=(
                p['repo_id'],p['revision'],p['campaign'],1):
            raise ValueError('The vision-cache probe requires a sealed single-GPU Qwen profile')
        sample=spec.get('cache_sample','smoke')
        if sample not in ('smoke','benchmark'):
            raise ValueError('Invalid visual-cache sample')
        if sample=='benchmark':
            proof=(root/spec['cache_smoke_proof']).resolve()
            if proof.parent!=(root/'reports/visual-cache').resolve():
                raise ValueError('Smoke proof is outside the visual-cache report directory')
            if not (proof/'complete.json').is_file():
                return False,'visual-cache smoke incomplete'
            previous_smoke(proof,slug=spec['slug'])
    if stage in ('production','scaling','visual-cache') and not (run/'bench/profile.json').is_file():
        return False,'validated benchmark profile pending'
    return True,'ready'


def gpu_compatible(root,spec,devices):
    run=root/'runs'/spec['campaign']/spec['slug']
    if spec['stage'] in ('production','scaling','visual-cache') or (spec['stage']=='model' and (run/'bench/profile.json').is_file()):
        machine=read(run/'bench/profile.json')['machine']
        expected=sorted((str(name),int(size)) for name,size in machine['gpus'])
        if spec['stage']=='scaling':expected=expected*2
        observed=sorted((d['name'],int(d['bytes'])) for d in devices)
        return sorted(expected)==observed
    if spec.get('min_vram_gib') and min(d['bytes'] for d in devices)<spec['min_vram_gib']*2**30: return False
    # Resident storage floor; the runtime also needs headroom for visual activations and cache.
    from .topology import weight_bytes
    return sum(d['bytes'] for d in devices)>weight_bytes(root,spec)



def allocated(root,spec,path):
    import torch
    from .scheduler import run_gpu
    no_offload(spec)
    gpu_count=2 if spec['stage']=='scaling' else spec['gpus']
    from . import topology
    try:
        devices=require_allocation(torch,gpu_count=gpu_count,sample_memory=True)
    except CUDAAccessError as exc:
        return record_cuda_failure(root,spec,path,torch,exc)
    host=socket.gethostname().split('.')[0]
    meta=dict(host=host,job=os.environ['SLURM_JOB_ID'],gpus=devices)
    topology.observed(root,host,devices,meta['job'])
    if len(devices)==1:
        from .gres_health import record_repair
        record_repair(root,host,torch)
    proof=path.with_suffix('.start.json')
    prefix=root/'runs'/spec['campaign']/spec['slug']
    auto=spec.get('auto_hardware') and spec['stage'] in ('calibrate','model') and not (prefix/'bench/profile.json').is_file()
    if auto:
        spec={**spec,'calibration_runtime':topology.runtime(torch)}
        reason=topology.preflight(root,spec,devices)
        if reason:
            atomic_json(proof,{**meta,'state':'incompatible','reason':reason})
            return INCOMPATIBLE
    if spec['stage']=='production' and (prefix/'production-memory-pressure.json').is_file():
        pressure=read(prefix/'production-memory-pressure.json')
        free=sorted(d['free_bytes'] for d in devices)
        prior=sorted(d['free_bytes'] for d in pressure['devices'])
        if topology.resident_shape(devices)==pressure['shape'] and all(b<=a+64*2**20 for a,b in zip(prior,free)):
            atomic_json(proof,{**meta,'state':'incompatible','reason':'observed CUDA memory pressure'})
            return INCOMPATIBLE
    if not gpu_compatible(root,spec,devices):
        atomic_json(proof,{**meta,'state':'incompatible'})
        return INCOMPATIBLE
    ok,reason=stage_ready(root,spec)
    if not ok:
        atomic_json(proof,{**meta,'state':reason})
        return UNAVAILABLE
    atomic_json(proof,{**meta,'state':'running'})
    if spec['stage']=='visual-cache':
        from .visual_cache_probe import main as probe
        sample=spec.get('cache_sample','smoke')
        slug=spec['slug']
        prefix='qwen' if slug=='qwen3-5-0-8b' else slug
        out=root/'reports/visual-cache'/f'{prefix}-{sample}-{meta["job"]}'
        args=['--root',str(root),'--slug',slug,'--sample',sample,'--out',str(out)]
        if sample=='benchmark':
            args+=['--smoke-proof',str(root/spec['cache_smoke_proof'])]
        return probe(args)
    if spec['stage']=='scaling':
        from .scaling import measure
        measure(root,spec['campaign'],spec['slug'],spec.get('repeats',3),spec.get('timeout',13800),'v2.worker')
        return 0
    use_production=spec['stage'] in ('production','model')
    calibration=spec['stage'] in ('calibrate','model')
    prefix=root/'runs'/spec['campaign']/spec['slug']
    guard=root/'manifests/dispatch'/spec['campaign']/f"{spec['slug']}-calibration.lock"
    if calibration or spec['stage'] in ('smoke','bench'):
        try:
            with lock(guard,blocking=False):
                if not (spec['stage']=='model' and (prefix/'bench/profile.json').is_file()):
                    key=topology.key_for(root,spec,devices) if auto else None
                    trial={**spec,'hardware_trial':key} if key else spec
                    stages=['smoke','bench'] if calibration else [spec['stage']]
                    for stage in stages:
                        rc=run_gpu({**trial,'stage':stage},root)
                        if rc==topology.CUDA_OOM and key:
                            topology.reject(root,spec,key,devices,stage)
                            return INCOMPATIBLE
                        if rc:return rc
                    if key:topology.promote(root,spec,key)
        except BlockingIOError:return UNAVAILABLE
    if not use_production:return 0
    pressure=topology.measured_pressure(prefix,devices)
    if pressure:
        atomic_json(proof,{**meta,'state':'incompatible','reason':pressure})
        return INCOMPATIBLE
    if not gpu_compatible(root,{**spec,'stage':'production'},devices):
        return INCOMPATIBLE
    rc=process_shards(root,spec,run_gpu)
    if rc==topology.CUDA_OOM:return topology.record_production_oom(root,spec,devices)
    return rc


def process_shards(root,spec,run_gpu):
    from .data import file_hash
    from .scheduler import missing_shards
    directory=root/'runs'/spec['campaign']/spec['slug']/'production'
    guards=root/'manifests/dispatch'/spec['campaign']/spec['slug']/'shard-locks'
    missing=set(missing_shards(root,spec))
    assigned=spec.get('indices')
    selected=sorted(missing if assigned is None else missing.intersection(assigned))
    busy=False
    for idx in selected:
        if (directory.parent/'hardware-restart.json').exists():return UNAVAILABLE
        try:
            with lock(guards/f'{idx:05d}.lock',blocking=False):
                point=directory/f'{idx:05d}'
                if (point/'complete.json').is_file():
                    seal=read(point/'complete.json')
                    if (seal['sha256']!=file_hash(point/'predictions.jsonl') or
                            seal['metrics_sha256']!=file_hash(point/'metrics.json')):
                        raise ValueError(f'Previously committed shard {idx} is corrupt')
                    continue
                os.environ['SLURM_ARRAY_TASK_ID']=str(idx)
                rc=run_gpu({**spec,'stage':'production'},root)
                if rc:return rc
        except BlockingIOError:
            busy=True
    if busy and (set(missing_shards(root,spec)) & set(selected)):
        return UNAVAILABLE
    return 0


def immediate_cmd(root,spec,offer,path,tag):
    return ['srun','--immediate=1','--kill-on-bad-exit=1','--nodes=1','--ntasks=1',
            '--gres=gpu:'+str(2 if spec['stage']=='scaling' else spec['gpus']),
            '--partition='+offer['partition'],'--qos='+offer['qos'],'--nodelist='+offer['node'],
            '--cpus-per-task='+str(spec['cpus']),'--mem='+spec['mem'],'--time='+spec['time'],
            '--job-name='+tag,'--chdir='+str(root),'bash',str(root/'scripts/despacho_gpu.sh'),str(root),spec['python'],str(path)]


def cancel_pending(tag,user):
    # Only use the numeric ID of our unique invocation, with owner and pending-state predicates.
    matches=query('squeue','--noheader','--user',user,'--name',tag,'--format','%i|%j|%T')
    for line in matches.splitlines():
        jid,name,state=line.split('|')
        if jid.isdigit() and name==tag and state=='PENDING':
            subprocess.run(['scancel','--user',user,'--state=PENDING','--name',tag,jid],check=True)
            return True
    return False


def resource_shape(root,spec,offer):
    requested=2 if spec["stage"]=="scaling" else spec["gpus"]
    shape={"node":offer["node"],"partition":offer["partition"],"qos":offer["qos"],"gpus":requested,
           "cpus":spec["cpus"],"ram_mib":mem_mib(spec["mem"]),"minutes":duration_minutes(spec["time"])}
    # A change in *any* capacity counter produces a different key and an immediate fresh attempt.
    observed={key:offer.get(key) for key in ("free_gpus","free_cpus","free_ram_mib","state","gres","cpu_features")}
    key=hashlib.sha256(json.dumps(shape,sort_keys=True).encode()).hexdigest()
    directory=root/"manifests/admission-denials"
    pointer=directory/(key+".state.json")
    with lock(pointer.with_suffix(".lock")):
        previous=read(pointer) if pointer.exists() else {}
        generation=previous.get("generation",0)
        if previous.get("observed")!=observed:
            generation+=1
            atomic_json(pointer,{"generation":generation,"observed":observed})
    signature={"shape":shape,"observed":observed,"generation":generation}
    return directory/f"{key}-{generation}.json", signature


def attempt(root,spec,offer):
    path,signature=resource_shape(root,spec,offer)
    with ExitStack() as admission:
        # Serialize only the syscall/handshake of identical offers. Drop the lock as soon as
        # the job starts so a running workload never retains the submission lock.
        admission.enter_context(lock(path.with_suffix(".lock")))
        if path.exists():
            last=read(path)
            age=time.time()-last["denied_at"]
            # Apuana recalculates priority every five minutes. Recheck earlier
            # when a visible job or resource changes. A failed queue query uses
            # the shorter interval, as do non-priority refusals.
            view=spec.get("priority_view")
            delay=45
            if view and "insufficient priority" in last.get("reason",""):
                delay=300 if last.get("priority_view")==view else 0
            if 0<=age<delay:
                return UNAVAILABLE
        def denied(reason):
            atomic_json(path,{**signature,"denied_at":time.time(),"reason":reason,
                              "priority_view":spec.get("priority_view")})
        return launch_immediately(root,spec,offer,admission.close,denied)


def launch_immediately(root,spec,offer,admitted,denied):
    tag='v2-now-'+uuid4().hex[:14]
    folder=root/'manifests/dispatch'/spec['campaign']
    path=folder/(tag+'.json')
    atomic_json(path,spec)
    env={**os.environ,'SLURM_EXIT_IMMEDIATE':str(UNAVAILABLE)}
    user=query('id','-un')
    log=root/'logs'/f'{tag}.out';log.parent.mkdir(parents=True,exist_ok=True)
    print(f"{tag} {offer['node']} {offer['partition']} → {log}",flush=True)
    with log.open('x',encoding='utf-8') as stream:
        proc=subprocess.Popen(immediate_cmd(root,spec,offer,path,tag),cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if path.with_suffix('.start.json').exists():
                    admitted()
                    return proc.wait()
                if cancel_pending(tag,user):
                    code=proc.wait(timeout=15)
                    if path.with_suffix('.start.json').exists():
                        return code
                    denied("observed pending, cancelled")
                    return UNAVAILABLE
                time.sleep(.4)
            code=proc.returncode
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait(10)
                cancel_pending(tag,user)
    # Scheduler denial before a worker starts must not masquerade as a model failure.
    if code and not path.with_suffix('.start.json').exists():
        txt=log.read_text(errors='replace').lower()
        markers=('immediate execution impossible','resources temporarily unavailable','nodes are busy',
                 'requested node configuration is not available','job violates accounting/qos policy')
        for message in txt.splitlines():
            if 'srun: error:' in message and any(m in message for m in markers):
                denied(message[:400])
                return UNAVAILABLE
    return code


def dispatch_gpu(root,spec,*,dry=False):
    root=Path(root).resolve()
    no_offload(spec)
    if os.environ.get('SLURM_JOB_ID'):raise ValueError('Dispatch from the Apuana login host; nested submissions are disabled')
    if not re.fullmatch(r'slurm-client[12]',socket.gethostname().split('.')[0]):
        raise RuntimeError('Dispatch must run on an Apuana login node')
    caps=query('srun','--help')
    if '--immediate' not in caps:raise RuntimeError('Slurm immediate allocation unavailable')
    ok,reason=stage_ready(root,spec)
    if not ok:
        print(reason,flush=True);return UNAVAILABLE
    if spec.get('afterok'):
        for parent in str(spec['afterok']).split(':'):
            if not parent.isdigit():raise ValueError('Invalid dependency ID')
            try:
                record=fields(query('scontrol','show','job',parent,'-o'))
            except subprocess.CalledProcessError:
                print(f'Dependency {parent} is no longer visible; authorized completion required',flush=True)
                return UNAVAILABLE
            if record.get('JobState') in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
                raise RuntimeError(f'Dependency {parent} failed')
            if record.get('JobState')!='COMPLETED' or record.get('ExitCode')!='0:0':
                return UNAVAILABLE
    nodes=query('scontrol','show','node','-o')
    parts=query('scontrol','show','partition','-o')
    preferred=query('scontrol','show','hostnames',spec['node']).splitlines() if spec.get('node') else []
    auto=spec.get('auto_hardware') and spec['stage'] in ('calibrate','model') and not (root/'runs'/spec['campaign']/spec['slug']/'bench/profile.json').exists()
    if auto:
        from .topology import variants
        offers=variants(root,spec,nodes,parts,preferred,candidates)
    else:
        offers=candidates(spec,nodes,parts,preferred)
    from .qos_gpu import eligible as qos_eligible
    offers=qos_eligible(root,spec,offers)
    from .gres_health import evaluate as evaluate_gres_health
    blocked,known_indices=evaluate_gres_health(root,offers,nodes)
    offers=[c for c in offers if c["node"] not in blocked]
    if dry:
        print(json.dumps(offers,indent=2));return 0
    # Share a transient device failure across partitions without suppressing healthy nodes.
    healthy={}
    eligible=[]
    for offer in offers:
        count=2 if spec["stage"]=="scaling" else offer.get("requested_gpus",spec["gpus"])
        cfg={**spec,"python":spec["balanced_python"]} if auto and count>1 and spec.get("balanced_python") else spec
        key=(offer["node"],count,cfg.get("python"))
        if key not in healthy:
            healthy[key]=not recent_access_failure(root,cfg,offer["node"],count,known_indices.get(offer["node"]))
        if healthy[key]:eligible.append(offer)
    offers=eligible
    if not offers:return UNAVAILABLE
    if spec.get('campaign_gpus') and (2 if spec['stage']=='scaling' else spec['gpus'])>spec['campaign_gpus']:
        raise ValueError('GPU request exceeds campaign cap')
    if spec['stage'] in ('production','model'):
        from .scheduler import missing_shards
        missing=missing_shards(root,spec)
        if not missing:return 0
        selected=spec.get('indices') if spec.get('indices') is not None else missing
        indices=sorted(set(selected).intersection(missing))
        if not indices:return 0
    # One admission lane per model/stage prevents duplicate supervisors and repeated allocations.
    guard=root/'manifests/dispatch'/spec['campaign']/(spec['slug']+'-'+spec['stage']+'.lock')
    with ExitStack() as held:
        if spec['stage'] not in ('production','model'):
            try:
                held.enter_context(lock(guard,blocking=False))
            except BlockingIOError:
                return UNAVAILABLE
        elif spec.get('indices') is not None:
            # Reserve only disjoint lists before contacting the scheduler. The compute-side
            # lock remains authoritative if another replica is taking work dynamically.
            reserved=[]
            for idx in indices:
                try:
                    held.enter_context(lock(guard.parent/spec['slug']/'reservations'/f'{idx:05d}.lock',blocking=False))
                    reserved.append(idx)
                except BlockingIOError:continue
            if not reserved:return UNAVAILABLE
            indices=reserved
        from .models import claim, model_key
        source=root/'manifests/consumers'/model_key(spec['repo_id'])/(spec['campaign']+'.json')
        if not source.exists():claim(root,spec['repo_id'],spec['campaign'])
        if spec['stage']=='production' and len(indices)>1:
            k=min(spec.get('concurrency',1),(spec.get('campaign_gpus') or (spec.get('concurrency',1)*spec['gpus']))//spec['gpus'],len(indices),
                  sum(max(c['free_gpus']//spec['gpus'] for c in offers if c['node']==n) for n in {c['node'] for c in offers}))
            sub=[{**spec,'indices':indices[i::k]} for i in range(k)]
        else:
            sub=[{**spec,'indices':indices} if spec['stage'] in ('production','model') and spec.get('indices') is not None else spec]
        def lane(pair):
            i,s=pair
            rotated=offers[i%len(offers):]+offers[:i%len(offers)]
            neutral=(root/'manifests/fleet/neutral-offers.json').is_file()
            if neutral:
                from .offers import rank_candidates, try_after_denial
                rotated=rank_candidates(root,s,rotated)
            unsuitable=set()
            for pos,c in enumerate(rotated):
                count=c.get('requested_gpus',s['gpus'])
                shape=(c['node'],count)
                if shape in unsuitable:continue
                cfg={**s,'gpus':count}
                if auto and count>1 and s.get('balanced_python'):cfg['python']=s['balanced_python']
                if any(n==c['node'] for n,_ in unsuitable) and recent_access_failure(root,cfg,c['node'],2 if s['stage']=='scaling' else count,known_indices.get(c['node'])):
                    unsuitable.add(shape)
                    continue
                with ExitStack() as locks:
                    limit=s.get('campaign_gpus')
                    if limit:
                        slots=2 if cfg['stage']=='scaling' else count
                        held=0
                        for slot in range(limit):
                            try:
                                locks.enter_context(lock(guard.parent/f'gpu-lane-{slot}.lock',blocking=False))
                                held+=1
                                if held==slots:break
                            except BlockingIOError:
                                continue
                        if held<slots:continue
                    result=attempt(root,cfg,c)
                    if result==UNAVAILABLE and neutral:
                        remaining=[offer for offer in rotated[pos:]
                                   if (offer['node'],offer.get('requested_gpus',s['gpus'])) not in unsuitable]
                        result=try_after_denial(root,cfg,c,remaining=remaining)
                if result==INCOMPATIBLE:unsuitable.add(shape);continue
                if result==UNAVAILABLE:continue
                return result
            return UNAVAILABLE
        with ThreadPoolExecutor(max_workers=len(sub)) as pool:
            codes=list(pool.map(lane,enumerate(sub)))
        return next((rc for rc in codes if rc),0)


def supervise(root,spec,wait_seconds=0):
    if wait_seconds<0:raise ValueError('Negative deadline')
    deadline=time.monotonic()+wait_seconds
    pause=10
    while True:
        try:
            rc=dispatch_gpu(root,spec)
        except BlockingIOError:
            rc=UNAVAILABLE
        if rc!=UNAVAILABLE or time.monotonic()>=deadline:return rc
        delay=min(pause,max(0.,deadline-time.monotonic()))
        print(f'No immediate allocation. Retrying from login in {delay:.1f}s.',flush=True)
        time.sleep(delay)
        pause=min(90,pause*2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['run','candidates','allocated'])
    p.add_argument('--spec',required=True,type=Path)
    p.add_argument('--stage',choices=sorted(GPU_STAGES))
    p.add_argument('--wait-seconds',type=int,default=0,help='Retry in login process up to this deadline; 0 returns immediately')
    p.add_argument('--nodes',help='Preferred node list, other eligible nodes are considered automatically')
    a=p.parse_args()
    path=a.spec.resolve();s=read(path)
    if a.stage:s['stage']=a.stage
    if a.nodes:s['node']=a.nodes
    root=Path(s['root']).resolve()
    if a.action=='allocated':return allocated(root,s,path)
    return dispatch_gpu(root,s,dry=True) if a.action=='candidates' else supervise(root,s,a.wait_seconds)


if __name__=='__main__':sys.exit(main())
