"""Freeze checkpoint identities and export the calibration queue without loading models."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler

from .data import file_hash
from .models import atomic_json, lock, manifest_path, model_key, require_cpu_job


class RedirectAuth(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and urlparse(newurl).netloc != urlparse(req.full_url).netloc:
            redirected.remove_header('Authorization')
        return redirected


def read_remote(url, token):
    require_cpu_job()
    headers={'User-Agent':'graficos-v2-registry/1','Accept':'application/json'}
    if token: headers['Authorization']='Bearer '+token
    for attempt in range(3):
        try:
            request=Request(url, headers=headers)
            with build_opener(RedirectAuth()).open(request,timeout=25) as stream:
                raw=stream.read(4*1024*1024+1)
            if len(raw)>4*1024*1024:
                raise ValueError('HF metadata response exceeds 4 MiB')
            return raw
        except HTTPError as exc:
            if exc.code not in (429,500,502,503,504) or attempt==2: raise
            retry=exc.headers.get('Retry-After','')
            time.sleep(min(30, int(retry) if retry.isdigit() else 2**attempt))
        except (URLError,TimeoutError):
            if attempt==2: raise
            time.sleep(2**attempt)


def architecture_identity(config):
    declared = config.get('model_type')
    if isinstance(declared, str) and declared.strip():
        return declared, 'model_type'
    mapped = config.get('auto_map') or {}
    for loader in ('AutoModelForImageTextToText', 'AutoModelForVision2Seq', 'AutoModelForCausalLM', 'AutoModel'):
        class_path = mapped.get(loader)
        if isinstance(class_path, str) and class_path.rsplit('.', 1)[-1].isidentifier():
            return class_path.rsplit('.', 1)[-1], 'auto_map.' + loader
    for name in config.get('architectures') or []:
        if isinstance(name, str) and name.isidentifier():
            return name, 'architectures'
    raise ValueError('config.json lacks a model_type or identifiable model class')


def model_advice(repo,model_type,config):
    advice=[]
    if repo=='Qwen/Qwen-VL-Chat':
        adapter='legacy-qwen-vl'
        advice+=['Pinned repository code, native make_context/chatml and batch size 1.']
    else:
        adapter='transformers-image-text'
    if config.get('auto_map') or repo.startswith('lmms-lab/LLaVA-OneVision-1.5'):
        advice+=['Inspect the immutable official custom code and enable it in the calibration profile if required.']
    if 'moe' in model_type.lower() or config.get('text_config',{}).get('num_experts'):
        advice+=['MoE must fit all expert weights; validate kernels and rank memory.']
    if config.get('quantization_config'):
        advice+=['Retain official quantized format and validate target GPU kernels.']
    if 'unified' in repo.lower() or ('gemma-4-12b' in repo.lower()):
        advice+=['Validate the unified visual input path before enabling embedding reuse.']
    return adapter,advice


def read_token():
    token=os.getenv('HF_TOKEN') or os.getenv('HUGGING_FACE_HUB_TOKEN')
    if token: return token
    try:
        from huggingface_hub import get_token
        return get_token()
    except ImportError:
        return None


def resolve(root, model, previous, token, reader=read_remote):
    repo=model['repo_id']
    key=model_key(repo)
    existing=manifest_path(root,repo)
    pinned=(previous or {}).get('revision')
    if existing.exists():
        snapshot=json.loads(existing.read_text())
        existing_revision=snapshot['revision']
        if pinned and pinned!=existing_revision:
            raise ValueError(f'Existing pin disagrees with registry: {repo}')
        pinned=existing_revision
    if pinned and not re.fullmatch('[0-9a-f]{40}',pinned):
        raise ValueError(f'Invalid previously frozen SHA for {repo}')
    config_file=root/'manifests'/'configs'/key/(pinned or 'unresolved')/'config.json'
    if previous and previous['state']=='pinned':
        if not config_file.is_file() or file_hash(config_file)!=previous['config_sha256']:
            raise ValueError(f'Frozen config modified for {repo}')
        return previous
    row=dict(repo_id=repo,slug=model['slug'],family=model['family'],stage=model['stage'],
             weights_gb=model['weights_gb'],state='blocked',revision=pinned,
             checked_at=datetime.now(timezone.utc).isoformat())
    # An unsuccessful config fetch still preserves any already resolved revision.
    try:
        endpoint='https://huggingface.co/api/models/'+repo
        metadata=json.loads(reader(endpoint+('/revision/'+pinned if pinned else ''),token))
        sha=metadata.get('sha')
        if not sha or not re.fullmatch('[0-9a-f]{40}',sha) or (pinned and pinned!=sha):
            raise ValueError('Invalid commit returned by Hugging Face')
        row.update(revision=sha,gated=metadata.get('gated',False),private=metadata.get('private',False))
        raw=reader(f'https://huggingface.co/{repo}/resolve/{sha}/config.json',token)
        config=json.loads(raw)
        kind, identity_source = architecture_identity(config)
        target=root/'manifests'/'configs'/key/sha/'config.json'
        # Canonical JSON preserves official config contents, independently of whitespace.
        if target.exists() and json.loads(target.read_text())!=config:
            raise ValueError('Different config contents for the same SHA')
        atomic_json(target,config)
        adapter,notes=model_advice(repo,kind,config)
        siblings=[info.get('rfilename','') for info in metadata.get('siblings',[])]
        formats=sorted({ext for name in siblings for ext in ('safetensors','bin','gguf') if name.endswith('.'+ext)})
        row.update(state='pinned',model_type=kind,model_type_source=identity_source,architectures=config.get('architectures',[]),
                   quantization=config.get('quantization_config'),weight_formats=formats,
                   torch_dtype=config.get('dtype',config.get('torch_dtype')),transformers_version_hint=config.get('transformers_version'),
                   config_path=str(target.relative_to(root)),config_sha256=file_hash(target),official_config_sha256=sha256(raw).hexdigest(),
                   candidate_adapter=adapter,calibration_notes=notes,access_checked='model metadata and config only')
    except HTTPError as exc:
        row.update(error='http_'+str(exc.code),access_checked='no' if exc.code in (401,403) else 'incomplete')
    except (URLError,TimeoutError,json.JSONDecodeError,ValueError) as exc:
        row.update(error=type(exc).__name__+': '+str(exc)[:180],access_checked='incomplete')
    return row


def probe(root,jobs,reader=read_remote):
    catalog_path=root/'data'/'catalog.json'
    catalog=json.loads(catalog_path.read_text())
    digest=file_hash(catalog_path)
    reg=root/'manifests'/'registry.json'
    with lock(root/'manifests/locks/registry.lock'):
        state=json.loads(reg.read_text()) if reg.is_file() else dict(version=1,catalog_sha256=digest,models={})
        if state['catalog_sha256']!=digest: raise ValueError('Catalog changed after registration')
        token=read_token()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            tasks={pool.submit(resolve,root,m,state['models'].get(m['slug']),token,reader):m for m in catalog}
            for task in as_completed(tasks):
                row=task.result()
                slug=row['slug']
                if state['models'].get(slug)!=row:
                    state['models'][slug]=row
                    atomic_json(reg,state)
                print(f'{slug}: {row["state"]} {row.get("revision") or row.get("error")}',flush=True)
    return state


def build_queue(root,profile_file):
    catalog=json.loads((root/'data/catalog.json').read_text())
    reg=json.loads((root/'manifests/registry.json').read_text())
    if reg['catalog_sha256']!=file_hash(root/'data/catalog.json'): raise ValueError('Registry belongs to another catalog')
    profiles=json.loads(profile_file.read_text()) if profile_file else {}
    unknown=set(profiles)-{m['slug'] for m in catalog}
    if unknown: raise ValueError(f'Unknown profile slugs: {sorted(unknown)}')
    result=[]
    val_opts={'python','fetch-python','data-python','partition','qos','node','gpus','cpus','mem','time',
              'cpu-partition','fetch-partition','fetch-time','benchmark-batches','repeats','dtype','attention',
              'max-batch-tokens','max-new-tokens','reserve-gib','quota-free-gib','campaign'}
    bool_opts={'trust-remote-code','retain-weights'}
    for m in sorted(catalog,key=lambda r:(r['stage'],r['weights_gb'],r['slug'])):
        slug=m['slug']
        pin=reg['models'].get(slug,{})
        profile=profiles.get(slug)
        item=dict(slug=slug,stage=m['stage'],repo_id=m['repo_id'],revision=pin.get('revision'),weights_gb=m['weights_gb'])
        if pin.get('state')!='pinned':
            item.update(state='blocked',reason=pin.get('error') or 'checkpoint metadata pending')
        elif not profile or not profile.get('approved'):
            item.update(state='blocked',reason=(profile or {}).get('reason') or 'resource/environment profile pending')
        else:
            if not profile.get('python') or not profile.get('node') or not profile.get('gpus'):
                raise ValueError(f'Approved profile {slug} is missing python, node or gpus')
            argv=[profile.get('controller_python','python3'),'-m','v2.scheduler','pipeline','--root',str(root),
                  '--repo-id',m['repo_id'],'--revision',pin['revision']]
            for flag,value in profile.items():
                if flag in ('approved','reason','controller_python'): continue
                if flag in bool_opts and isinstance(value,bool):
                    if value: argv.append('--'+flag)
                elif flag in val_opts and isinstance(value,(str,int,float)) and not isinstance(value,bool):
                    argv.extend(['--'+flag,str(value)])
                else: raise ValueError(f'Invalid profile field {slug}/{flag}')
            item.update(state='ready_for_calibration',argv=argv)
        result.append(item)
    atomic_json(root/'manifests/calibration-queue.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('probe');a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--jobs',type=int,default=4)
    b=sub.add_parser('queue');b.add_argument('--root',type=Path,default=Path.cwd());b.add_argument('--profiles',type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    if args.action=='probe':
        if not 1<=args.jobs<=12:p.error('--jobs must be between 1 and 12')
        result=probe(root,args.jobs)
        n=sum(v['state']=='pinned' for v in result['models'].values())
        print(f'{n}/{len(result["models"])} checkpoints pinned')
        return 0 if n==len(result['models']) else 2
    result=build_queue(root,args.profiles)
    print(f'{sum(r["state"]=="ready_for_calibration" for r in result)}/{len(result)} profiles ready')
    return 0


if __name__=='__main__':
    sys.exit(main())
