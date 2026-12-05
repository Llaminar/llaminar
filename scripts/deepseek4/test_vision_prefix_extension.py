#!/usr/bin/env python3
"""Exercise the real Flash-Vision HTTP image-prefix extension on one CUDA GPU.

This explicit model-dependent test owns two sequential Release server lifetimes.
It preserves the original 318-token history and checks the 208-token device-hot
partial restore, immediate replay and distinct mirrored-image miss. It is not a
model-free preflight test and does not expose or compare vocabulary logits.
"""

import argparse
import base64
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request


STEM = 'DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS'
SHARD_HASHES = (
    '7f4beeb5ffa791afd8484c62d17d64a4ef83d23895a8925f2db62689c4bf93ed',
    'd7b9ed19644026d5dd60e141787a9405f842605b2dc187e3d373c84695eb14ba',
    '02ce180cfae154042551979160b3b9dbc3ba1d294e46a71b660be077f13aad99',
    '90f3a934a7ea99eabc06d8f43be3490340e017c18c497b49a3ec8c9d8216d08e',
)
MESSAGES = 'f6ba42978a9d3bfde2fa19eee3cae32e002fe61bff7edd9b59f885e8ec36b3f8'
ORIGINAL = '86cc3a42b8d4e725a5c48144eb6bfe3ae6f4d4845ebcb0e372fbab240a462502'
MIRROR = 'ef1163ecfcf98313bdb4532829c973436f5853b0f5cf1d628c39874859571e97'
PROJECTOR = '563674fbd018b43123d14ff537de6d9dd85daaf77ffdbdf5e43293164de447df'


def require(passed, detail):
    """Reject unsuitable evidence rather than treating an unavailable run as a pass."""
    if not passed:
        raise ValueError(detail)


def digest(path):
    """Hash the actual admitted file without retaining its contents in memory."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(root, name, value):
    """Retain the original observations using exclusive artifact names."""
    with (root / f'{name}.json').open('x') as out:
        json.dump(value, out, indent=2)
        out.write('\n')


def authenticate_fixture(messages_path, mirror_path):
    """Bind the original multimodal history and two different image content keys."""
    require(digest(messages_path) == MESSAGES and digest(mirror_path) == MIRROR, 'different image extension fixture')
    history = json.loads(messages_path.read_bytes())
    require([m['role'] for m in history] == ['user','assistant','user'], 'different follow-up history')
    data_url = history[0]['content'][0]['image_url']['url']
    prefix = 'data:image/png;base64,'
    require(data_url.startswith(prefix) and
            hashlib.sha256(base64.b64decode(data_url[len(prefix):], validate=True)).hexdigest() == ORIGINAL,
            'different original image')
    changed = copy.deepcopy(history[:1])
    changed[0]['content'][0]['image_url']['url'] = prefix + base64.b64encode(mirror_path.read_bytes()).decode('ascii')
    return history, changed


def exchange(port, route, *, payload=None, expected=200, timeout=120):
    """Perform one bounded loopback request without redirects or proxy routing."""
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(f'http://127.0.0.1:{port}{route}', payload,
                                     {'Content-Type':'application/json'} if payload else {})
    with client.open(request,timeout=timeout) as response:
        require(response.status == expected, ('unexpected HTTP status',route,response.status))
        data = response.read(2*1024*1024+1)
    require(len(data)<=2*1024*1024,('unbounded HTTP response',route))
    return json.loads(data)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never transfer the authenticated checkpoint workload to another endpoint."""
    def redirect_request(self, *args, **kwargs):
        """Decline every redirect instead of resubmitting an image request."""
        return None


@contextmanager
def server(args, tag, port):
    """Run and retire one actual server with the application's native MPI owner.

    This lifetime owns its own reserved port. TCP state can outlive a retired
    listener; a second fresh server must not depend on reusing that address.
    """
    with socket.socket() as check:
        check.bind(('127.0.0.1',port))
    logfile = args.output / f'{tag}.server.log'
    # Separate server lifetimes must not inherit the other's on-disk prefix.
    # Keep persistence enabled and give each lifetime a fresh test-owned root.
    cache = args.output / f'{tag}.prefix'
    cache.mkdir()
    cmd = [str(args.runtime),'serve','-m',str(args.model),'--device',f'cuda:{args.device}', '--mmproj',str(args.mmproj),
           '--moe-residency-maintenance','off','--no-mtp','-c','32768','--host','127.0.0.1','--port',str(port),
           '--prefix-cache-disk-dir',str(cache)]
    save(args.output, f'{tag}.argv', cmd)
    env = dict(os.environ, LLAMINAR_ENABLE_SERVER_SHUTDOWN_ENDPOINT='1')
    require(not env.get('LD_PRELOAD') and not any(k.startswith(('LLAMINAR_STAGE_DUMP_', 'LLAMINAR_PERF_',
                'LLAMINAR_NATIVE_', 'LLAMINAR_GPU_GRAPH_', 'LLAMINAR_PROFILER_')) for k in env),
            'use a normal Release server with no observer environment')
    with logfile.open('xb') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        ready = False
        try:
            deadline = time.monotonic()+120
            while time.monotonic()<deadline and process.poll() is None:
                if '[ServerReady]' in logfile.read_text(errors='replace'):
                    try:
                        exchange(port,'/health',timeout=1)
                    except (TimeoutError,urllib.error.URLError):
                        pass
                    else:
                        ready = True
                        break
                time.sleep(.25)
            require(ready and process.poll() is None, f'{tag} never admitted the exact serving lifetime')
            yield
            save(args.output, f'{tag}.shutdown',exchange(port,'/admin/shutdown',payload=b'',expected=202,timeout=10))
            require(process.wait(timeout=45)==0, f'{tag} native retirement failed')
        finally:
            if process.poll() is None:
                # Revoke the actual native session (not a scan or signal to
                # arbitrary processes); a failed lifetime cannot start another.
                process.terminate()
                process.wait(timeout=45)
    logtext = logfile.read_text(errors='replace')
    require(re.search(r'post_reset_state=quiescent.*canonical_allocation_bytes=[1-9][0-9]*->0 ',logtext) and
            'DeviceRuntimeGenerationBatch' in logtext, f'{tag} did not prove physical-memory retirement')


def question(args, port, tag, messages):
    """Retain one original greedy JSON response from a real image request."""
    payload = dict(messages=messages, stream=False, temperature=0, seed=42, enable_thinking=False,
                   max_tokens=96, return_token_ids=True, return_runtime_summary=True)
    result=exchange(port,'/v1/chat/completions',payload=json.dumps(payload).encode('utf-8'))
    save(args.output, tag, result)
    return result


def token_use(response, rows, cached):
    """Check canonical live prefill demand against the wire and runtime receipts."""
    usage, ids = response['usage'], response['token_ids']
    require(usage['prompt_tokens']==len(ids['prompt'])==rows and usage['completion_tokens']==len(ids['completion'])>0 and
            usage['prompt_tokens_details']['cached_tokens']==cached,('incorrect live/cache rows',usage))
    prefix=response['runtime_summary']['prefix_cache']
    require(prefix['enabled'] and not prefix['bypassed'] and
            prefix['requested_tokens']==rows and prefix['matched_tokens']==cached,('wrong prefix authority',prefix))
    return prefix


def signature(response):
    """Use actual prompt/completion IDs and terminal choice, without learning expected tokens."""
    choice, = response['choices']
    return response['token_ids'], choice['message'], choice['finish_reason']


def check(cold, seed, replay, extension, mirror):
    """Reject all-hit/disabled-cache substitutes and demand parity past the old tenth-token divergence."""
    token_use(cold,318,0)
    token_use(seed,208,0)
    repeat=token_use(replay,208,208)
    part=token_use(extension,318,208)
    token_use(mirror,208,0)
    require(repeat['storage_tier']=='device-hot' and repeat['hit'] and not repeat['partial_hit'] and
            signature(seed)==signature(replay),'same-image replay did not use the committed prefix')
    require(part['storage_tier']=='device-hot' and part['partial_hit'] and not part['hit'],
            'extension did not reuse exactly one real image prefix')
    require(cold['token_ids']['prompt'][:208]==seed['token_ids']['prompt'] and
            len(cold['token_ids']['completion'])>=11 and signature(cold)==signature(extension),
            'cold and restored image extensions diverge or end before the known regression point')
    require(mirror['token_ids']['prompt']==seed['token_ids']['prompt'],'mirror changed token geometry, not only image content')


def main():
    """Run the explicit single-placement real-model regression with no downloaded fixtures."""
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('runtime','model','mmproj','messages','mirror','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--ports',type=int,nargs=2,metavar=('COLD','WARM'),required=True)
    p.add_argument('--device',type=int,required=True)
    args=p.parse_args()
    cold_port, warm_port = args.ports
    require(0<cold_port<=65535 and 0<warm_port<=65535 and cold_port!=warm_port and args.device>=0,
            'use two distinct exclusive loopback ports and an observed CUDA endpoint')
    for flag in ('runtime','model','mmproj','messages','mirror'):
        setattr(args,flag,getattr(args,flag).resolve(strict=True))
    require(args.model.name==STEM+'-00001-of-00004.gguf' and digest(args.mmproj)==PROJECTOR,'wrong Vision checkpoint')
    history, changed = authenticate_fixture(args.messages,args.mirror)
    for i,expected in enumerate(SHARD_HASHES,1):
        require(digest(args.model.with_name(f'{STEM}-{i:05d}-of-00004.gguf'))==expected,f'wrong checkpoint shard {i}')
    args.output.mkdir()
    save(args.output,'fixture',dict(runtime_sha256=digest(args.runtime),
        original_messages_sha256=MESSAGES,mirror_sha256=MIRROR,checkpoint_shards_sha256=SHARD_HASHES,projector_sha256=PROJECTOR))
    with server(args,'cold',cold_port):
        cold=question(args,cold_port,'cold-final',history)
    with server(args,'warm',warm_port):
        seed=question(args,warm_port,'seed',history[:1])
        replay=question(args,warm_port,'replay',history[:1])
        extension=question(args,warm_port,'extended',history)
        mirror=question(args,warm_port,'mirrored',changed)
    check(cold,seed,replay,extension,mirror)
    save(args.output,'result',{'prompt_tokens':318,'restored_tokens':208,'forwarded_tokens':110,
         'matched_completion_ids':cold['token_ids']['completion'],'result':'passed','scope':'singleton CUDA device-hot real image follow-up'})


if __name__=='__main__':
    main()
