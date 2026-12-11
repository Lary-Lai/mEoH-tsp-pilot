"""Probe per-process Windows CPU affinity and rerun the locked directed search on a qualified core."""

import argparse
import ctypes
from ctypes import wintypes
import msvcrt
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_repair_directed_search as search
import numpy as np
import torch

read, write, sha = search.read, search.write, search.sha
ORIGINAL, ORIG_PLAN = search.OUT, search.PLAN
OUTPUT = ORIGINAL.with_name(ORIGINAL.name+'_固定核心')
PROBE = ORIGINAL/'core_probe'
PROBE_CORES = (4,14,24)


def set_process_core(core):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes=(wintypes.HANDLE,ctypes.c_size_t)
    kernel.SetProcessAffinityMask.restype=wintypes.BOOL
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),1<<core):
        raise ctypes.WinError(ctypes.get_last_error())
    assert kernel.GetCurrentProcessorNumber()==core


def probe():
    PROBE.mkdir(exist_ok=True)
    plan=read(ORIG_PLAN)
    search.base.timing.verify(plan)
    _,aco=search.base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    result={}
    with np.load(search.calibration.previous.DATA,allow_pickle=False) as archive:
        for core in PROBE_CORES:
            set_process_core(core)
            folder=PROBE/f'cpu_{core:02}'
            folder.mkdir(exist_ok=True)
            r=search.sentinel(folder,archive,aco,plan)
            result[str(core)]={'passed':r['passed'],'result_sha256':sha(folder/'result.json'),
                'runs':[{ 'id':x['id'],'map':x['map'],'iterations':x['actual']['iterations_at'],
                          'hit':x['actual']['hit'],'cpu_busy':x['cpu_busy']} for x in r['runs']]}
            print(f'CPU {core}: {r["passed"]}',flush=True)
    write(PROBE/'summary.json',result)


def start(core):
    old=read(ORIG_PLAN)
    search.base.timing.verify(old)
    evidence=PROBE/'summary.json'
    qualified=read(evidence)[str(core)]
    assert qualified['passed']
    result=PROBE/f'cpu_{core:02}'/'result.json'
    assert qualified['result_sha256']==sha(result)
    set_process_core(core)
    OUTPUT.mkdir(exist_ok=True)
    search.OUT,search.PLAN=OUTPUT,OUTPUT/'protocol.json'
    locked=[Path(__file__),ORIG_PLAN,evidence,result]
    new={**old,'files':{**old['files'],**{str(x):sha(x) for x in locked}},
         'execution_affinity':{'windows_logical_processor':core,'previous_protocol_sha256':sha(ORIG_PLAN),
                               'reason':'Stage brackets did not maintain calibrated throughput'}}
    with (OUTPUT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if search.PLAN.exists():
                assert read(search.PLAN)==new
            else:
                write(search.PLAN,new)
            print(f'Current experiment process pinned to CPU {core}.',flush=True)
            return search.run(resume=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--core',type=int,choices=PROBE_CORES)
    args=ap.parse_args()
    if args.probe and args.core is None:
        probe()
    elif args.core is not None and not args.probe:
        sys.exit(start(args.core))
    else:
        ap.error('Specify either --probe or --core.')
