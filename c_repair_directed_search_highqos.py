"""Finish the isolated repeats using process-local HighQoS and calibrated segments."""

import ctypes
from ctypes import wintypes
import msvcrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_repair_directed_search_core02 as recovery
import numpy as np
import torch

s=recovery.s
segmented=recovery.segmented
ROOT=recovery.ROOT
CORE=6
DIRECTORY='attempt_core06_highqos'
POLICY=ROOT/'recovery_highqos_policy.json'


def set_highqos():
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.GetCurrentProcess.restype=wintypes.HANDLE
    api.SetProcessInformation.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
    api.SetProcessInformation.restype=wintypes.BOOL
    # ProcessPowerThrottling class 4, version 1, explicit execution-speed throttling disabled.
    state=(wintypes.ULONG*3)(1,1,0)
    if not api.SetProcessInformation(api.GetCurrentProcess(),4,ctypes.byref(state),ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


def qualify(plan):
    root=ROOT/'diagnostics'/'highqos_cpu06'
    root.mkdir(parents=True,exist_ok=True)
    _,aco=s.base.previous.search.old.roco.old.fd.fc.setup()
    torch.set_num_threads(plan['torch_threads'])
    with np.load(s.calibration.previous.DATA,allow_pickle=False) as archive:
        runs=[]
        for i in (1,2):
            folder=root/f'pass_{i}'
            folder.mkdir(exist_ok=True)
            r=s.sentinel(folder,archive,aco,plan)
            print(f'HighQoS qualification {i}: {r["passed"]}',flush=True)
            runs.append(folder/'result.json')
            if not r['passed']:
                return []
    return runs


def main():
    s.OUT,s.PLAN=ROOT,ROOT/'protocol.json'
    plan=s.read(s.PLAN)
    s.base.timing.verify(plan)
    if (ROOT/'state.json').exists() and s.read(ROOT/'state.json')['status']=='completed':
        print('Directed search already completed.',flush=True)
        return 0
    segmented.pinned.set_process_core(CORE)
    set_highqos()
    with (ROOT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            evidence=qualify(plan)
            if not evidence:
                print('Paused: process-local HighQoS did not qualify.',flush=True)
                return 0
            scan=ROOT/'diagnostics'/'process_qos'/'summary.json'
            policy={'core':CORE,'process_qos':'HighQoS','source_protocol_sha256':s.sha(s.PLAN),
                    'code_sha256':s.sha(Path(__file__)),'segmentation_sha256':s.sha(Path(segmented.__file__)),
                    'executor_sha256':s.sha(Path(recovery.__file__)),
                    'probes':{str(p):s.sha(p) for p in [scan,*evidence]},'directory':DIRECTORY}
            if POLICY.exists():
                assert s.read(POLICY)==policy
            else:
                s.write(POLICY,policy)
            recovery.CORE,recovery.DIRECTORY,recovery.POLICY=CORE,DIRECTORY,POLICY
            segmented.POLICY=POLICY
            s.Measurements=segmented.Measures
            s.calibrated=recovery.calibrated
            print(f'Resuming on core {CORE} with process-local HighQoS. Power {segmented.power_status()}.',flush=True)
            return s.run(resume=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    sys.exit(main())
