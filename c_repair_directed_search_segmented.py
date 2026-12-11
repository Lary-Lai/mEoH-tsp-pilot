"""Resume the pinned search using shorter, independently bracketed timing segments."""

import ctypes
import msvcrt
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_repair_directed_search_pinned as pinned
import numpy as np

s=pinned.search
read,write,sha=s.read,s.write,s.sha
ROOT=pinned.OUTPUT
POLICY=ROOT/'recovery_policy.json'
CORE=14


def power_status():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    data=(ctypes.c_ubyte*12)()
    if not kernel.GetSystemPowerStatus(ctypes.byref(data)):
        return None
    return {'ac_line':int(data[0]),'battery_flag':int(data[1]),'battery_percent':int(data[2]),
            'battery_saver':int(data[3])}


class Measures(s.Measurements):
    def __init__(self,*args):
        super().__init__(*args)
        self.stage_folder=None

    def reference(self,folder,case,seed):
        if self.stage_folder is not None:
            folder=self.stage_folder
        return super().reference(folder,case,seed)

    def check(self,folder,label,archive):
        d=folder/label
        d.mkdir(parents=True,exist_ok=True)
        power=d/'power.json'
        if not power.exists():
            write(power,power_status())
        return s.sentinel(d,archive,self.aco,self.plan)['passed']

    def segment(self,root,cases,ids,configs,offset,archive):
        tag={'protocol_sha256':sha(s.PLAN),'recovery_policy_sha256':sha(POLICY),
             'target_maps':[c['id'] for c in cases],'ids':ids,'offset':offset}
        key=s.runner.digest_object(tag)
        folder=root/'segments'/key[:16]
        receipt=folder/'accepted.json'
        if receipt.exists():
            stored=s.load_block(receipt,tag)
            attempt=folder/f'attempt_{stored["attempt"]:02}'
            assert stored['before_sha256']==sha(attempt/'before'/'result.json')
            assert stored['after_sha256']==sha(attempt/'after'/'result.json')
            assert read(attempt/'before'/'result.json')['passed'] and read(attempt/'after'/'result.json')['passed']
            return stored['records']
        past=sorted(folder.glob('attempt_*'))
        restart=0
        if past:
            latest=past[-1]
            restart=int(latest.name.split('_')[-1])
            rejected=any(p.exists() and not read(p)['passed']
                         for p in (latest/'before'/'result.json',latest/'after'/'result.json'))
            restart+=int(rejected)
        for i in range(restart,restart+2):
            s.stop()
            attempt=folder/f'attempt_{i:02}'
            if not self.check(attempt,'before',archive):
                print(f'Segment {key[:8]} failed its initial benchmark (attempt {i+1}).',flush=True)
                time.sleep(15)
                continue
            self.stage_folder=root
            try:
                rows=super().evaluate(attempt,cases,ids,configs,offset)
            finally:
                self.stage_folder=None
            if not self.check(attempt,'after',archive):
                print(f'Segment {key[:8]} failed its ending benchmark (attempt {i+1}).',flush=True)
                time.sleep(15)
                continue
            s.save_block(receipt,{'identity':tag,'attempt':i,'records':rows,
                        'before_sha256':sha(attempt/'before'/'result.json'),
                        'after_sha256':sha(attempt/'after'/'result.json')})
            return rows
        raise InterruptedError(f'timing_segment_failed:{key[:8]}')

    def evaluate(self,folder,cases,ids,configs,offset):
        for name in ('raw','attempts','references'):
            (folder/name).mkdir(parents=True,exist_ok=True)
        rows={cid:[] for cid in ids}
        limit=4 if len(cases)>8 else 8
        with np.load(s.calibration.previous.DATA,allow_pickle=False) as archived:
            for begin in range(0,len(cases),limit):
                selected=cases[begin:begin+limit]
                result=self.segment(folder,selected,ids,configs,offset+2*begin,archived)
                for cid,group in result.items():
                    for item in group:
                        ident=item['identity']
                        file=folder/'raw'/f'{ident["map"]}_{ident["seed"]}_{cid}.json'
                        if file.exists():
                            assert s.load_block(file,ident)==item
                        else:
                            s.save_block(file,item)
                    rows[cid].extend(group)
        return rows


def calibrated(stage,work,archive,aco,plan):
    root=ROOT/stage
    root.mkdir(parents=True,exist_ok=True)
    path=root/'accepted.json'
    tag={'protocol_sha256':sha(s.PLAN),'stage':stage}
    if path.exists():
        return s.load_block(path,tag)['result']
    directory=root/'attempt_segmented'
    directory.mkdir(exist_ok=True)
    outcome=work(directory)
    receipts=sorted((directory/'segments').glob('*/accepted.json'))
    assert receipts
    s.save_block(path,{'identity':tag,'attempt':'segmented','result':outcome,
                       'recovery_policy_sha256':sha(POLICY),
                       'segments':{p.parent.name:sha(p) for p in receipts}})
    return outcome


def run():
    s.OUT,s.PLAN=ROOT,ROOT/'protocol.json'
    s.base.timing.verify(read(s.PLAN))
    pinned.set_process_core(CORE)
    policy={'code_sha256':sha(Path(__file__)),'base_protocol_sha256':sha(s.PLAN),'logical_cpu':CORE,
            'maps_per_segment':{'development':8,'holdout':4},
            'gate':'same original before and after sentinel on each segment',
            'purpose':'replace unfinished stages after original timing interruption'}
    with (ROOT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if POLICY.exists():
                assert read(POLICY)==policy
            else:
                write(POLICY,policy)
            s.Measurements=Measures
            s.calibrated=calibrated
            print(f'Resuming on core {CORE} in guarded segments, power {power_status()}.',flush=True)
            return s.run(resume=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    sys.exit(run())
