"""Resume unfinished directed-search repeats on a separately qualified CPU core."""

import msvcrt
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import c_repair_directed_search_segmented as segmented

s=segmented.s
ROOT=segmented.ROOT
CORE=2
DIRECTORY='attempt_core02_segmented'
POLICY=ROOT/'recovery_core02_policy.json'


def calibrated(stage,work,archive,aco,plan):
    root=ROOT/stage
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/'accepted.json'
    tag={'protocol_sha256':s.sha(s.PLAN),'stage':stage}
    if receipt.exists():
        return s.load_block(receipt,tag)['result']
    directory=root/DIRECTORY
    directory.mkdir(exist_ok=True)
    result=work(directory)
    segments=sorted((directory/'segments').glob('*/accepted.json'))
    assert segments
    s.save_block(receipt,{'identity':tag,'attempt':'segmented','directory':DIRECTORY,'logical_cpu':CORE,
                         'result':result,'recovery_policy_sha256':s.sha(POLICY),
                         'segments':{p.parent.name:s.sha(p) for p in segments}})
    return result


def main():
    s.OUT,s.PLAN=ROOT,ROOT/'protocol.json'
    s.base.timing.verify(s.read(s.PLAN))
    evidence=[ROOT/'diagnostics'/'ac_cpu02'/f'pass_{i}'/'result.json' for i in (1,2)]
    assert all(s.read(p)['passed'] for p in evidence)
    policy={'core':CORE,'source_protocol_sha256':s.sha(s.PLAN),'code_sha256':s.sha(Path(__file__)),
            'segmentation_sha256':s.sha(Path(segmented.__file__)),
            'probes':{str(p):s.sha(p) for p in evidence},
            'directory':DIRECTORY,'reason':'core 14 narrowly failed unchanged throughput thresholds on AC'}
    segmented.pinned.set_process_core(CORE)
    with (ROOT/'experiment.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if POLICY.exists():
                assert s.read(POLICY)==policy
            else:
                s.write(POLICY,policy)
            segmented.POLICY=POLICY
            s.Measurements=segmented.Measures
            s.calibrated=calibrated
            print(f'Resuming unfinished repeats on core {CORE}, power {segmented.power_status()}.',flush=True)
            return s.run(resume=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    sys.exit(main())
