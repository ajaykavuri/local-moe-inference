"""GPU energy of one DFlash-2 block on the GPU, back to back and with pauses (S4.6): the most that moving it to the Neural Engine can save.

    python -m benchmarks.ane.draft_energy      # full checkpoint loaded, nothing else running -> reports/data/sprint4/energy_drafter_gpu.json
"""
import json
import time

import mlx.core as mx

from benchmarks.latency.spec_ab import Arms
from benchmarks.correctness.golden import golden_dir, load_golden
from common.energy import EnergyMeter
C="configs/flint.yaml"; arm="dflash:k=7,stop=1,pf=look,w=1"
x=Arms(C,[arm],3.3); x.set(arm); d=x.drafters["dflash"]; m=EnergyMeter(); z=load_golden(golden_dir(C)/"coding-001.npz")
x.generate(arm,z["prompt_ids"].tolist(),8)
d.start(list(range(500)),mx.random.normal((1,500,2048*5)).astype(mx.bfloat16)); d.propose(5,7)
res=[]
for gap in (0,0,0.1,0.1):
    n=0
    with m:
        t=time.perf_counter()
        while time.perf_counter()-t<15:
            d.committed([1,2],mx.random.normal((1,2,2048*5)).astype(mx.bfloat16)); d.propose(5,7); n+=1
            if gap: time.sleep(gap)
    res.append({"pause_s":gap,"blocks":n,"joules_per_block":m.gpu_joules/n,"watts":m.gpu_joules/m.seconds}); print(res[-1],flush=True)
x.close(); json.dump(res,open("reports/data/sprint4/energy_drafter_gpu.json","w"),indent=1)
