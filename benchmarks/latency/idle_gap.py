"""All-hit decode + artificial pauses (no SSD). Does GPU work get slower just because the chip idles between
layers?   python -m benchmarks.latency.idle_gap      (peak ~9 GiB)"""
import json, time
import mlx.core as mx, numpy as np
from adapters.flint.spec import spec_from_config
from benchmarks.correctness.golden import golden_dir, load_golden
from cache.manager import CacheConfig
from common.memwatch import MemWatch
from runtime.mlx.engine import build_engine, close_engine
from storage.manifest.build import manifest_path_from_config
from storage.packer.pack import PackedStore, default_out
C="configs/flint.yaml"; spec=spec_from_config(C); man=json.loads(manifest_path_from_config(C).read_text()); g=load_golden(golden_dir(C)/"coding-001.npz")
N=32; tk=g["tokens"].tolist(); routes=g["decode_experts"][:N]
need=sum(len(np.unique(routes[:,l])) for l in range(47)); print("distinct experts for", N, "tokens:", need, f"= {need*1.376e-3:.1f} GB")
with MemWatch(max_footprint=int(11*2**30), max_swap_growth=2**30) as w:
    eng=build_engine(spec,"cached",man,prefill_order="chunk",cache_cfg=CacheConfig(need+400,256,policy="lru",phase_mode="separate"),store=PackedStore(default_out(C),ckpt_path=spec.path,nocache=True))
    rt=eng.runtime; lm=eng.lm
    junk=mx.random.normal((768,768)); mx.eval(junk)
    def busy_unit(): return mx.sum(junk@junk)
    for _ in range(50): mx.eval(busy_unit())
    t=time.perf_counter(); [mx.eval(busy_unit()) for _ in range(200)]; unit=(time.perf_counter()-t)/200
    mode={"m":"none","d":0.0,"every":1}; cnt={"i":0,"pause":0.0}; orig=rt._compute
    def patched(mod,x,ids,plan,a,k):
        if eng.phase["phase"]=="decode" and mode["m"]!="none":
            cnt["i"]+=1
            if cnt["i"]%3!=0:                       # 2 of 3 layers pause, like layers with at least one miss
                t0=time.perf_counter(); end=t0+mode["d"]
                if mode["m"]=="sleep": time.sleep(mode["d"])
                elif mode["m"]=="spin":
                    while time.perf_counter()<end: pass
                else:
                    while time.perf_counter()<end: mx.eval(busy_unit())     # GPU kept working during the pause
                cnt["pause"]+=time.perf_counter()-t0
        return orig(mod,x,ids,plan,a,k)
    rt._compute=patched
    def run():
        rt.on_request_start(); cache=lm.make_cache(); eng.phase["phase"]="prefill"; h=lm.model(mx.array([g["prompt_ids"].tolist()]),cache=cache); mx.eval(h,[c.state for c in cache])
        eng.phase["phase"]="decode"; p0=rt.stats.per_phase.get("decode",{}).get("sync_ns",0); r0=rt.stats.demand_reads; cnt["pause"]=0.0; t0=time.perf_counter()
        for t in range(N):
            h=lm.model(mx.array([[tk[t]]]),cache=cache); lg=lm.lm_head(h[:,-1:].astype(mx.float32)); mx.eval(mx.argmax(lg))
        dt=time.perf_counter()-t0; rt.on_request_end()
        return 1e3*dt/N, 1e3*cnt["pause"]/N, (rt.stats.per_phase["decode"]["sync_ns"]-p0)/1e6/N, rt.stats.demand_reads-r0
    run(); run()
    print(f"junk GPU unit {1e6*unit:.0f} us"); conds=[("none",0.0)]+[(m,d) for d in (0.5e-3,1e-3,2e-3) for m in ("sleep","spin","gpu-busy")]
    acc={c:[] for c in conds}
    for rep in range(6):
        for c in (conds if rep%2==0 else conds[::-1]): mode["m"],mode["d"]=c; acc[c].append(run())
    base=None
    for c in conds:
        a=np.median(np.array(acc[c]),0); net=a[0]-a[1]; base=base or net
        print(f"{c[0]:9s} {1e3*c[1]:.1f} ms pauses: TPOT {a[0]:6.1f}  pauses {a[1]:5.1f}  TPOT minus pauses {net:5.1f} ({net-base:+.1f})  GPU wait (sync) {a[2]:5.1f}  reads {a[3]:.0f}")
    close_engine(eng)
print(f"peak {w.summary().peak_footprint/2**30:.1f} GiB")
