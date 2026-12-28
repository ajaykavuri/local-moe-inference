"""A/B on real SSD reads: sleeping while waiting ("block") vs keeping the GPU busy ("warm"). Every output is
checked against the golden files.   python -m benchmarks.latency.wait_mode_ab 3.3      (or 8.3: peak ~11 GiB)"""
import json, sys, numpy as np, mlx.core as mx, time
from adapters.flint.spec import spec_from_config
from benchmarks.correctness.golden import golden_dir, load_golden
from cache.manager import CacheConfig
from common.memwatch import MemWatch
from runtime.mlx.engine import build_engine, close_engine, generate
from storage.manifest.build import manifest_path_from_config
from storage.packer.pack import PackedStore, default_out
B=sys.argv[1]; C="configs/flint.yaml"; spec=spec_from_config(C); man=json.loads(manifest_path_from_config(C).read_text()); gd=golden_dir(C)
kw=json.load(open("configs/cache_tuned.json"))["budgets"][B]["tinylfu"]["policy_kw"]; IDS=["general_qa-008","coding-001","math-000","repeated_session-00-t2","long_context-005"]
eng=build_engine(spec,"cached",man,prefill_order="chunk",cache_cfg=CacheConfig(int(float(B)*1e9//spec.expert_nbytes(2)),256,policy="tinylfu",policy_kw=kw,phase_mode="separate"),store=PackedStore(default_out(C),ckpt_path=spec.path,nocache=True))
rt=eng.runtime; t=time.perf_counter(); [mx.eval(rt._warm@rt._warm) for _ in range(300)]; print(f"warm kernel {1e6*(time.perf_counter()-t)/300:.0f} us")
G={r:load_golden(gd/f"{r}.npz") for r in IDS}; R={m:[] for m in ("block","warm")}; flagged=0
def one(m,r,keep=True):
    global flagged
    g=G[r]; rt.wait_mode=m; s0=dict(rt.stats.per_phase.get("decode",{})); m0=rt.cache.stats["decode"].misses
    with MemWatch(max_footprint=int(12.5*2**30),max_swap_growth=2**30) as w: o=generate(eng,g["prompt_ids"].tolist(),64,prefill_chunk=512,topk=8)
    assert o.tokens==g["tokens"][:64].tolist() and np.array_equal(o.routes["decode"][1],g["decode_experts"][:63]), (m,r)
    if not keep: return
    if w.summary().invalid_swap: flagged+=1; return
    s1=rt.stats.per_phase["decode"]; R[m].append((r,1e3*o.tpot_s,(s1["sync_ns"]-s0["sync_ns"])/63e6,(s1["io_wait_ns"]-s0["io_wait_ns"])/63e6,(rt.cache.stats["decode"].misses-m0)/63,o.ttft_s))
for r in IDS: one("block",r,False)
for m in ("block","warm","warm","block","block","warm"):
    for r in IDS: one(m,r)
print(f"=== {B} GB cache, all outputs match golden, {flagged} swap-flagged requests dropped")
for m,v in R.items():
    a=np.array([x[1:] for x in v]); print(f"{m:6s} n={len(a)} TPOT p50 {np.median(a[:,0]):6.1f} mean {a[:,0].mean():6.1f} | GPU wait {a[:,1].mean():5.1f} read wait {a[:,2].mean():5.1f} rest {(a[:,0]-a[:,1]-a[:,2]).mean():5.1f} | misses/tok {a[:,3].mean():.0f} | long TTFT {np.median([x[5] for x in v if x[0].startswith('long')]):.2f} s",flush=True)
close_engine(eng)
