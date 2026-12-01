"""(A) dense field sweep SW vs GPU SSE at N=10, r=0 and r=4.5e7(skipped if too slow); (B) cheap dephasing dt-convergence at N=6."""
import sys, os, json, time
sys.path.insert(0, "/workspace/bird-compass/src")
import numpy as np, torch
from cry4a.spin import RadicalPair, HyperfineCoupling, schulten_wolynes_yield, uniform_step
from cry4a.gpu import build_gpu_sse_propagator, gpu_sse_singlet_probability_from_propagator, empty_cuda_cache
OUT="/workspace/experiments/out"
def pair(n, r=0.0):
    c=tuple(HyperfineCoupling(radical=k%2, tensor=np.diag([0.2,0.2,1.0])*(8.8e7/(1+0.25*k)), spin=0.5) for k in range(n))
    return RadicalPair(name=f"FAD-TrpH-{n}nuc", k_singlet=1e6, k_triplet=1e6, hyperfine=c, r_std=r)
def sse(p,B,nt,ntraj,seed=0):
    times=np.linspace(0,12/1e6,nt); step=uniform_step(times)
    ops,u,sub,jp=build_gpu_sse_propagator(p,B,step,precision="fp64")
    pr=gpu_sse_singlet_probability_from_propagator(ops,u,sub,jp,times,n_trajectories=ntraj,seed=seed,precision="fp64")
    del u; empty_cuda_cache(); return float(p.k_singlet*np.trapezoid(pr,times))
f=f"{OUT}/sweep_n10_r0.json"
if not os.path.exists(f):
    p=pair(10); rows=[]
    for B in np.geomspace(10e-6,30e-3,14):
        y=sse(p,B,801,2048); sw=float(schulten_wolynes_yield(p,B,n_samples=16384,seed=42))
        rows.append(dict(B_T=float(B),sse=y,sw=sw,bias=sw-y)); print("sweep",B,y,sw,sw-y,flush=True)
        json.dump(rows,open(f,"w"),indent=1)
f=f"{OUT}/dephasing_dt_n6.json"
if not os.path.exists(f):
    p=pair(6,4.5e7); rows=[]
    for B in (50e-6,21.6e-3):
        a=np.mean([sse(p,B,801,1024,s) for s in range(2)]); b=np.mean([sse(p,B,1601,1024,s) for s in range(2)])
        rows.append(dict(B_T=B,base801=a,steps1601=b,shift=b-a)); print("deph",B,a,b,b-a,flush=True)
        json.dump(rows,open(f,"w"),indent=1)
print("ALLDONE2",flush=True)
