"""SW vs GPU SSE with real RadicalPy-DB FAD.- / TrpH.+ hyperfine tensors (DFT, mT in DB). Read-only use of cry4a."""
import sys, os, json, time
sys.path.insert(0, "/workspace/bird-compass/src"); sys.path.insert(0, "/workspace/experiments/rp_site")
import numpy as np, torch, radicalpy
from cry4a.spin import RadicalPair, HyperfineCoupling, schulten_wolynes_yield, uniform_step, GAMMA_E
from cry4a.gpu import build_gpu_sse_propagator, gpu_sse_singlet_probability_from_propagator, empty_cuda_cache
OUT="/workspace/experiments/out"; os.makedirs(OUT, exist_ok=True)
D=os.path.join(os.path.dirname(radicalpy.__file__),"data_files","molecules")
def load(m): return json.load(open(f"{D}/{m}.json"))["data"]
FAD, TRP = load("flavin_anion"), load("tryptophan_cation")
SPIN={"1H":0.5,"14N":1.0}
def coup(rad, db, names):
    return [HyperfineCoupling(radical=rad, tensor=np.array(db[k]["hfc"])*1e-3*GAMMA_E, spin=SPIN[db[k]["element"]]) for k in names]
def pair(fad, trp, r=0.0):
    return RadicalPair(name="FAD-Trp-real", k_singlet=1e6, k_triplet=1e6, hyperfine=tuple(coup(0,FAD,fad)+coup(1,TRP,trp)), r_std=r)
SETS = {  # nuclei chosen as the strongest isotropic couplings per radical (names only; values come from the DB)
 "real_dim3456": (["N5","N10","H25","H24"], ["Hbeta1","H1","H4","N1"]),
 "real_dim6912": (["N5","N10","H25","H24","H26"], ["Hbeta1","H1","H4","N1"]),
}
FULL = (list(FAD), list(TRP))
fields=[float(x) for x in os.environ.get("FIELDS","50e-6,0.5e-3,3e-3,21.6e-3").split(",")]
NT=int(os.environ.get("NTRAJ",2048)); SEEDS=int(os.environ.get("SEEDS",2))
times=np.linspace(0,12/1e6,801); step=uniform_step(times)
for sname,(fad,trp) in SETS.items():
    p=pair(fad,trp); sw_full=pair(*FULL)
    for B in fields:
        tag=f"{sname}_B{B*1e6:.0f}uT_r0"; f=f"{OUT}/{tag}.json"
        if os.path.exists(f): continue
        torch.cuda.reset_peak_memory_stats(); t0=time.time()
        ops,u,sub,jp=build_gpu_sse_propagator(p,B,step,precision="fp64"); tb=time.time()-t0
        ys=[]
        for s in range(SEEDS):
            pr=gpu_sse_singlet_probability_from_propagator(ops,u,sub,jp,times,n_trajectories=NT,seed=s,precision="fp64")
            ys.append(float(p.k_singlet*np.trapezoid(pr,times))); print(tag,"seed",s,ys[-1],flush=True)
        y=np.array(ys); se=float(y.std(ddof=1)/np.sqrt(len(y)))
        sw=float(schulten_wolynes_yield(p,B,n_samples=16384,seed=42))
        swf=float(schulten_wolynes_yield(sw_full,B,n_samples=16384,seed=42))
        rec=dict(set=sname,fad=fad,trp=trp,dim=int(ops.dimension),B_T=B,sse=float(y.mean()),sse_se_sampling=se,
                 sw_same_nuclei=sw,sw_bias=sw-float(y.mean()),sw_full_molecule_27nuclei=swf,
                 systematic_timestep_est=1.5e-5,ntraj=NT,seeds=len(y),build_s=tb,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                 note="single field direction (z); hfc from RadicalPy DB, mT*1e-3*GAMMA_E -> rad/s")
        json.dump(rec,open(f,"w"),indent=1); print("DONE",tag,rec,flush=True); del u; empty_cuda_cache()
print("ALLDONE",flush=True)
