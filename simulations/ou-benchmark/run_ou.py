"""Reproduce the stationary single-well OU benchmark. Run: python run_ou.py"""
from pathlib import Path
import json, platform
import numpy as np
import scipy, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from scipy.stats import norm, t

OUT = Path(__file__).resolve().parent
A, D, DT = 1., .5, .02
S = np.sqrt(D/A)
SEEDS = list(range(4100, 4132))
LENGTHS = [2500, 12500, 50000]  # intervals, not samples
LAGS = [1, 5, 25, 50]
EDGES = np.linspace(-3*S, 3*S, 22)
MIN = 50

def simulate(seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    r = np.exp(-A*DT)
    x0 = rng.normal(0,S)
    noise = rng.normal(0,S*np.sqrt(-np.expm1(-2*A*DT)),n)
    return np.r_[x0,lfilter([1.],[1.,-r],noise,zi=[r*x0])[0]]

def moments(x, k):
    lag = k*DT
    u, dx = x[:-k], x[k:]-x[:-k]
    i = np.searchsorted(EDGES,u,side="right")-1
    ok = (i>=0)&(i<len(EDGES)-1)
    def sums(v=None):
        return np.bincount(i[ok],None if v is None else v[ok],minlength=len(EDGES)-1)
    count = sums()
    den = np.where(count,count,np.nan)
    m = np.expm1(-A*lag)
    v = -S**2*np.expm1(-2*A*lag)
    b = pd.DataFrame(dict(bin_id=np.arange(len(count)),left=EDGES[:-1],right=EDGES[1:],
        count=count,eligible=count>=MIN,xmean=sums(u)/den,
        drift=sums(dx)/den/lag,drift_truth=m*sums(u)/den/lag,
        second=sums(dx**2)/den/(2*lag),second_truth=(v+m*m*sums(u*u)/den)/(2*lag)))
    good = b[b.eligible]
    def err(col):
        return np.sqrt(np.average((good[col]-good[col+"_truth"])**2,weights=good["count"]))
    r = np.sum(u*x[k:])/np.sum(u*u)
    ahat = -np.log(r)/lag
    dhat = ahat*np.mean((x[k:]-r*u)**2)/(1-r*r)
    return b,dict(a_hat=ahat,D_hat=dhat,tau_hat=1/ahat,drift_rmse=err("drift"),
                  second_rmse=err("second"),eligible_bins=len(good),outside=len(u)-count.sum())

def main():
    paths = np.array([simulate(seed,max(LENGTHS)) for seed in SEEDS])
    assert np.array_equal(paths[0],simulate(SEEDS[0],max(LENGTHS)))
    meta = dict(a=A,D=D,dt=DT,seeds=SEEDS,intervals=LENGTHS,lag_steps=LAGS,
        bins=EDGES.tolist(),min_pairs=MIN,initial="stationary normal",rng="PCG64",
        time_units="simulation units",path_axes="seed, time index starting at zero",
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        pandas=pd.__version__,matplotlib=matplotlib.__version__)
    (OUT/"config.json").write_text(json.dumps(meta,indent=2))
    np.savez_compressed(OUT/"trajectories.npz",x=paths,seeds=SEEDS,dt=DT,a=A,D=D)
    bins, rows = [],[]
    for seed,x in zip(SEEDS,paths):
        for n in LENGTHS:
            y=x[:n+1]
            for k in LAGS:
                b, pars=moments(y,k)
                keys=dict(seed=seed,duration=n*DT,lag=k*DT)
                assert b["count"].sum()+pars["outside"]==len(y)-k
                bins.append(b.assign(**keys))
                rows.append(dict(**keys,**pars,mean=y.mean(),variance=y.var(),
                        acf_at_one=np.corrcoef(y[:-50],y[50:])[0,1]))
    b=pd.concat(bins,ignore_index=True); runs=pd.DataFrame(rows)
    b.to_csv(OUT/"bin_estimates.csv",index=False);runs.to_csv(OUT/"per_seed.csv",index=False)
    groups=runs.groupby(["duration","lag"])
    summary=groups[["a_hat","D_hat","tau_hat","drift_rmse","second_rmse","eligible_bins","variance","acf_at_one"]].agg(["mean","std"])
    summary.columns=["_".join(v) for v in summary.columns]
    summary.to_csv(OUT/"summary.csv")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18})
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    ax[0,0].plot(np.arange(1001)*DT,paths[0,:1001],lw=.9,color="#177b78")
    ax[0,0].set(title="A   One stationary trajectory",xlabel="Time (simulation units)",ylabel="State x")
    ax[0,1].hist(paths.ravel(),bins=80,density=True,color="#8bc8bd",label="All paths")
    xx=np.linspace(-3,3,200);ax[0,1].plot(xx,norm.pdf(xx,scale=S),color="#1b344a",label="Exact Gaussian")
    ax[0,1].set(title="B   Stationary distribution",xlabel="State x",ylabel="Density");ax[0,1].legend()
    for a,col,label in zip(ax[1],["drift","second"],["Mean increment / lag","Mean squared increment / (2 lag)"]):
        for lag,color in [(.02,"#116f67"),(1.,"#a54816")]:
            sub=b[(b.duration==1000)&(b.lag==lag)&b.eligible]
            g=sub.groupby("bin_id"); avg=g[[col,col+"_truth","xmean"]].mean()
            se=g[col].sem()*t.ppf(.975,g.size()-1)
            a.plot(avg.xmean,avg[col+"_truth"],color=color,lw=1.7)
            a.errorbar(avg.xmean,avg[col],yerr=se,fmt=".",color=color,label=f"Lag {lag:g}",capsize=2)
        a.set(title=("C   Conditional drift" if col=="drift" else "D   Raw conditional second moment"),
              xlabel="Starting state x",ylabel=label);a.legend()
    fig.suptitle("Single-well OU calibration | exact targets and measured moments",fontsize=15)
    fig.savefig(OUT/"ou_recovery.png",dpi=150);plt.close(fig)
    print(summary.round(5).to_string())

if __name__=="__main__":
    main()
