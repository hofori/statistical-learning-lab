"""Simulated Bernoulli bandits with cumulative pseudo-regret."""
import numpy as np
import pandas as pd

def simulate(probs=(.03,.05,.08,.12,.15,.04,.06,.10,.02,.09),rounds=1000,repetitions=30,seed=42):
    p=np.asarray(probs,float)
    if p.ndim!=1 or len(p)<2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or rounds<1 or repetitions<1: raise ValueError('Invalid bandit parameters')
    rng=np.random.default_rng(seed);k=len(p);totals={}
    for policy in ('Random','UCB1','Thompson'):
        regrets=[]
        for _ in range(repetitions):
            n=np.zeros(k);s=np.zeros(k);reg=[]
            for t in range(rounds):
                if policy=='Random': arm=rng.integers(k)
                elif policy=='Thompson': arm=np.argmax(rng.beta(s+1,n-s+1))
                elif t<k: arm=t
                else: arm=np.argmax(s/n+np.sqrt(2*np.log(t+1)/n))
                n[arm]+=1;s[arm]+=int(rng.random()<p[arm]);reg.append(p.max()-p[arm])
            regrets.append(np.cumsum(reg))
        totals[policy]=np.mean(regrets,axis=0)
    return pd.DataFrame(totals,index=pd.RangeIndex(1,rounds+1,name='round'))
if __name__=='__main__':
    from pathlib import Path
    import matplotlib.pyplot as plt
    out=Path('results');out.mkdir(exist_ok=True);data=simulate();data.to_csv(out/'bandit_regret.csv');ax=data.plot(title='Mean cumulative pseudo-regret',figsize=(8,4));ax.set_ylabel('Pseudo-regret');ax.figure.tight_layout();ax.figure.savefig(out/'bandit_regret.png',dpi=150);plt.close(ax.figure);print(data.iloc[-1])
