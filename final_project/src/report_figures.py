import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
"""Report figures from reports/evaluation_all.csv and the observations (run after evaluate.py).
Usage (from final_project/):  python src/report_figures.py"""
from pathlib import Path
FP = Path(__file__).resolve().parents[1]
R = str(FP / "reports") + "/"
O = R
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
d=pd.read_csv(R+"evaluation_all.csv")
def g(n): 
    if n.startswith("main_s") and "off" not in n: return "main"
    return n
d = d.copy()
d["g"]=d.system.map(g)
def val(sys,sc,m="reward per beat"):
    x=d[(d.g==sys)&(d.scenario==sc)][m]; return x.mean(), (x.std() if len(x)>1 else 0), x.values
# 1 baselines
systems=[("W1 rules: any alert (OR)","rules: OR"),("W1 rules: majority vote","rules: majority"),("W1 centralized random forest","central. RF"),
 ("main","MARL (3 seeds)"),("abl_heuristic_detectors_s42","rule detectors +\nlearned coordinator"),("robust_spam_train_s42","MARL, adversarial\ntraining")]
cols=["#b8bec7","#9aa1ab","#5c6f82","#d62728","#f28e8e","#7a1f1f"]
fig,axes=plt.subplots(1,4,figsize=(16,3.9))
for ax,(sc,m,t) in zip(axes,[("mitbih_test","reward per beat","new patients: reward / beat"),("incart_test","reward per beat","new hospital: reward / beat"),
                              ("mitbih_test","sensitivity","new patients: sensitivity"),("mitbih_test","PPV","new patients: PPV")]):
    for k,(s,l) in enumerate(systems):
        mu,sd,v=val(s,sc,m); ax.bar(k,mu,yerr=sd,color=cols[k],capsize=3,edgecolor="white")
        if len(v)>1: ax.scatter([k]*len(v),v,color="black",s=10,zorder=3)
        ax.text(k,mu+(0.004 if "reward" in m else 0.02),f"{mu:.3f}" if "reward" in m else f"{mu:.2f}",ha="center",fontsize=7)
    ax.set_xticks(range(len(systems)),[l for _,l in systems],rotation=60,fontsize=7.5,ha="right"); ax.set_title(t,fontsize=9.5); ax.axhline(0,color="k",lw=.6); ax.grid(axis="y",alpha=.3)
fig.tight_layout(); fig.savefig(O+"baselines.png",dpi=200); plt.close(fig)
# 2 ablations
abl=[("main","full system (3 seeds)"),("abl_rule_coordinator_s42","rule coordinator"),("abl_heuristic_detectors_s42","rule detectors"),("abl_linear_q_s42","linear Q (no deep nets)"),
 ("abl_no_cnn_sensor_s42","no CNN sensor"),("abl_no_vae_latent_s42","no VAE latent"),("abl_no_gan_s42","no GAN"),("abl_no_learner_s42","no learner"),("abl_individual_reward_s42","individual reward")]
fig,axes=plt.subplots(1,2,figsize=(13,3.9),sharey=True)
for ax,sc,t in zip(axes,["mitbih_test","incart_test"],["new patients (MIT-BIH test)","new hospital (INCART test)"]):
    for k,(s,l) in enumerate(abl):
        mu,sd,v=val(s,sc); ax.barh(k,mu,xerr=sd,color="#d62728" if k==0 else "#8aa0b8",capsize=3)
        ax.text(mu+0.003 if mu>=0 else mu-0.003,k,f"{mu:+.3f}",va="center",ha="left" if mu>=0 else "right",fontsize=8)
    ax.set_yticks(range(len(abl)),[l for _,l in abl]); ax.invert_yaxis(); ax.axvline(0,color="k",lw=.6); ax.set_title(t); ax.set_xlabel("team reward per beat"); ax.grid(axis="x",alpha=.3)
fig.tight_layout(); fig.savefig(O+"ablations.png",dpi=200); plt.close(fig)
# 3 scalability
sc_rows=[("scale_K4_s42","K=4, B=1"),("main","K=8, B=2"),("scale_K16_s42","K=16, B=4"),("scale_K16_B2_s42","K=16, B=2")]
fig,axes=plt.subplots(1,3,figsize=(13,3.5))
for ax,m in zip(axes,["reward per beat","sensitivity","false escalations / patient-hour"]):
    for j,(sc,c) in enumerate([("mitbih_test","#1f77b4"),("incart_test","#d62728")]):
        vs=[val(s,sc,m)[0] for s,_ in sc_rows]; ax.plot(range(4),vs,"o-",color=c,label=sc.replace("_"," "))
    ax.set_xticks(range(4),[l for _,l in sc_rows],fontsize=8); ax.set_title(m); ax.grid(alpha=.3)
axes[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(O+"scalability.png",dpi=200); plt.close(fig)
# 4 robustness
scen=["mitbih_test","mitbih_shift","gan_edge","spam","liar","dead","incart_test"]
lab=["clean","device\nshift","GAN edge\ncases","spam\nsensor","inverted\nsensor","dead CNN\nsensor","new\nhospital"]
rs=[("W1 rules: any alert (OR)","rules: OR","#9aa1ab"),("W1 centralized random forest","central. RF","#5c6f82"),("main","MARL (3 seeds)","#d62728"),("robust_spam_train_s42","MARL, adversarial training","#7a1f1f")]
fig,ax=plt.subplots(figsize=(13,3.8)); wbar=0.2
for k,(s,l,c) in enumerate(rs):
    ax.bar(np.arange(7)+(k-1.5)*wbar,[val(s,x)[0] for x in scen],wbar,color=c,label=l)
ax.set_xticks(range(7),lab); ax.axhline(0,color="k",lw=.6); ax.set_ylabel("team reward per beat"); ax.legend(frameon=False,ncol=4,fontsize=8); ax.grid(axis="y",alpha=.3)
fig.tight_layout(); fig.savefig(O+"robustness.png",dpi=200); plt.close(fig)
# 5 mutual adaptation
ma=pd.read_csv(R+"mutual_adaptation.csv")
fig,axes=plt.subplots(1,2,figsize=(12,3.4))
axes[0].plot(ma.episode,ma.PPV,"o-",color="k",label="PPV"); axes[0].plot(ma.episode,ma.sensitivity,"s--",color="#d62728",label="sensitivity")
axes[0].plot(ma.episode,ma.PPV.rolling(5,min_periods=1).mean(),color="gray",lw=2,alpha=.6,label="PPV, 5-episode mean"); axes[0].legend(frameon=False,fontsize=8); axes[0].set_title("Online learning with a spamming novelty sensor")
axes[1].plot(ma.episode,ma["novelty-only escalated (%)"],"o-",color="#e0a800",label="novelty only"); axes[1].plot(ma.episode,ma["morph-only escalated (%)"],"o-",color="#d62728",label="morphology only")
axes[1].legend(frameon=False,fontsize=8); axes[1].set_title("Coordinator: % escalated given a single alert")
for a in axes: a.set_xlabel("episode"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(O+"mutual_adaptation.png",dpi=200); plt.close(fig)
# 6 trust bars (test)
x=d[(d.g=="main")&(d.scenario=="mitbih_test")]
pats=[(0,"none"),(1,"morph"),(2,"rhythm"),(4,"novelty"),(3,"morph+rhythm"),(5,"morph+novelty"),(6,"rhythm+novelty"),(7,"all three")]
fig,ax=plt.subplots(figsize=(8,3.2))
mu=[x[f"pattern{k} escalated (%)"].mean() for k,_ in pats]; n=[x[f"pattern{k} n"].mean() for k,_ in pats]
ax.bar(range(8),mu,color=["#ccc","#d62728","#1f77b4","#e0a800","#9467bd","#c06060","#5aa","#333"])
for k,(m_,nn) in enumerate(zip(mu,n)): ax.text(k,m_+1.5,f"{m_:.0f}%\n(n={nn:,.0f})",ha="center",fontsize=7)
ax.set_xticks(range(8),[l for _,l in pats],fontsize=8,rotation=20); ax.set_ylabel("% escalated"); ax.set_ylim(0,110); ax.set_title("Learned trust: escalation probability by alert pattern (MIT-BIH test, 3 seeds)")
fig.tight_layout(); fig.savefig(O+"trust.png",dpi=200); plt.close(fig)
# 7 domain shift of the sensors
from environment.ward import Hospital
D = str(FP / "data") + "/"
hs={"MIT-BIH test":Hospital(D+"obs_mitbih.npz","test"),"INCART test":Hospital(D+"obs_incart.npz","test")}
fig,axes=plt.subplots(1,3,figsize=(14,3.4))
for name,h in hs.items():
    ls="-" if "MIT" in name else "--"
    for lab,c in [(0,"#1f77b4"),(1,"#d62728")]:
        m=h.label==lab
        axes[0].hist(h.morph[m,0],bins=60,range=(-12,12),histtype="step",density=True,ls=ls,color=c,label=f"{name}, {'abnormal' if lab else 'normal'}")
        axes[1].hist(h.rhythm[m,0],bins=60,range=(0.3,1.6),histtype="step",density=True,ls=ls,color=c)
        axes[2].hist(h.novelty[m,0],bins=60,range=(1,8),histtype="step",density=True,ls=ls,color=c)
for a,t in zip(axes,["morphology sensor: W2 CNN logit","rhythm sensor: prematurity","novelty sensor: log VAE score"]): a.set_title(t); a.grid(alpha=.3)
axes[0].legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig(O+"sensor_shift.png",dpi=200); plt.close(fig)
print("Saved report figures to", R)
