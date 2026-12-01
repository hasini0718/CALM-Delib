"""Temperature calibration, rank preference targets, and lightweight offline control."""
import json
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import pickle

class TemperatureCalibrator:
    def __init__(self,T=1.):self.T=float(T)
    def __call__(self,p):return float(expit(logit(np.clip(p,1e-5,1-1e-5))/self.T))
    def fit(self,confidence,labels):
        x=logit(np.clip(np.asarray(confidence,dtype=float),1e-5,1-1e-5))
        y=np.asarray(labels,dtype=float)
        if len(x)<2:raise ValueError('Need >=2 calibration samples')
        def loss(logT):
            p=np.clip(expit(x/np.exp(logT)),1e-6,1-1e-6)
            return float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean())
        self.T=float(np.exp(minimize_scalar(loss,bounds=(-3,3),method='bounded').x))
        return self
    def save(self,path):
        with open(path,'w') as f:json.dump({'temperature':self.T},f,indent=2)
    @classmethod
    def load(cls,path):
        with open(path) as f:return cls(json.load(f)['temperature'])

def ece(prob,labels,bins=10):
    p=np.asarray(prob,dtype=float);y=np.asarray(labels,dtype=float)
    if not len(p):return float('nan')
    edges=np.linspace(0,1,bins+1);value=0.
    for i in range(bins):
        mask=(p>=edges[i]) & ((p<=edges[i+1]) if i==bins-1 else (p<edges[i+1]))
        if mask.any():value+=mask.mean()*abs(p[mask].mean()-y[mask].mean())
    return float(value)

def brier(prob,labels):return float(np.mean((np.asarray(prob)-np.asarray(labels))**2))

def soft_rank_advantages(rewards,tau=1.):
    """Rank-centered normal scores; stable for ties and small action sets."""
    rewards=np.asarray(rewards,dtype=float)
    k=len(rewards)
    if k<=1:return np.zeros(k)
    ranks=rankdata(rewards,method='average')
    probs=np.clip(((ranks-.5)/k)**tau,1e-5,1-1e-5)
    z=norm.ppf(probs)
    return (z-z.mean())/(z.std()+1e-8)

class Controller:
    """A compact SFT + rank-preference-weighted offline controller (SoftRankPO-style proxy).

    NOT the paper's exact KL-regularized SoftRankPO implementation.
    This policy is trained from counterfactual cached-round approximations.
    """
    actions=('STOP','CONTINUE','VERIFY')
    def __init__(self,seed=42):
        self.scale=StandardScaler()
        self.model=MLPClassifier(hidden_layer_sizes=(32,32),random_state=seed,max_iter=500,early_stopping=False)
    def fit(self,X,action_rewards,tau=1.):
        X=np.asarray(X,dtype=float);R=np.asarray(action_rewards,dtype=float)
        if X.ndim!=2 or X.shape[1]!=4 or R.shape!=(len(X),3):raise ValueError('Expected features [n,4] and rewards [n,3]')
        advantages=np.asarray([soft_rank_advantages(r,tau) for r in R])
        # Preference SFT is a transparent inexpensive approximation to rank-policy training.
        # Relative rank (not reward magnitude) chooses oracle action.
        labels=advantages.argmax(axis=1)
        if len(np.unique(labels))<2:raise ValueError('Need at least two preferred actions; collect more diverse states')
        self.model.fit(self.scale.fit_transform(X),labels)
        return self
    def predict(self,features):
        idx=int(self.model.predict(self.scale.transform(np.asarray(features).reshape(1,-1)))[0])
        return self.actions[idx]
    def save(self,path):
        with open(path,'wb') as f:pickle.dump(self,f)
    @staticmethod
    def load(path):
        with open(path,'rb') as f:obj=pickle.load(f)
        if not isinstance(obj,Controller):raise ValueError('Invalid checkpoint')
        return obj
