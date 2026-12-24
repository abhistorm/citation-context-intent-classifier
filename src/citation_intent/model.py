"""Softmax (multinomial logistic) regression from scratch in NumPy,
trained with Adam. Includes an analytic gradient and a numerical
gradient checker used by the test-suite."""
from __future__ import annotations
import numpy as np

def softmax(Z):
    Z=Z-np.max(Z,axis=1,keepdims=True)
    E=np.exp(Z); return E/np.sum(E,axis=1,keepdims=True)

class SoftmaxRegression:
    def __init__(self, n_features, n_classes, l2=1e-4, seed=0):
        rng=np.random.default_rng(seed)
        self.W=rng.normal(0,0.01,size=(n_features,n_classes))
        self.b=np.zeros(n_classes)
        self.l2=l2; self.history=[]
    def logits(self,X): return X@self.W+self.b
    def predict_proba(self,X): return softmax(self.logits(X))
    def predict(self,X): return np.argmax(self.logits(X),axis=1)
    def loss_and_grad(self,X,y,sample_weight=None):
        n=X.shape[0]
        P=softmax(self.logits(X))
        eps=1e-12
        w=np.ones(n) if sample_weight is None else np.asarray(sample_weight,dtype=float)
        w=w/w.sum()*n
        loss=-np.sum(w*np.log(P[np.arange(n),y]+eps))/n + 0.5*self.l2*np.sum(self.W**2)
        G=P.copy(); G[np.arange(n),y]-=1.0
        G*= (w/n)[:,None]
        dW=X.T@G + self.l2*self.W
        db=G.sum(axis=0)
        return float(loss), dW, db
    def loss(self,X,y): return self.loss_and_grad(X,y)[0]
    def fit(self,X,y,X_val=None,y_val=None,epochs=60,batch_size=128,lr=0.05,
            class_weight=None,seed=0,verbose=False):
        rng=np.random.default_rng(seed); n=X.shape[0]
        sw=None
        if class_weight is not None:
            sw=np.array([class_weight[c] for c in y],dtype=float)
        mW=np.zeros_like(self.W); vW=np.zeros_like(self.W)
        mb=np.zeros_like(self.b); vb=np.zeros_like(self.b)
        b1,b2,eps=0.9,0.999,1e-8; t=0
        for epoch in range(epochs):
            order=rng.permutation(n)
            for s in range(0,n,batch_size):
                idx=order[s:s+batch_size]; t+=1
                _,dW,db=self.loss_and_grad(X[idx],y[idx],
                        None if sw is None else sw[idx])
                mW=b1*mW+(1-b1)*dW; vW=b2*vW+(1-b2)*dW**2
                mb=b1*mb+(1-b1)*db; vb=b2*vb+(1-b2)*db**2
                self.W-=lr*(mW/(1-b1**t))/(np.sqrt(vW/(1-b2**t))+eps)
                self.b-=lr*(mb/(1-b1**t))/(np.sqrt(vb/(1-b2**t))+eps)
            rec={"epoch":epoch+1,"train_loss":self.loss(X,y),
                 "train_acc":float(np.mean(self.predict(X)==y))}
            if X_val is not None:
                rec["val_loss"]=self.loss(X_val,y_val)
                rec["val_acc"]=float(np.mean(self.predict(X_val)==y_val))
            self.history.append(rec)
            if verbose: print(rec)
        return self
    def top_features(self,feature_names,class_idx,k=10):
        order=np.argsort(-self.W[:,class_idx])[:k]
        return [(feature_names[i],float(self.W[i,class_idx])) for i in order]

def gradient_check(model,X,y,eps=1e-5,n_checks=12,seed=1):
    """Max relative error between analytic and numerical gradients."""
    rng=np.random.default_rng(seed)
    _,dW,db=model.loss_and_grad(X,y); worst=0.0
    for _ in range(n_checks):
        i=rng.integers(model.W.shape[0]); j=rng.integers(model.W.shape[1])
        orig=model.W[i,j]
        model.W[i,j]=orig+eps; lp=model.loss(X,y)
        model.W[i,j]=orig-eps; lm=model.loss(X,y)
        model.W[i,j]=orig
        num=(lp-lm)/(2*eps); ana=dW[i,j]
        worst=max(worst,abs(num-ana)/max(1e-8,abs(num)+abs(ana)))
    for j in range(model.b.shape[0]):
        orig=model.b[j]
        model.b[j]=orig+eps; lp=model.loss(X,y)
        model.b[j]=orig-eps; lm=model.loss(X,y)
        model.b[j]=orig
        num=(lp-lm)/(2*eps); ana=db[j]
        worst=max(worst,abs(num-ana)/max(1e-8,abs(num)+abs(ana)))
    return worst
