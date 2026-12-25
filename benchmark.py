"""Leakage-safe classification benchmark with optional local sentiment/churn data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer,make_column_selector
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,confusion_matrix,roc_curve

def data_models(task='cancer',csv=None):
    if task=='cancer':
        d=load_breast_cancer(as_frame=True);X=d.data;y=(d.target==0).astype(int)
        models={'Baseline':DummyClassifier(strategy='prior'),'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),'KNN':make_pipeline(StandardScaler(),KNeighborsClassifier()),'RBF SVM':make_pipeline(StandardScaler(),SVC(probability=True,random_state=42)),'Random forest':RandomForestClassifier(n_estimators=100,random_state=42)}
    elif task=='sentiment':
        if csv is None: raise ValueError('Supply TSV with Review and Liked columns')
        d=pd.read_csv(csv,sep='	');X=d.Review.fillna('').astype(str);y=d.Liked.astype(int)
        models={'Baseline':DummyClassifier(strategy='prior'),'Multinomial NB':make_pipeline(CountVectorizer(ngram_range=(1,2),max_features=5000),MultinomialNB()),'Logistic':make_pipeline(CountVectorizer(ngram_range=(1,2),max_features=5000),LogisticRegression(max_iter=1000))}
    elif task=='churn':
        if csv is None: raise ValueError('Supply CSV with Exited and predictors')
        d=pd.read_csv(csv);y=d.Exited.astype(int);X=d.drop(columns=['Exited','RowNumber','CustomerId','Surname'],errors='ignore')
        def pre():return ColumnTransformer([('num',StandardScaler(),make_column_selector(dtype_include=np.number)),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),make_column_selector(dtype_exclude=np.number))])
        models={'Baseline':DummyClassifier(strategy='prior'),'Logistic':make_pipeline(pre(),LogisticRegression(max_iter=2000)),'MLP':make_pipeline(pre(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=250,early_stopping=True,random_state=42))}
    else: raise ValueError(task)
    if set(np.unique(y))!={0,1}: raise ValueError('Binary labels 0 and 1 required')
    return X,y,models

def evaluate(task='cancer',csv=None,seed=42):
    X,y,models=data_models(task,csv);Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=seed);folds=StratifiedKFold(5,shuffle=True,random_state=seed);rows=[];curves={};matrices={}
    for name,m in models.items():
        cv=cross_validate(m,Xtr,ytr,cv=folds,scoring=['roc_auc','f1'],error_score='raise');m.fit(Xtr,ytr);p=m.predict_proba(Xte)[:,1];pred=m.predict(Xte)
        rows.append({'model':name,'cv_auc_mean':np.mean(cv['test_roc_auc']),'cv_auc_sd':np.std(cv['test_roc_auc'],ddof=1),'test_auc':roc_auc_score(yte,p),'test_f1':f1_score(yte,pred,zero_division=0),'test_accuracy':accuracy_score(yte,pred)})
        curves[name]=roc_curve(yte,p)[:2];matrices[name]=confusion_matrix(yte,pred,labels=[0,1])
    return pd.DataFrame(rows).set_index('model'),curves,matrices

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['cancer','sentiment','churn'],default='cancer');p.add_argument('--csv');p.add_argument('--output',default='results');a=p.parse_args();scores,curves,_=evaluate(a.task,a.csv);out=Path(a.output);out.mkdir(exist_ok=True,parents=True);scores.to_csv(out/f'{a.task}_metrics.csv');print(scores.round(3))
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'--',color='gray')
    for label,(fpr,tpr) in curves.items(): ax.plot(fpr,tpr,label=label)
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{a.task.title()} — held-out ROC');ax.legend();fig.tight_layout();fig.savefig(out/f'{a.task}_roc.png',dpi=150);plt.close(fig)
if __name__=='__main__': main()
