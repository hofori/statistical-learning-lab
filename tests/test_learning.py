from benchmark import data_models,evaluate
from bandits import simulate

def test_binary_labels():
    X,y,m=data_models();assert len(X)==len(y) and set(y)=={0,1}

def test_benchmark():
    s,_,m=evaluate();assert s.test_auc.between(0,1).all() and len(m)==5

def test_bandits():
    a=simulate(rounds=30,repetitions=3);b=simulate(rounds=30,repetitions=3);assert a.equals(b) and (a.diff().iloc[1:]>=-1e-12).all().all()
