import streamlit as st
from benchmark import evaluate
from bandits import simulate
st.set_page_config(page_title='Statistical learning lab',layout='wide');st.title('Statistical learning lab')
a,b=st.tabs(['Classification','Bandit experiment'])
with a:
    st.caption('Wisconsin diagnostic breast cancer dataset · malignant is positive · educational, not clinical')
    @st.cache_data
    def bench():return evaluate()
    if st.button('Run classification benchmark'):
        scores,curves,matrices=bench();st.dataframe(scores)
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots();ax.plot([0,1],[0,1],'--')
        for model,(fpr,tpr) in curves.items():ax.plot(fpr,tpr,label=model)
        ax.legend();ax.set(xlabel='False positive rate',ylabel='True positive rate');st.pyplot(fig);plt.close(fig)
        st.write('Confusion matrices (rows true, columns predicted)',{k:v.tolist() for k,v in matrices.items()})
with b:
    n=st.slider('Rounds',100,2000,1000,100);r=st.slider('Replications',5,30,15,5)
    if st.button('Simulate ad selection'):
        data=simulate(rounds=n,repetitions=r);st.line_chart(data);st.dataframe(data.tail(1));st.caption('Simulated rewards; no real advertiser records.')
