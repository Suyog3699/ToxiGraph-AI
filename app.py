"""Streamlit research interface; run from the project root."""
from pathlib import Path
import pandas as pd
import streamlit as st
from rdkit.Chem import Draw, Descriptors
from src.predict import load_model, predict, explain
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ToxiGraph AI',page_icon='🧪',layout='wide')
st.markdown('''<style>.block-container{max-width:1200px;padding-top:2rem} [data-testid="stMetric"]{border:1px solid #64748b55;border-radius:12px;padding:14px}</style>''',unsafe_allow_html=True)
st.title('ToxiGraph AI')
st.caption('MOLECULAR INFORMATICS  /  EXPLAINABLE MACHINE LEARNING  /  TOX21')
st.markdown('Predict **SR-MMP assay activity** from molecular structure and explore how models generalize to unseen scaffolds.')
@st.cache_resource
def get_model():
    return load_model()
with st.sidebar:
    st.header('Research workspace')
    st.metric('Eligible molecules','5,694')
    st.metric('RDKit descriptors','217')
    st.caption('Traditional ML · descriptor-based · scaffold-aware')
    st.warning('Research use only. Not a clinical toxicity or drug safety assessment.')
    st.markdown('[Tox21 dataset](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz)')
prediction,results,method=st.tabs(['Molecule prediction','Model performance','Methodology'])
with prediction:
    try:
        bundle=get_model()
    except Exception as exc:
        bundle=None; st.error(f'Model unavailable: {exc}. Run python -m src.train first.')
    if bundle:
        st.caption(f"Deployed model: {bundle['model_name']} · selected by scaffold validation AP")
        example=st.selectbox('Example molecule',['Custom','Aspirin','Caffeine','Ethanol'])
        examples={'Custom':'','Aspirin':'CC(=O)Oc1ccccc1C(=O)O','Caffeine':'Cn1c(=O)c2c(ncn2C)n(C)c1=O','Ethanol':'CCO'}
        with st.form('molecule'):
            smiles=st.text_input('Molecular SMILES',value=examples[example],key='smiles_'+example)
            submitted=st.form_submit_button('Analyze molecule',type='primary')
        if submitted:
            try:
                r=predict(smiles.strip(),bundle)
                a,b=st.columns([1,2]); a.image(Draw.MolToImage(r['mol'],size=(420,300))); a.code(r['canonical'])
                with b:
                    c,d,e=st.columns(3); c.metric('Predicted activity','Active' if r['active'] else 'Inactive'); d.metric('Model score',f"{r['score']:.3f}"); e.metric('Decision threshold',f"{bundle['threshold']:.2f}")
                    st.progress(r['score']); st.caption('Uncalibrated model score, not a probability of human toxicity.')
                    st.write('Training scaffold:', 'Seen' if r['seen'] else 'Unseen')
                    st.write('Scaffold:',r['scaffold'] or '(acyclic / empty scaffold)')
                    if r['outside']: st.warning(f"{len(r['outside'])} selected descriptors fall outside training ranges.")
                    st.caption('Scaffold membership and descriptor ranges are limited applicability checks, not guarantees of reliability.')
                st.subheader('Molecular properties')
                a,b,c,d=st.columns(4); a.metric('Molecular weight',f"{Descriptors.MolWt(r['mol']):.2f}"); b.metric('LogP',f"{Descriptors.MolLogP(r['mol']):.2f}"); c.metric('TPSA',f"{Descriptors.TPSA(r['mol']):.2f}"); d.metric('H-bond donors',Descriptors.NumHDonors(r['mol']))
                st.subheader('Model explanation'); importance,label=explain(r,bundle); st.caption(label); st.bar_chart(importance)
                with st.expander('Selected molecular descriptors'): st.dataframe(r['frame'].T.rename(columns={0:'Value'}))
            except Exception as exc: st.error(str(exc))
with results:
    st.subheader('Held-out test performance')
    p=ROOT/'results/final_test.csv'
    if p.exists():
        df=pd.read_csv(p); st.dataframe(df,hide_index=True); st.bar_chart(df.pivot(index='model',columns='split',values='AP')); st.download_button('Download test results',p.read_bytes(),'final_test.csv')
    else: st.info('Run training to generate held-out results.')
    st.subheader('Original class weighting experiments (validation)')
    st.dataframe(pd.read_csv(ROOT/'results/descriptor_class_weighting_validation.csv'),hide_index=True)
    for name in ['random_baseline_comparison.png','scaffold_baseline_comparison.png','combined_performance_drop.png']:
        st.image(str(ROOT/'figures'/name))
with method:
    st.markdown('''### Experimental design
- Tox21 SR-MMP: 4,797 inactive and 897 active eligible molecules.
- Original random and Bemis–Murcko scaffold assignments: 4,555 training, 569 validation, 570 test each.
- Training-only variance and correlation filtering (0.90); scaling for logistic regression only.
- Small hyperparameter and weighting search; average precision selects configurations, MCC selects thresholds on validation.
- The scaffold-validation winner is deployed without refitting on test data.
### Limitations
Single split per protocol; different class prevalence; acyclic compounds grouped in training; descriptor failures excluded; no clinical validation or calibrated uncertainty. Descriptor ranges do not measure chemical similarity. Original notebook figures may differ from retraining because of RDKit version and tuning.''')
