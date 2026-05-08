import streamlit as st
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.scorer import load_esg_reports, compute_tfidf_scores, compute_sentence_scores, compute_final_score
import plotly.express as px

st.title("EcoScore - Scoring ESG")

reports = load_esg_reports()
reports = compute_tfidf_scores(reports)
reports = compute_sentence_scores(reports)
reports = compute_final_score(reports)

st.header("Scores ESG")
st.dataframe(reports[['company','final_esg_score']])

fig = px.bar(reports, x='company', y='final_esg_score', title='Score ESG final')
st.plotly_chart(fig)

st.header("Détails des scores")
st.dataframe(reports[['company','tfidf_score','normalized_st_score']])