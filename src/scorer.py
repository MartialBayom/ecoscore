import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from typing import List, Dict


def load_esg_reports() -> pd.DataFrame:
    reports = pd.DataFrame({
        'company': ['Compagnie A', 'Compagnie B', 'Compagnie C', 'Compagnie D'],
        'text': [
            'Rapport sur la réduction des émissions de CO2, gouvernance responsable et diversité.',
            'Stratégie énergétique, gestion des déchets et engagement social.',
            'Objectifs climat, transparence et formation des employés.',
            'Investissement dans les renouvelables, politique sociale et conformité.'
        ]
    })
    return reports


def compute_tfidf_scores(reports: pd.DataFrame) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(stop_words='french')
    vectorizer.fit(reports['text'])
    term_scores = {'émissions':2, 'gouvernance':2, 'diversité':1.5, 'énergie':1.5, 'déchets':1.5, 'social':1.5, 'climat':2, 'transparence':1.5, 'renouvelables':2, 'conformité':1.5}
    reports['tfidf_score'] = reports['text'].apply(lambda text: sum(weight for term, weight in term_scores.items() if term in text.lower()))
    return reports


def compute_sentence_scores(reports: pd.DataFrame, model_name: str='all-MiniLM-L6-v2') -> pd.DataFrame:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(reports['text'].tolist())
    reports['st_score'] = np.linalg.norm(embeddings, axis=1)
    reports['normalized_st_score'] = (reports['st_score'] - reports['st_score'].min()) / (reports['st_score'].max() - reports['st_score'].min()) * 10
    return reports


def compute_final_score(reports: pd.DataFrame) -> pd.DataFrame:
    reports['final_esg_score'] = (reports['tfidf_score'] + reports['normalized_st_score']) / 2
    return reports