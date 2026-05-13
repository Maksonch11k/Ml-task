import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_predict

class FeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X, y=None):
        df = pd.DataFrame() 
        start_year = pd.to_numeric(X['startYear'], errors='coerce')
        df['age'] = (2024 - start_year).clip(lower=0).fillna(10) 
        df['runtime'] = pd.to_numeric(X['runtimeMinutes'], errors='coerce')
        
        num_votes = pd.to_numeric(X['numVotes'], errors='coerce').fillna(0)
        df['votes_log'] = np.log1p(num_votes)
        cash = pd.to_numeric(X['Cash'], errors='coerce').fillna(0)
        df['cash_log'] = np.log1p(cash)
        df['votes_per_year'] = df['votes_log'] / (df['age'] + 1)
        
        df['titleType'] = X['titleType'].fillna('missing').astype(str)
        df['genres'] = X['genres'].fillna('missing').str.replace(',', ' ')
        df['director_prof'] = X['MainDirectorPrimaryProfession'].fillna('missing').astype(str)
        
        df['isAdult'] = X['isAdult'].astype(str).str.lower().map({'true': '1', '1': '1'}).fillna('0')
        d = X['mainDirector'].fillna('dir')
        w = X['mainWriter'].fillna('writ')
        df['is_auteur'] = (d == w).astype(int).astype(str)
        
        
        return df.replace([np.inf, -np.inf], np.nan)

def solution(train, test):
    y = train['averageRating'].values
    ext = FeatureExtractor()
    tr_f = ext.transform(train)
    te_f = ext.transform(test)
    
    num_cols = ['age', 'runtime', 'votes_log', 'cash_log', 'votes_per_year']
    num_p = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('sc', StandardScaler())
    ])
    tr_num = num_p.fit_transform(tr_f[num_cols])
    te_num = num_p.transform(te_f[num_cols])
    
    cat_p = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['titleType', 'isAdult', 'is_auteur']),
        ('prof', OneHotEncoder(handle_unknown='ignore', min_frequency=20), ['director_prof']),
        ('txt', TfidfVectorizer(max_features=100), 'genres')
    ])
    tr_cat = cat_p.fit_transform(tr_f)
    te_cat = cat_p.transform(te_f)
    
    knn_m = KNeighborsRegressor(n_neighbors=25, weights='distance', metric='manhattan')
    m_oof = cross_val_predict(knn_m, tr_num, y, cv=5)
    knn_m.fit(tr_num, y)
    m_test = knn_m.predict(te_num)
    
    knn_e = KNeighborsRegressor(n_neighbors=25, weights='distance', metric='euclidean')
    e_oof = cross_val_predict(knn_e, tr_num, y, cv=5)
    knn_e.fit(tr_num, y)
    e_test = knn_e.predict(te_num)
    oof = (m_oof + e_oof) / 2.0
    test_preds = (m_test + e_test) / 2.0
    res = y - oof
    
    oof_mean = np.mean(oof)
    oof_std = np.std(oof)
    oof_sc = ((oof - oof_mean) / oof_std).reshape(-1, 1)
    test_sc = ((test_preds - oof_mean) / oof_std).reshape(-1, 1)
    
    sp = __import__('scipy.sparse', fromlist=['hstack'])
    tr_final = sp.hstack([tr_num, oof_sc, tr_cat])
    te_final = sp.hstack([te_num, test_sc, te_cat])
    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(tr_final, res) 
    final = test_preds + ridge.predict(te_final)
    
    return np.clip(final, 1.0, 10.0)

if __name__ == '__main__':
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    preds = solution(train_df, test_df)
    np.savetxt('sub.txt', preds, fmt='%.5f')