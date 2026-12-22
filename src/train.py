from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score,GridSearchCV,RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.data import ROOT
from src.features import build_features
from src.segments import fit_segments

def train_all(clean):
    seg,profile,seg_scores,seg_scaler,seg_model=fit_segments(clean)
    clean=clean.merge(seg[['customer_id','segment']],on='customer_id',how='left')
    profile=profile.merge(clean.groupby('segment').refund_requested.mean().rename('order_level_refund_rate').reset_index(),on='segment',how='left')
    profile.to_csv(ROOT/'data/processed/segment_profiles.csv',index=False)
    seg_scores.to_csv(ROOT/'data/processed/segment_selection.csv',index=False)
    clean.to_csv(ROOT/'data/processed/orders_model.csv',index=False)
    f=build_features(clean)
    y=f.pop('refund_requested'); X=f.drop(columns=['order_id','customer_id','order_date','city','membership_level'],errors='ignore')
    X=X.select_dtypes(include=[np.number]).copy(); X=X.replace([np.inf,-np.inf],np.nan)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    joblib.dump({'columns':list(X.columns),'imputer':SimpleImputer(strategy='median').fit(X_train),'scaler':StandardScaler().fit(SimpleImputer(strategy='median').fit_transform(X_train))},ROOT/'models/preprocessor.pkl')
    # Baseline and candidate models use train-only preprocessing through pipelines.
    lr=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000,class_weight='balanced'))])
    rf=Pipeline([('impute',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=80,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1,oob_score=True))])
    pos=max(1,int((y_train==1).sum())); neg=max(1,int((y_train==0).sum()))
    xgb=Pipeline([('impute',SimpleImputer(strategy='median')),('model',XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=2,scale_pos_weight=neg/pos,eval_metric='logloss',random_state=42,n_jobs=2))])
    cv=StratifiedKFold(5,shuffle=True,random_state=42); results=[]; fitted={}
    for name,pipe in [('Logistic Regression',lr),('Random Forest',rf),('XGBoost',xgb)]:
        scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
        pipe.fit(X_train,y_train); pred=pipe.predict_proba(X_test)[:,1]; lab=(pred>=.5).astype(int)
        results.append({'model':name,'precision':precision_score(y_test,lab,zero_division=0),'recall':recall_score(y_test,lab,zero_division=0),'f1':f1_score(y_test,lab,zero_division=0),'roc_auc':roc_auc_score(y_test,pred),'cv_auc_mean':scores.mean(),'cv_auc_std':scores.std(),'train_auc':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1]),'overfit_gap':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1])-scores.mean(),'overfit_gap':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1])-scores.mean()})
        fitted[name]=pipe
    # Small deterministic searches, both use training data only.
    rf_search=GridSearchCV(rf,{'model__max_depth':[5,10,None],'model__min_samples_leaf':[1,2,3]},scoring='roc_auc',cv=cv,n_jobs=1).fit(X_train,y_train)
    xgb_search=RandomizedSearchCV(xgb,{'model__max_depth':[2,3,4],'model__learning_rate':[.03,.05,.08],'model__n_estimators':[150,250,350],'model__subsample':[.75,.9]},n_iter=3,scoring='roc_auc',cv=cv,random_state=42,n_jobs=1).fit(X_train,y_train)
    tuned={'Random Forest tuned':rf_search.best_estimator_,'XGBoost tuned':xgb_search.best_estimator_}
    for name,pipe in tuned.items():
        pred=pipe.predict_proba(X_test)[:,1]; lab=(pred>=.5).astype(int); scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
        results.append({'model':name,'precision':precision_score(y_test,lab,zero_division=0),'recall':recall_score(y_test,lab,zero_division=0),'f1':f1_score(y_test,lab,zero_division=0),'roc_auc':roc_auc_score(y_test,pred),'cv_auc_mean':scores.mean(),'cv_auc_std':scores.std(),'train_auc':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1]),'overfit_gap':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1])-scores.mean(),'overfit_gap':roc_auc_score(y_train,pipe.predict_proba(X_train)[:,1])-scores.mean()})
    champion_name=max(results,key=lambda r:r['cv_auc_mean'])['model']; champion=tuned.get(champion_name,fitted.get(champion_name))
    # Cost table: false positive INR 15; false negative INR 120.
    ptest=champion.predict_proba(X_test)[:,1]; costs=[]
    for t in [.2,.3,.4,.5]:
        pred=ptest>=t; tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel(); costs.append({'threshold':t,'tn':tn,'fp':fp,'fn':fn,'tp':tp,'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'cost_inr':int(fp*15+fn*120)})
    threshold=min(costs,key=lambda r:r['cost_inr'])['threshold']
    # Compare L1/L2 on same split.
    regs=[]
    for penalty,solver in [('l2','lbfgs'),('l1','liblinear')]:
        m=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(penalty=penalty,solver=solver,C=1,class_weight='balanced',max_iter=2000))]).fit(X_train,y_train)
        co=m.named_steps['model'].coef_[0]; regs.append({'penalty':penalty,'zero_coefficients':int((np.abs(co)<1e-10).sum()),'nonzero_coefficients':int((np.abs(co)>=1e-10).sum()),'zero_features':','.join(X.columns[np.abs(co)<1e-10].tolist())})
    # Feature importance from champion and permutation on held-out test.
    from sklearn.inspection import permutation_importance
    perm=permutation_importance(champion,X_test,y_test,n_repeats=5,random_state=42,scoring='roc_auc',n_jobs=1)
    perm_df=pd.DataFrame({'feature':X.columns,'importance_mean':perm.importances_mean,'importance_std':perm.importances_std}).sort_values('importance_mean',ascending=False)
    rf_imp=pd.DataFrame({'feature':X.columns,'impurity_importance':fitted['Random Forest'].named_steps['model'].feature_importances_}).sort_values('impurity_importance',ascending=False)
    model=champion
    # Save baseline and champion version artifacts.
    v1_bundle={'model':fitted['Random Forest'],'columns':list(X.columns),'threshold':float(threshold)}
    v2_bundle={'model':model,'columns':list(X.columns),'threshold':float(threshold)}
    joblib.dump(v1_bundle,ROOT/'models/model_v1.pkl'); joblib.dump(v2_bundle,ROOT/'models/model_v2.pkl')
    joblib.dump(v2_bundle,ROOT/'models/refund_model.pkl')
    model_rows=pd.DataFrame(results); model_rows.to_csv(ROOT/'data/processed/model_metrics.csv',index=False)
    split={'train':len(y_train),'test':len(y_test),'train_positive':int(y_train.sum()),'test_positive':int(y_test.sum()),'baseline_accuracy':float((y_test==0).mean()),'champion':champion_name,'threshold':float(threshold)}
    rf_row=model_rows.loc[model_rows.model=='Random Forest'].iloc[0]
    champion_row=model_rows.loc[model_rows.model==champion_name].iloc[0]
    rf_params={'n_estimators':80,'min_samples_leaf':2,'class_weight':'balanced','random_state':42}
    raw_params=champion.named_steps['model'].get_params()
    if 'C' in raw_params: champion_params={'C':raw_params.get('C'),'effective_penalty':'L2 (default)','solver':raw_params.get('solver'),'class_weight':raw_params.get('class_weight'),'max_iter':raw_params.get('max_iter')}
    else: champion_params={k:raw_params.get(k) for k in ['n_estimators','max_depth','learning_rate','subsample','colsample_bytree','class_weight'] if k in raw_params}
    registry=("# Model registry\n\n| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |\n|---|---|---|---|---|---:|---:|---|\n"
      +f"| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Untuned Random Forest | `{rf_params}` | {rf_row.roc_auc:.4f} | {rf_row.f1:.4f} | 2026-12-22 |\n"
      +f"| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} | `{champion_params}` | {champion_row.roc_auc:.4f} | {champion_row.f1:.4f} | 2026-12-22 |\n")
    (ROOT/'models/model_registry.md').write_text(registry,encoding='utf8')
    tuning={'rf_best_params':rf_search.best_params_,'rf_best_cv_auc':float(rf_search.best_score_),'rf_combinations_evaluated':len(rf_search.cv_results_),'xgb_best_params':xgb_search.best_params_,'xgb_best_cv_auc':float(xgb_search.best_score_),'xgb_combinations_evaluated':len(xgb_search.cv_results_)}
    return {'metrics':model_rows,'costs':pd.DataFrame(costs),'regs':pd.DataFrame(regs),'permutation':perm_df,'impurity':rf_imp,'tuning':tuning,'segment_k':int(seg_model.n_clusters),'rf_oob_score':float(fitted['Random Forest'].named_steps['model'].oob_score_),'split':split,'X_columns':list(X.columns),'X_test':X_test,'y_test':y_test,'prob_test':ptest,'champion':champion,'threshold':threshold}
