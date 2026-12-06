"""Reproducible model comparison: train-only tuning, one untouched customer holdout."""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import (mean_absolute_error,root_mean_squared_error,r2_score,accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,make_scorer,RocCurveDisplay,ConfusionMatrixDisplay)
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,GradientBoostingRegressor,GradientBoostingClassifier
from sklearn.svm import SVR,SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from features import build
import joblib
SEED=42

def mae_clipped(y,p): return mean_absolute_error(y,np.maximum(p,0))

def models(task):
    reg=task=='regression'; seed=SEED
    if reg:
        return {
         'Linear Regression':(LinearRegression(),{'fit_intercept':[True,False]},True),
         'KNN Regressor':(KNeighborsRegressor(),{'n_neighbors':[3,5,7,9,13,17,25,35],'weights':['uniform','distance'],'p':[1,2]},True),
         'Decision Tree Regressor':(DecisionTreeRegressor(random_state=seed),{'max_depth':[2,3,4,5,7,None],'min_samples_leaf':[3,5,8,12,20],'min_samples_split':[5,10,20],'criterion':['squared_error','absolute_error']},False),
         'Random Forest Regressor':(RandomForestRegressor(random_state=seed,n_jobs=1),{'n_estimators':[100,200,350],'max_depth':[3,5,8,12,None],'min_samples_leaf':[2,4,8,12],'max_features':[0.5,0.75,1.0]},False),
         'Gradient Boosting Regressor':(GradientBoostingRegressor(random_state=seed),{'n_estimators':[50,100,180,250],'learning_rate':[.02,.05,.1,.15],'max_depth':[1,2,3,4],'min_samples_leaf':[3,5,10,15],'subsample':[.7,.9,1.0],'loss':['squared_error','huber','absolute_error']},False),
         'SVR':(SVR(),{'C':[1,10,30,100,300,1000],'epsilon':[.01,.05,.1,.2,5,20,50],'gamma':['scale',.01,.05,.1,.3],'kernel':['rbf','linear']},True)}
    return {
     'Logistic Regression':(LogisticRegression(max_iter=3000,solver='liblinear',random_state=seed),{'C':[.01,.03,.1,.3,1,3,10,30],'l1_ratio':[0,1],'class_weight':[None,'balanced']},True),
     'KNN Classifier':(KNeighborsClassifier(),{'n_neighbors':[3,5,7,9,13,17,25,35],'weights':['uniform','distance'],'p':[1,2]},True),
     'Decision Tree Classifier':(DecisionTreeClassifier(random_state=seed),{'max_depth':[2,3,4,5,7,None],'min_samples_leaf':[3,5,8,12,20],'min_samples_split':[5,10,20],'criterion':['gini','entropy'],'class_weight':[None,'balanced']},False),
     'Random Forest Classifier':(RandomForestClassifier(random_state=seed,n_jobs=1),{'n_estimators':[100,200,350],'max_depth':[3,5,8,12,None],'min_samples_leaf':[2,4,8,12],'max_features':['sqrt',.5,1.0],'class_weight':[None,'balanced']},False),
     'Gradient Boosting Classifier':(GradientBoostingClassifier(random_state=seed),{'n_estimators':[50,100,180,250],'learning_rate':[.02,.05,.1,.15],'max_depth':[1,2,3,4],'min_samples_leaf':[3,5,10,15],'subsample':[.7,.9,1.0]},False),
     'SVC':(SVC(random_state=seed),{'C':[.03,.1,.3,1,3,10,30],'gamma':['scale',.01,.05,.1,.3],'kernel':['rbf','linear'],'class_weight':[None,'balanced']},True),
     'Gaussian Naive Bayes':(GaussianNB(),{'var_smoothing':np.logspace(-12,-1,12).tolist()},True)}

def evaluate(task,est,X,y):
    pred=est.predict(X)
    if task=='regression':
        pred=np.maximum(pred,0); return {'MAE':mean_absolute_error(y,pred),'RMSE':root_mean_squared_error(y,pred),'R2':r2_score(y,pred)},pred,None
    score=est.decision_function(X) if hasattr(est,'decision_function') else est.predict_proba(X)[:,1]
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'Accuracy':accuracy_score(y,pred),'Precision':precision_score(y,pred,zero_division=0),'Recall':recall_score(y,pred,zero_division=0),'F1':f1_score(y,pred,zero_division=0),'ROC_AUC':roc_auc_score(y,score),'TN':tn,'FP':fp,'FN':fn,'TP':tp},pred,score

def run(task,data_dir,out_dir,n_iter=36,n_jobs=3):
    reg=task=='regression'; out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); figs=out/'images'; figs.mkdir(exist_ok=True)
    X,amount,audit=build(data_dir); y=amount if reg else (amount>250).astype(int)
    tr,te=train_test_split(np.arange(len(X)),test_size=.2,random_state=SEED,stratify=(amount>250).astype(int))
    Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
    cv=KFold(5,shuffle=True,random_state=SEED) if reg else StratifiedKFold(5,shuffle=True,random_state=SEED)
    scoring=make_scorer(mae_clipped,greater_is_better=False) if reg else 'f1'
    primary='MAE' if reg else 'F1'; scorefunc=f_regression if reg else f_classif
    # EDA uses the training data only, avoiding held-out outcome-based decisions.
    Xtr.describe().T.to_csv(out/'feature_summary.csv'); Xtr.corr().to_csv(out/'feature_correlations.csv')
    Xtr.corrwith(ytr).sort_values().to_csv(out/'training_target_correlations.csv',header=['pearson_r'])
    fig,ax=plt.subplots(figsize=(7,4)); (ytr.plot.hist(bins=25,ax=ax) if reg else ytr.value_counts().sort_index().plot.bar(ax=ax,rot=0)); ax.set_title('Training target distribution'); ax.set_xlabel('October net spend (SAR)' if reg else 'High spender class'); fig.tight_layout();fig.savefig(figs/'target_distribution.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(Xtr.corr(),vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(Xtr.shape[1]),Xtr.columns,rotation=75,ha='right',fontsize=7);ax.set_yticks(range(Xtr.shape[1]),Xtr.columns,fontsize=7);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(figs/'feature_correlation.png',dpi=150);plt.close(fig)
    rows=[]; params={}; estimators={}; selected={}; preds=pd.DataFrame({'customer_id':Xte.index,'actual':yte.values}); tuning=[]
    baseline=Pipeline([('impute',SimpleImputer(strategy='median')),('model',DummyRegressor(strategy='median') if reg else DummyClassifier(strategy='most_frequent'))]); baseline.fit(Xtr,ytr); metrics,pred,score=evaluate(task,baseline,Xte,yte); baseline_metrics=metrics
    for name,(est,space,scale) in models(task).items():
        start=time.perf_counter()
        if reg:
            est=TransformedTargetRegressor(regressor=est,check_inverse=False)
            space={'model__regressor__'+k:v for k,v in space.items()}
            space['model__transformer']=[None,FunctionTransformer(np.log1p,np.expm1,check_inverse=False)]
        else: space={'model__'+k:v for k,v in space.items()}
        pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('select',SelectKBest(score_func=scorefunc)),('scale',StandardScaler() if scale else 'passthrough'),('model',est)])
        space['select__k']=[5,8,12,'all']
        search=(GridSearchCV(pipe,space,cv=cv,scoring=scoring,n_jobs=n_jobs,error_score='raise',return_train_score=True) if name in ['Linear Regression','Gaussian Naive Bayes'] else RandomizedSearchCV(pipe,space,n_iter=n_iter,cv=cv,scoring=scoring,n_jobs=n_jobs,random_state=SEED,error_score='raise',return_train_score=True))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',category=FutureWarning); warnings.simplefilter('ignore',category=ConvergenceWarning); search.fit(Xtr,ytr)
        best=search.best_estimator_; estimators[name]=best
        i=search.best_index_; cvscore=search.best_score_*(-1 if reg else 1); traincv=search.cv_results_['mean_train_score'][i]*(-1 if reg else 1)
        metrics,pred,score=evaluate(task,best,Xte,yte); rows.append({'Model':name,'CV_'+primary:cvscore,'CV_SD':search.cv_results_['std_test_score'][i],'CV_train_'+primary:traincv,**metrics,'Search_seconds':time.perf_counter()-start,'Candidates':len(search.cv_results_['params'])})
        params[name]={k:str(v) if isinstance(v,FunctionTransformer) else v for k,v in search.best_params_.items()}; selected[name]=X.columns[best.named_steps['select'].get_support()].tolist(); preds[name]=pred
        if score is not None: preds[name+'_score']=score
        tuning.append(pd.DataFrame(search.cv_results_).assign(Model=name)); print(task,name,round(cvscore,4),metrics,flush=True)
    table=pd.DataFrame(rows).sort_values('CV_'+primary,ascending=reg); winner=table.iloc[0]['Model']; best=estimators[winner]; table.to_csv(out/'model_comparison.csv',index=False); pd.concat(tuning,ignore_index=True).to_csv(out/'tuning_details.csv',index=False); preds.to_csv(out/'holdout_predictions.csv',index=False)
    (out/'best_parameters.json').write_text(json.dumps(params,indent=2,default=str)); (out/'selected_features.json').write_text(json.dumps(selected,indent=2)); (out/'audit.json').write_text(json.dumps(audit,indent=2)); (out/'summary.json').write_text(json.dumps({'task':task,'winner':winner,'selection_metric':'5-fold CV '+primary,'train_customers':len(tr),'test_customers':len(te),'train_positive':int((amount.iloc[tr]>250).sum()),'test_positive':int((amount.iloc[te]>250).sum()),'baseline_holdout':baseline_metrics,'winner_holdout':table.iloc[0].to_dict(),'max_abs_training_feature_correlation':float(Xtr.corr().where(~np.eye(Xtr.shape[1],dtype=bool)).abs().max().max())},indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
    joblib.dump(best,out/'best_model.joblib'); fig,ax=plt.subplots(figsize=(9,5)); table.set_index('Model')[[primary,'CV_'+primary]].plot.barh(ax=ax); ax.invert_yaxis();ax.set_title('Holdout vs cross-validation (winner selected by CV)');fig.tight_layout();fig.savefig(figs/'model_comparison.png',dpi=160);plt.close(fig)
    if reg:
        p=preds[winner]; fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(yte,p,alpha=.65); lim=max(yte.max(),p.max());ax.plot([0,lim],[0,lim],'--');ax.set(xlabel='Actual SAR',ylabel='Predicted SAR',title='Best model: actual vs predicted');fig.tight_layout();fig.savefig(figs/'actual_vs_predicted.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4));ax.scatter(p,yte.values-p,alpha=.65);ax.axhline(0,linestyle='--');ax.set(xlabel='Predicted SAR',ylabel='Actual minus predicted',title='Holdout residuals');fig.tight_layout();fig.savefig(figs/'residuals.png',dpi=150);plt.close(fig)
    else:
        fig,ax=plt.subplots(figsize=(7,6));
        for name in table.Model: RocCurveDisplay.from_predictions(yte,preds[name+'_score'],name=name,ax=ax)
        ax.plot([0,1],[0,1],'--');fig.tight_layout();fig.savefig(figs/'roc_curves.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,4,figsize=(12,6));
        for ax,name in zip(axes.flat,table.Model): ConfusionMatrixDisplay.from_predictions(yte,preds[name],ax=ax,colorbar=False);ax.set_title(name,fontsize=9)
        axes.flat[-1].axis('off');fig.tight_layout();fig.savefig(figs/'confusion_matrices.png',dpi=150);plt.close(fig)
    print('WINNER',task,winner,flush=True);return table

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--task',choices=['regression','classification'],required=True);a.add_argument('--data-dir',default='data');a.add_argument('--out-dir',default='results');a.add_argument('--n-iter',type=int,default=36);a.add_argument('--n-jobs',type=int,default=3);v=a.parse_args();run(v.task,v.data_dir,v.out_dir,v.n_iter,v.n_jobs)
