import torch
import numpy as np
import pandas as pd
from feat_eng import data_process
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from collections import Counter

from utils import DGraphFin
from utils.evaluator import Evaluator
from utils.utils import prepare_folder

def get_xgb_pred(k = 5, seed = 42):
    data = data_process()
    x = data.x
    feat_names = [f'feat_{i}' for i in range(x.shape[1])]
    
    device = torch.device('cuda:0')
    evaluator = Evaluator('auc')
    
    dataset = DGraphFin(root="./dataset", name="DGraphFin")
    n_labels = 2
    data = dataset[0]
    edge_timestamp = np.load('dataset/DGraphFin/raw/DGraphFin/dgraphfinv2_edge_timestamp.npy')
    split_idx = {
        "train": data.train_mask,
        "valid": data.valid_mask,
        "test": data.test_mask,
    }
    
    train_index, valid_index, test_index = split_idx["train"], split_idx["valid"], split_idx["test"]
    y = data.y.long().numpy()
    x = x.numpy()
    dataframe = pd.DataFrame(data=np.concatenate((x, y), axis=1), columns=feat_names.append('y'))
    
    # k-fold cross training
    x_train, y_train = x[train_index], y[train_index]
    x_test, y_test = x[test_index], y[test_index]
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    models = []
    y_preds = []
    
    for kfold_train, kfold_test in kf.split(x_train):
        x_kfold_train, x_kfold_test = x_train[kfold_train], x_train[kfold_test]
        y_kfold_train, y_kfold_test = y_train[kfold_train], y_train[kfold_test]
        
        model = XGBClassifier()
        model.fit(x_kfold_train, y_kfold_train)
        y_kfold_pred = model.predict_proba(x_kfold_test)
        kfold_test_auc = evaluator.eval(y_kfold_test, y_kfold_pred)
        y_pred = model.predict_proba(x_test)
        test_auc = evaluator.eval(y_test, y_pred)
        
        print(f'Fold finished, kfold test auc={kfold_test_auc}, test_auc={test_auc}.')
        models.append(model)
        y_preds.append(y_pred)
    
    final_pred = np.mean(np.array(y_preds), axis=0)
    final_auc = evaluator.eval(y_test, final_pred)
    print(f'Final AUC: {final_auc}')
    
    return final_pred
    
