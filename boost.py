import os
import torch
import numpy as np
import pandas as pd
from feat_eng import get_xgb_features
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from collections import Counter

from utils import DGraphFin
from utils.evaluator import Evaluator
from utils.utils import prepare_folder

# openfe 已离线搜索好的特征（随代码提交进仓，位于本项目根目录）。
# fit 返回的是 FNode 对象（有 get_fnode()/calculate()），transform 需要对象而非字符串，
# 因此离线脚本用 pickle 序列化对象到 .pkl；txt 仅作人读参考，不用于 transform。
OPENFE_FEATURES_PKL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "openfe_features.pkl"
)
OPENFE_FEATURES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "openfe_features.txt"
)


def _load_kept_features(features_path):
    """读 pickle 序列化的 openfe FNode 对象列表（priority #1）。"""
    import pickle
    with open(features_path, "rb") as f:
        return pickle.load(f)


def _load_kept_feature_strings(features_path):
    """读 txt 文件里的特征表达式字符串（每行一个，仅供 fallback，不保证 transform 可用）。"""
    with open(features_path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def get_xgb_pred(k = 5, seed = 42):
    evaluator = Evaluator('auc')
    import shutil
    from c2net.context import prepare
    #初始化导入数据集和预训练模型到容器内
    c2net_context = prepare()
    codePath = c2net_context.code_path
    dataset = DGraphFin(root=os.path.join(codePath,'DgraphFin_anti_fraud', 'dataset'), name="DGraphFin")
    n_labels = 2
    data = dataset[0]
    #edge_timestamp = np.load('dataset/DGraphFin/raw/DGraphFin/dgraphfinv2_edge_timestamp.npy')
    split_idx = {
        "train": data.train_mask,
        "valid": data.valid_mask,
        "test": data.test_mask,
    }

    train_index, valid_index, test_index = split_idx["train"], split_idx["valid"], split_idx["test"]
    # DGraphFin 的 train/valid/test_mask 是「节点索引数组」(长度=各集合节点数)，
    # 不是全图布尔掩码，直接当位置索引用即可
    train_index = train_index.numpy()
    valid_index = valid_index.numpy()
    test_index = test_index.numpy()
    y = data.y.long().numpy()

    # ---- 使用 XGBoost 专属的原始表格特征（68维） ----
    x, feat_names = get_xgb_features()          # x: (N, 68) Tensor
    x = x.numpy()

    X = pd.DataFrame(x, columns=feat_names)
    X['y'] = y

    # ---- 用离线预搜索的 openfe 特征清单做 transform（不在云端搜索） ----
    # 优先 .pkl（pickle 序列化的 FNode 对象，transform 真正需要的类型）；
    # 无 pkl 时退回 txt（字符串，可能报 'str' has no 'get_fnode'）；均无则用原始 68 维。
    if os.path.exists(OPENFE_FEATURES_PKL):
        from openfe import transform
        kept_features = _load_kept_features(OPENFE_FEATURES_PKL)
        print(f'loaded openfe features from pkl: {len(kept_features)} (skip search).')
    elif os.path.exists(OPENFE_FEATURES_FILE):
        from openfe import transform
        kept_features = _load_kept_feature_strings(OPENFE_FEATURES_FILE)
        print(f'loaded openfe features from txt: {len(kept_features)} (WARN: strings, '
              f'prefer .pkl for transform).')

    if os.path.exists(OPENFE_FEATURES_PKL) or os.path.exists(OPENFE_FEATURES_FILE):
        # openfe 0.0.12 的 transform(X_train, X_test, ...) 返回 (X_train_new, X_test_new) 元组。
        # 第一个参数是「定义特征的锚点集」，第二个才是要转换的目标集，取返回元组的 [1]。
        X_train_df = X.iloc[train_index].reset_index(drop=True)
        X_val_df = X.iloc[valid_index].reset_index(drop=True)
        X_test_df = X.iloc[test_index].reset_index(drop=True)
        anchor = X_train_df.drop(columns=["y"])

        x_train_fe = transform(anchor, anchor, kept_features, n_jobs=8)[1].values
        x_valid_fe = transform(anchor, X_val_df.drop(columns=["y"]),
                               kept_features, n_jobs=8)[1].values
        x_test_fe = transform(anchor, X_test_df.drop(columns=["y"]),
                              kept_features, n_jobs=8)[1].values
    else:
        print(f'openfe features not found (pkl/txt), falling back to raw 68-dim features.')
        x_train_fe = x[train_index]
        x_valid_fe = x[valid_index]
        x_test_fe = x[test_index]

    # ---- 用 XGBoost 重要性做 top-200 二次筛选（只在训练集上算，避免泄漏） ----
    if x_train_fe.shape[1] > 200:
        sel = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=8,
                            tree_method='hist', verbosity=0)
        sel.fit(x_train_fe, y[train_index])
        top_idx = np.argsort(sel.feature_importances_)[::-1][:200]
        x_train_fe = x_train_fe[:, top_idx]
        x_valid_fe = x_valid_fe[:, top_idx]
        x_test_fe = x_test_fe[:, top_idx]
        print(f'top-200 selection applied: {x_train_fe.shape[1]} features kept.')

    x_train, y_train = x_train_fe, y[train_index]
    x_valid, y_valid = x_valid_fe, y[valid_index]
    x_test, y_test = x_test_fe, y[test_index]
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

    
