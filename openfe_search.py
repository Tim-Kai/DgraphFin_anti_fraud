"""离线 openfe 自动特征工程搜索 + XGBoost 调参（self-contained，无 GPU、不依赖云端 c2net）。

两种模式（--mode 区分）：
    search（默认）：对「适合表格模型的 68 维 XGBoost 特征」跑 openfe 自动特征搜索，
                  把筛选出的 kept_features（FNode 对象列表）pickle 进 openfe_features.pkl
                  （另写 openfe_features.txt 作人读参考）。云端 boost.py 读 pkl + transform。
    tune         ：读取已有 pkl 特征（经 openfe.transform + top-N 筛选）后，用 Optuna 对
                  XGBClassifier 做超参搜索，目标为 5-fold CV 的验证 AUC 均值（标签 y==1 为欺诈，
                  其余 0/2/3 为非欺诈），最终输出最优参数 + valid/test AUC 到 optuna_xgb_best.json。

数据要求（与 feat_eng.get_xgb_features 一致）：
    - dgraphfin.npz : 含 x / y / edge_index / edge_type(edge_attr) / edge_timestamp /
                      train_mask / valid_mask / test_mask（mask 为节点索引数组）

运行：
    python openfe_search.py --data-dir ./data --out openfe_features.txt              # search
    python openfe_search.py --mode tune --pkl openfe_features.pkl --n-trials 20      # tune

依赖：
    pip install openfe torch numpy pandas torch-geometric torch-scatter torch-sparse optuna xgboost
    需要 openfe==0.0.12（fit 签名为 fit(data, label, ...)，其中 label 为 DataFrame）。
    tune 模式额外需要 optuna / xgboost / scikit-learn；openfe 缺失时 tune 自动回退到原始 68 维特征。
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch

# openfe 可能未安装（tune 模式可回退 68 维，search 模式必须依赖它）
try:
    from openfe import OpenFE, transform
except ImportError:
    OpenFE = None
    transform = None

# Optuna / XGBoost 仅在 tune 模式使用，做成惰性导入以保持 search 模式零额外依赖
import optuna
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

# 屏蔽 openfe 内部 LightGBM 的 [Info]/[Warning] 刷屏（stage1 候选评估用 C++ 层 print，
# stage2_params['verbose'] 管不到；register_logger 才是可靠的全局静音入口）
import lightgbm as lgb


class _NullLogger:
    """提供 info()/warning() 两个方法，调用即丢弃（兼容 lightgbm>=4 的 logger 签名）。"""
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass


lgb.register_logger(_NullLogger())

# --- 复制 feat_eng 里的 6 个表格型特征函数（避免 import feat_eng 拖入 c2net 依赖）---
from torch_scatter import scatter, scatter_add
import torch.nn.functional as F
import torch_geometric
from torch_geometric.utils import degree as _pyg_degree


def add_degree_features(x, edge_index, feat_names):
    row, col = edge_index
    in_degree = _pyg_degree(col, x.size(0), x.dtype)
    out_degree = _pyg_degree(row, x.size(0), x.dtype)
    feat_names += ['in_degree', 'out_degree']
    return feat_names, torch.cat([x, in_degree.view(-1, 1), out_degree.view(-1, 1)], dim=1)


def add_missing_value_flag_sum_feature(x, feat_names):
    count_minus_one = (x[:, :17] == -1).sum(dim=1, keepdim=True)
    feat_names += ['miss_value_sum']
    return feat_names, torch.cat((x, count_minus_one), dim=1)


def fill_missing_value(x, feat_names):
    x = x.clone()
    x[x == -1] = 0
    return feat_names, x


def add_feature_num_unique_edge_attrs(x, edge_index, edge_attr, feat_names):
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]
    unique_src_attrs = scatter(edge_attr, src_nodes, dim=0, dim_size=x.size(0), reduce='mean')
    unique_dst_attrs = scatter(edge_attr, dst_nodes, dim=0, dim_size=x.size(0), reduce='mean')
    num_unique_attrs = unique_src_attrs + unique_dst_attrs
    x = torch.cat([x,
                   unique_src_attrs.view(-1, 1).float(),
                   unique_dst_attrs.view(-1, 1).float(),
                   num_unique_attrs.view(-1, 1).float()],
                  dim=1)
    feat_names += ['mean_unique_src_edge_attrs', 'mean_unique_dst_edge_attrs', 'mean_unique_edge_attrs']
    return feat_names, x


def add_edge_attr_sum_feature(x, edge_index, edge_attr, feat_names):
    src, dst = edge_index[0], edge_index[1]
    num_nodes = x.shape[0]
    num_attrs = 11
    edge_attr = edge_attr.long() - 1

    src_one_hot = F.one_hot(edge_attr, num_attrs)
    src_counts = scatter_add(src_one_hot, src, dim=0, dim_size=num_nodes)
    dst_counts = scatter_add(src_one_hot, dst, dim=0, dim_size=num_nodes)
    new_features = src_counts + dst_counts

    x = torch.cat([x, src_counts, dst_counts, new_features], dim=1)

    feat_names += [f'src_edge_attr_{i}_sum' for i in range(11)]
    feat_names += [f'dst_edge_attr_{i}_sum' for i in range(11)]
    feat_names += [f'edge_attr_{i}_sum' for i in range(11)]
    return feat_names, x


def add_edge_timestamp_features(x, edge_index, edge_attr, edge_timestamp, feat_names):
    num_nodes = x.size(0)
    row, col = edge_index[0], edge_index[1]
    edge_timestamp = torch.Tensor(edge_timestamp)

    max_time_row = scatter(edge_timestamp, row, dim=0, dim_size=num_nodes, reduce='max')
    max_time_col = scatter(edge_timestamp, col, dim=0, dim_size=num_nodes, reduce='max')
    max_time = torch.max(torch.stack([max_time_row, max_time_col]), dim=0).values

    min_time_row = scatter(edge_timestamp, row, dim=0, dim_size=num_nodes, reduce='min')
    min_time_col = scatter(edge_timestamp, col, dim=0, dim_size=num_nodes, reduce='min')
    min_time = torch.min(torch.stack([min_time_row, min_time_col]), dim=0).values

    time_diff = max_time - min_time

    mean_time_row = scatter(edge_timestamp, row, dim=0, dim_size=num_nodes, reduce='mean')
    mean_time_col = scatter(edge_timestamp, col, dim=0, dim_size=num_nodes, reduce='mean')
    mean_time = (mean_time_row + mean_time_col) / 2

    min_time_indices_row = scatter(torch.arange(edge_timestamp.size(0), device=edge_timestamp.device), row, dim=0, dim_size=num_nodes, reduce='min')
    min_time_indices_col = scatter(torch.arange(edge_timestamp.size(0), device=edge_timestamp.device), col, dim=0, dim_size=num_nodes, reduce='min')
    min_time_indices = torch.min(torch.stack([min_time_indices_row, min_time_indices_col]), dim=0).values.long()
    min_time_edge_types = edge_attr[min_time_indices]

    max_time_indices_row = scatter(torch.arange(edge_timestamp.size(0), device=edge_timestamp.device), row, dim=0, dim_size=num_nodes, reduce='max')
    max_time_indices_col = scatter(torch.arange(edge_timestamp.size(0), device=edge_timestamp.device), col, dim=0, dim_size=num_nodes, reduce='max')
    max_time_indices = torch.max(torch.stack([max_time_indices_row, max_time_indices_col]), dim=0).values.long()
    max_time_edge_types = edge_attr[max_time_indices]

    x = torch.cat([x,
                   max_time_row.unsqueeze(1),
                   max_time_col.unsqueeze(1),
                   max_time.unsqueeze(1),
                   min_time_row.unsqueeze(1),
                   min_time_col.unsqueeze(1),
                   min_time.unsqueeze(1),
                   time_diff.unsqueeze(1),
                   mean_time_row.unsqueeze(1),
                   mean_time_col.unsqueeze(1),
                   mean_time.unsqueeze(1),
                   min_time_edge_types.unsqueeze(1),
                   max_time_edge_types.unsqueeze(1),
                   ], dim=1)

    feat_names += ['src_max_timestamp', 'dst_max_timestamp', 'max_timestamp',
                   'src_min_timestamp', 'dst_min_timestamp', 'min_timestamp',
                   'timestamp_diff', 'src_mean_timestamp', 'dst_mean_timestamp',
                   'mean_timestamp', 'min_time_edge_attr', 'max_time_edge_attr']
    return feat_names, x


def load_raw(data_dir='/kaggle/input/datasets/tingkaigong/xinye-dgraphprivate'):
    """从本地目录读 dgraphfin.npz 和边时间戳，返回 x / edge_index / edge_attr / edge_timestamp / y / 三个 mask。"""
    npz_path = os.path.join(data_dir, 'dgraphfin.npz')
    ts_path = os.path.join(data_dir, 'dgraphfinv2_edge_timestamp.npy')

    items = np.load(npz_path)
    x = torch.tensor(items['x'], dtype=torch.float).contiguous()
    y = torch.tensor(items['y'].reshape(-1, 1), dtype=torch.int64)
    edge_index = torch.tensor(items['edge_index'].transpose(), dtype=torch.int64).contiguous()
    edge_attr = torch.tensor(items['edge_type'], dtype=torch.float)
    train_mask = torch.tensor(items['train_mask'], dtype=torch.int64)
    valid_mask = torch.tensor(items['valid_mask'], dtype=torch.int64)
    test_mask = torch.tensor(items['test_mask'], dtype=torch.int64)

    edge_timestamp = torch.Tensor(np.load(ts_path))

    return x, y, edge_index, edge_attr, edge_timestamp, train_mask, valid_mask, test_mask


def build_xgb_features(x, y, edge_index, edge_attr, edge_timestamp):
    """复刻 feat_eng.get_xgb_features 的 68 维表格特征构建（无 c2net 依赖）。"""
    feat_names = [f'feat{i}' for i in range(17)]

    feat_names, x = add_degree_features(x, edge_index, feat_names)
    feat_names, x = add_missing_value_flag_sum_feature(x, feat_names)
    feat_names, x = fill_missing_value(x, feat_names)
    feat_names, x = add_feature_num_unique_edge_attrs(x, edge_index, edge_attr, feat_names)
    feat_names, x = add_edge_attr_sum_feature(x, edge_index, edge_attr, feat_names)
    feat_names, x = add_edge_timestamp_features(x, edge_index, edge_attr, edge_timestamp, feat_names)

    return feat_names, x


# ========================================================================
# tune 模式：对已有 pkl 特征做 Optuna + XGBoost 调参（self-contained）
# ========================================================================

def make_binary_labels(y):
    """标签二值化：y==1 记欺诈(1)，其余 0/2/3 记非欺诈(0)。y 为 squeeze 后的 1-D numpy。"""
    y = np.asarray(y).reshape(-1)
    return (y == 1).astype(np.int64)


def load_kept_features(pkl_path):
    """读 pickle 序列化的 openfe FNode 对象列表；失败返回 None。"""
    if not os.path.exists(pkl_path):
        return None
    try:
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f'[warn] cannot load {pkl_path}: {e}')
        return None


def apply_openfe_features(x, feat_names, train_idx, valid_idx, test_idx, y_train, pkl_path, topn, n_jobs):
    """用已有 pkl 特征做 openfe.transform + top-N 重要性筛选，返回 (x_train_fe, x_valid_fe, x_test_fe)。

    复刻 boost.py 的 transform 逻辑：openfe 0.0.12 的 transform(X_anchor, X_target, features, ...)
    返回 (X_anchor_new, X_target_new) 元组，取 [1]。仅用训练集算 XGBoost 重要性选 top-N（防泄漏）。
    pkl 缺失或 openfe 未装时回退到原始 68 维。
    """
    x = x.numpy()
    x_train = x[train_idx]
    x_valid = x[valid_idx]
    x_test = x[test_idx]

    kept_features = load_kept_features(pkl_path)
    if kept_features is None or transform is None:
        print(f'[warn] pkl unavailable or openfe not installed, falling back to raw {x_train.shape[1]}-dim features.')
        return x_train, x_valid, x_test

    X_train_df = pd.DataFrame(x_train, columns=feat_names).reset_index(drop=True)
    X_valid_df = pd.DataFrame(x_valid, columns=feat_names).reset_index(drop=True)
    X_test_df = pd.DataFrame(x_test, columns=feat_names).reset_index(drop=True)
    anchor = X_train_df

    x_train_fe = transform(anchor, anchor, kept_features, n_jobs=n_jobs)[1].values
    x_valid_fe = transform(anchor, X_valid_df, kept_features, n_jobs=n_jobs)[1].values
    x_test_fe = transform(anchor, X_test_df, kept_features, n_jobs=n_jobs)[1].values
    print(f'openfe transform done: {x_train_fe.shape[1]} features.')

    # top-N 二次筛选（只在训练集上算重要性）
    if topn > 0 and x_train_fe.shape[1] > topn:
        sel = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=n_jobs,
                            tree_method='hist', verbosity=0)
        sel.fit(x_train_fe, y_train)
        top_idx = np.argsort(sel.feature_importances_)[::-1][:topn]
        x_train_fe = x_train_fe[:, top_idx]
        x_valid_fe = x_valid_fe[:, top_idx]
        x_test_fe = x_test_fe[:, top_idx]
        print(f'top-{topn} selection applied: {x_train_fe.shape[1]} features kept.')

    return x_train_fe, x_valid_fe, x_test_fe


def run_tune(args):
    """读取数据 → pkl 特征 transform → Optuna 搜 XGBoost 超参（5-fold CV AUC）→ 评估 valid/test。"""
    x, y, edge_index, edge_attr, edge_timestamp, train_mask, valid_mask, test_mask = load_raw(args.data_dir)
    feat_names, x = build_xgb_features(x, y, edge_index, edge_attr, edge_timestamp)
    print(f'xgb features: x.shape = {list(x.shape)}')

    train_idx = train_mask.numpy()
    valid_idx = valid_mask.numpy()
    test_idx = test_mask.numpy()
    y_bin = make_binary_labels(y)
    y_train_all = y_bin[train_idx]
    y_valid = y_bin[valid_idx]
    y_test = y_bin[test_idx]
    print(f'train pos ratio: {y_train_all.mean():.4f} (n_pos={int(y_train_all.sum())})')

    # ---- 生成训练/验证/测试特征（openfe transform + top-N，或 68 维回退）----
    x_train, x_valid, x_test = apply_openfe_features(
        x, feat_names, train_idx, valid_idx, test_idx, y_train_all,
        args.pkl, args.topn, args.n_jobs
    )

    # ---- 可选训练集分层下采样（加速单次 CV）----
    if args.sample > 0 and args.sample < x_train.shape[0]:
        df = pd.DataFrame(x_train)
        df['y'] = y_train_all
        frac = args.sample / len(df)
        df = df.groupby('y').sample(frac=frac, random_state=args.seed).reset_index(drop=True)
        x_train = df.drop(columns=['y']).values
        y_train_all = df['y'].values
        print(f'sampled train rows: {len(df)} (pos={int((df.y == 1).sum())})')

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 200.0, log=True),
        }
        clf = XGBClassifier(tree_method='hist', n_jobs=args.n_jobs, verbosity=0, **params)
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        aucs = []
        for tr, va in kf.split(x_train):
            clf.fit(x_train[tr], y_train_all[tr])
            pred = clf.predict_proba(x_train[va])[:, 1]
            aucs.append(roc_auc_score(y_train_all[va], pred))
        return float(np.mean(aucs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout,
                   show_progress_bar=True)

    best_params = study.best_params
    best_cv_auc = study.best_value
    print(f'\nBest CV AUC: {best_cv_auc:.4f}')
    print(f'Best params: {best_params}')

    # ---- 用最优参数 refit 全量训练集，评估 valid/test ----
    clf = XGBClassifier(tree_method='hist', n_jobs=args.n_jobs, verbosity=0, **best_params)
    clf.fit(x_train, y_train_all)
    valid_auc = roc_auc_score(y_valid, clf.predict_proba(x_valid)[:, 1])
    test_auc = roc_auc_score(y_test, clf.predict_proba(x_test)[:, 1])
    print(f'Valid AUC: {valid_auc:.4f}, Test AUC: {test_auc:.4f}')

    result = {
        'best_params': best_params,
        'best_cv_auc': best_cv_auc,
        'valid_auc': valid_auc,
        'test_auc': test_auc,
        'n_trials': len(study.trials),
        'feature_dim': int(x_train.shape[1]),
    }
    out_file = 'optuna_xgb_best.json'
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f'done. wrote {out_file}')


def run_search(args):
    """search 模式：openfe 自动特征搜索，pickle 输出 kept_features。"""
    x, y, edge_index, edge_attr, edge_timestamp, train_mask, valid_mask, test_mask = load_raw(args.data_dir)
    feat_names, x = build_xgb_features(x, y, edge_index, edge_attr, edge_timestamp)
    print(f'xgb features: x.shape = {list(x.shape)}')  # 期望 (3700550, 68)

    # 转为 DataFrame，mask 为「节点索引数组」
    X = pd.DataFrame(x.numpy(), columns=feat_names)
    y_np = y.long().squeeze(1).numpy()
    X['y'] = y_np

    train_index = train_mask.numpy()
    X_train_df = X.iloc[train_index].reset_index(drop=True)

    # ---- 下采样：结核欺诈正例极稀疏，全量(~85万)会让 halving 内存爆炸 ----
    if args.sample > 0 and args.sample < len(X_train_df):
        # 分层采样，保证正例比例与全集一致（防正例被随机采样洗没）。
        # 用 groupby().sample() 而非 apply(include_groups)，兼容 pandas 2.0~2.2
        frac = args.sample / len(X_train_df)
        X_train_df = X_train_df.groupby('y').sample(frac=frac, random_state=42) \
            .reset_index(drop=True)
        print(f'sampled train rows: {len(X_train_df)} '
              f'(pos={int((X_train_df.y == 1).sum())})')
    else:
        print(f'train rows: {len(X_train_df)} '
              f'(pos={int((X_train_df.y == 1).sum())})')

    print('running openfe.fit (sampled subset, fast params; CPU-only)...')
    ofe = OpenFE()
    kept_features = ofe.fit(
        data=X_train_df.drop(columns=["y"]),
        label=X_train_df[["y"]],
        n_jobs=args.n_jobs,
        n_data_blocks=args.n_data_blocks,
        min_candidate_features=args.min_candidate_features,
        stage2_params={'n_estimators': 100, 'num_leaves': 31, 'verbose': -1},
        verbose=args.verbose,
    )

    # fit 返回的是 FNode 对象列表（有 get_fnode()/calculate()），云端 transform 需要对象，
    # 而非字符串。故用 pickle 直接序列化对象；txt 仅作人读参考（tree_to_formula 表达式）。
    import pickle as _pickle
    from openfe.utils import tree_to_formula

    # 云端 transform 需对全量 370 万行逐特征计算，特征过多会 OOM：
    # kept_features 已按 stage2 重要性降序，截断到 topn 即可控制云端内存。
    if args.topn > 0:
        kept_features = kept_features[:args.topn]
        print(f'truncated kept_features to top {len(kept_features)}.')

    pkl_path = os.path.splitext(args.out)[0] + '.pkl'
    with open(pkl_path, 'wb') as f:
        _pickle.dump(kept_features, f, protocol=4)
    print(f'done. pickled {len(kept_features)} feature objects to {pkl_path}')

    try:
        with open(args.out, 'w', encoding='utf-8') as f:
            for feat in kept_features:
                f.write(str(tree_to_formula(feat)) + '\n')
        print(f'wrote {len(kept_features)} formula strings to {args.out} (human-readable only)')
    except Exception as e:
        print(f'[warn] cannot write {args.out} (formulas): {e}; '
              f'cloud transform will use {pkl_path} only.')


def main():
    parser = argparse.ArgumentParser(description='离线 openfe 特征搜索 / XGBoost 调参')
    parser.add_argument('--mode', type=str, default='search', choices=['search', 'tune'],
                        help='search=openfe 特征搜索(默认)；tune=对已有 pkl 特征做 Optuna 调参')
    parser.add_argument('--data-dir', type=str, default='/kaggle/working',
                        help='含 dgraphfin.npz 和 dgraphfinv2_edge_timestamp.npy 的目录')
    parser.add_argument('--out', type=str, default='openfe_features.txt',
                        help='[search] 输出 kept_features 清单文件路径（每行一个特征）')
    parser.add_argument('--n-jobs', type=int, default=4)
    # ---- search 模式参数 ----
    parser.add_argument('--sample', type=int, default=150000,
                        help='[search/tune] 训练集下采样行数（0=不采样）。结核欺诈正例极稀疏，'
                             '建议 10万~30万；过大易 OOM，过小正例太少失去代表性。'
                             'tune 想用全量训练集时显式传 --sample 0')
    parser.add_argument('--n-data-blocks', type=int, default=16,
                        help='[search] successive halving 数据块数(2^k)，越大越快但可能漏特征')
    parser.add_argument('--min-candidate-features', type=int, default=200,
                        help='[search] 候选特征下限，达到即提前停止 halving')
    parser.add_argument('--topn', type=int, default=200,
                        help='[search] pickle 保留特征数上限 / [tune] transform 后重要性筛选数(0=保留全部)')
    parser.add_argument('--verbose', action='store_true', help='[search] 开启 openfe 内部打印')
    # ---- tune 模式参数 ----
    parser.add_argument('--pkl', type=str, default='openfe_features.pkl',
                        help='[tune] 已有 openfe 特征对象 pkl 路径（不存在则回退 68 维）')
    parser.add_argument('--n-trials', type=int, default=100, help='[tune] Optuna trial 数')
    parser.add_argument('--timeout', type=float, default=None, help='[tune] Optuna 超时（秒）')
    parser.add_argument('--folds', type=int, default=5, help='[tune] CV 折数')
    parser.add_argument('--seed', type=int, default=42, help='[tune] 随机种子')
    args = parser.parse_args()

    if args.mode == 'tune':
        run_tune(args)
    else:
        run_search(args)


if __name__ == '__main__':
    main()
