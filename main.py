import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph

from feat_eng import data_process
from models import Sage
from utils import DGraphFin
from utils.evaluator import Evaluator
from utils.utils import prepare_folder
from boost import get_xgb_pred


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model, data, optimizer):
    model.train()

    optimizer.zero_grad()
    neg_sample_size = data.train_pos.size(0) * 3
    neg_idx = data.train_neg[
        torch.randperm(data.train_neg.size(0))[: neg_sample_size]
    ]
    train_idx = torch.cat([data.train_pos, neg_idx], dim=0)

    nodeandneighbor, edge_index, node_map, mask = k_hop_subgraph(
        train_idx, 3, data.edge_index, relabel_nodes=True, num_nodes=data.x.size(0)
    )

    out = model(
        data.x[nodeandneighbor],
        edge_index,
        data.edge_attr[mask],
        data.edge_timestamp[mask],
        data.edge_direct[mask],
    )
    loss = F.nll_loss(out[node_map], data.y[train_idx])
    loss.backward()

    nn.utils.clip_grad_norm_(model.parameters(), 2.0)

    optimizer.step()
    torch.cuda.empty_cache()
    return loss.item()


@torch.no_grad()
def inference(model, data, seq, batch_size):
    model.eval()
    out = torch.empty(data.x.size(0), 2, device="cpu")  # 存概率，放 CPU
    for i in range(0, seq.size(0), batch_size):
        batch_idx = seq[i:i + batch_size]
        nodeandneighbor, edge_index, node_map, mask = k_hop_subgraph(
            batch_idx, 3, data.edge_index, relabel_nodes=True,
            num_nodes=data.x.size(0))
        out_sub = model(
            data.x[nodeandneighbor], edge_index,
            data.edge_attr[mask], data.edge_timestamp[mask], data.edge_direct[mask],
        )
        out[batch_idx.cpu()] = out_sub[node_map].exp().cpu()
    return out


def main():
    parser = argparse.ArgumentParser(description="Sage for DGraphFin Dataset")
    parser.add_argument("--dataset", type=str, default="DGraphFin")
    parser.add_argument("--model", type=str, default="Sage")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--hiddens", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--infer-batch", type=int, default=8192)

    args = parser.parse_args()
    print(args)

    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model_dir = prepare_folder(args.dataset, args.model)
    print("model_dir:", model_dir)
    set_seed(42)
    # dataset = DGraphFin(root="./dataset", name="DGraphFin")

    nlabels = 2

    # data = dataset[0]

    data = data_process().to(device)
    split_idx = {
        "train": data.train_mask,
        "valid": data.valid_mask,
        "test": data.test_mask,
    }
    
    train_idx = split_idx["train"].to(device)

    data.edge_attr = data.edge_attr.long()
    data.train_pos = train_idx[data.y[train_idx] == 1]
    data.train_neg = train_idx[data.y[train_idx] == 0]
    model = Sage(
        in_channels=data.x.size(-1),
        hidden_channels=args.hiddens,
        out_channels=nlabels,
        num_layers=args.layers,
        dropout=args.dropout,
        activation="elu",
        bn=True,
    ).to(device)

    print(f"Model {args.model} initialized")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-5)
    best_auc = 0.0
    best_epoch = 0
    patience_counter = 0
    evaluator = Evaluator("auc")
    y_train, y_valid, y_test = data.y[data.train_mask], data.y[data.valid_mask], data.y[data.test_mask]
    
    eval_seq = torch.arange(data.x.size(0), device=device)
    for epoch in range(1, args.epochs + 1):
        loss = train(model, data, optimizer)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            out = inference(model, data, eval_seq, args.infer_batch)
            preds_train = out[data.train_mask.cpu()]
            preds_valid = out[data.valid_mask.cpu()]
            preds_test = out[data.test_mask.cpu()]
            train_auc = evaluator.eval(y_train, preds_train)["auc"]
            valid_auc = evaluator.eval(y_valid, preds_valid)["auc"]
            test_auc = evaluator.eval(y_test, preds_test)["auc"]

            if valid_auc > best_auc:
                best_auc = valid_auc
                best_epoch = epoch
                patience_counter = 0
                from c2net.context import prepare
                c2net_context = prepare()
                outputPath = c2net_context.output_path
                torch.save(model.state_dict(), outputPath + "model.pt")
                preds = preds_test.cpu().numpy()
            else:
                patience_counter += 1
            print(
                f"Epoch: {epoch:02d}, "
                f"Loss: {loss:.4f}, "
                f"Train: {train_auc:.2%}, "
                f"Valid: {valid_auc:.2%},"
                f"Test: {test_auc:.4%},"
                f"Best: {best_auc:.4%},"
            )
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}: no improvement for "
                      f"{args.patience} evals, best epoch {best_epoch}")
                break
        else:
            print(f"Epoch: {epoch:02d}, Loss: {loss:.4f}")


    model.load_state_dict(torch.load(outputPath + "model.pt"))
    out = inference(model, data, eval_seq, args.infer_batch)
    preds = out[data.test_mask.cpu()].numpy()

    test_auc = evaluator.eval(data.y[data.test_mask], preds)["auc"]
    print(f"Sage test_auc: {test_auc}")
    
    print('Now fitting XGBoost.')
    xgb_preds = get_xgb_pred()
    
    final_auc = evaluator.eval(data.y[data.test_mask], 0.3*preds + 0.7*xgb_preds)["auc"]
    print(f"final auc: {final_auc}")


if __name__ == "__main__":
    main()
    from c2net.context import prepare, upload_output
    c2net_context = prepare()
    outputPath = c2net_context.output_path
    upload_output()
