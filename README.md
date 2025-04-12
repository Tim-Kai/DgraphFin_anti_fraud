# DGraph Anti-Fraud

This project is a anti-fraud system on the dataset DGraph provided by Finvolution Group.

## Environment

- torch
- PyG

## Training

Please download the dataset file on our [website](http://dgraph.xinye.com) and place it under the folder `'./dataset/DGraphFin/raw'`.  

To train the model, run the following command:

```
python main.py
```

**Result: AUC 0.854**

GPU: NVIDIA RTX A6000



