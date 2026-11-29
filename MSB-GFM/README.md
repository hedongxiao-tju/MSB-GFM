
# Towards Multi-Label Graph Foundation Models: from Single-Vector Representation Learning to Multi-Semantic Basis Learning
This repository is for the paper "Towards Multi-Label Graph Foundation Models: from Single-Vector Representation Learning to Multi-Semantic Basis Learning".
![](/MSB-GFM.png)

# 1.  Environment Configurations
```
  python == 3.9.18
  torch == 2.0.1
  torch_geometric == 2.5.2
  dgl == 1.1.2
  scikit-learn == 1.4.1
  networkx == 3.1
  numpy == 1.26.4
  pandas == 2.2.1
  gensim == 4.4.0
```

# 2. How to use MSB-GFM
You can reproduce the experiments easily by running the following command.
```
 python train.py --use_gpu --few_shot --k_shot 1 --lambda_schedule --data_names pcg blogcatalog ppi --target_dataset humloc 
``` 
- dataset: including [humloc, pcg, blogcatalog, ppi]

The implementation of `utils.py` is adapted from [CorGCN](https://github.com/YuanchenBei/CorGCN) under the MIT License.


