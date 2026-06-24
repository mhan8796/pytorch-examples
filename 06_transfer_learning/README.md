# 06 — Transfer learning (ResNet18)

Fine-tune a pretrained ResNet18 on a small custom dataset.
On first run, the script auto-generates a tiny 2-class toy dataset (random colored squares)
so you can verify the pipeline end-to-end without downloading anything.

```bash
python train.py
```

To use your own data, point `data_dir` at:

```
data_dir/
  train/
    class_a/*.jpg
    class_b/*.jpg
  val/
    class_a/*.jpg
    class_b/*.jpg
```

Discriminative LRs: low for the backbone, high for the new head.

**Pairs with**: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
