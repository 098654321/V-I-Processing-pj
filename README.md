# AWB course lab (`code/`)

Linear RGB illuminant estimation and von Kries correction: Gray World, White Patch, Grey-Edge, FFCC.

## Dependencies

声明见 [`pyproject.toml`](pyproject.toml) 与 [`requirements.txt`](requirements.txt)。**请在服务器或本地环境中自行安装**（本仓库不执行 `pip install`）。

典型用法：`pip install -e .` 或 `pip install -r requirements.txt`（由你在有网络的环境中执行）。

## Data manifest

CSV 列：

- 必填：`image_path,r,g,b`（ground-truth illuminant，正数）。路径可为绝对路径，或与 CSV 同目录的相对路径。
- 可选：`scene`（或 `tag`）— 用于 [`evaluate.py`](src/awb_lab/evaluate.py) 的 `--group-by-scene` 分场景统计。
- 可选：`wb_ref_path`（或 `reference_wb_path`）— 与输入同尺寸的 **白平衡参考图**（与主图同线性/sRGB 约定，见下）；若提供则逐图写入 `wb_ref_mse`（校正后线性 RGB 与参考的 MSE）。

## Run evaluation

```bash
python -m awb_lab.evaluate --manifest path/to/list.csv --ffcc-checkpoint results/checkpoints/ffcc.pt --out results/tables/metrics.csv
```

- 加 `--group-by-scene` 会额外写出 `*_by_scene.csv`（按 `scene` 聚合各方法的角误差统计）。
- 逐图 CSV 含 `height`、`width`；若存在 FFCC 权重，summary 中会多 `ffcc_n_bins`、`ffcc_num_params`、`ffcc_preview_hw`。

## Train FFCC

```bash
python -m awb_lab.train_ffcc --manifest path/to/train.csv --config configs/ffcc.yaml --out results/checkpoints/ffcc.pt --log-csv results/tables/ffcc_train_log.csv
```

`--log-csv` 可选：每个 epoch 记录 `train_loss_mean`、`val_ce_mean`、`val_mean_ae_deg`（验证集为高斯 CE 与平均角误差）。

## Parameter sweep（实验 2）

```bash
python -m awb_lab.run_experiments --manifest path/to/list.csv --out results/tables/param_sweep.csv
```

包含 White Patch 的 **top0.1% / top1% / top5% / top10%** 与 Grey-Edge 等网格。

### FFCC 直方图尺寸消融（n_bins = 32 / 64 / 128）

在 `code/` 下：

```bash
python -m awb_lab.run_experiments --mode ffcc_bins \
  --manifest-train path/to/train.csv \
  --ffcc-config configs/ffcc.yaml \
  --out-dir results/ffcc_bins_sweep
```

可选 `--manifest-val` 指定验证集 CSV；否则按 `--val-ratio` 从训练 manifest 划分。输出目录内会有 `ffcc_n32.pt`、`ffcc_n64.pt`、`ffcc_n128.pt`、各 `*_train_log.csv` 与汇总 `ffcc_n_bins_sweep.csv`。

## Visual comparison（实验 4）

复制 [`configs/visual_compare.example.yaml`](configs/visual_compare.example.yaml) 为自有 yaml，填写 `images` 与可选 `manifest`，然后：

```bash
python -m awb_lab.run_experiments --mode visual --visual-yaml configs/visual_compare.yaml
```

子图标题含估计光照向量与（若有 GT）角误差。

## FFCC debug figures

```bash
python -m awb_lab.eval_ffcc --image path/to/img.png --checkpoint results/checkpoints/ffcc.pt --out-dir results/figures/ffcc_debug \
  --gt-r 1.0 --gt-g 0.95 --gt-b 0.9
```

`--gt-r/g/b` 可选：在 `*_hist_gt.png` 上标出 GT illuminant 对应的 torus bin。

## Synthetic self-check

```bash
python -m awb_lab.preprocess
```

## Tests

```bash
cd code && pytest -q
```

## Data layout（可选）

可在 [`data/`](data/) 下自建 `raw/`、`processed/`、`metadata/` 存放下载的数据与派生文件（仓库内仅保留占位说明即可）。
