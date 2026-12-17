# [ECCV24] 3D Single-object Tracking in Point Clouds with High Temporal Variation

**[[Paper]](https://arxiv.org/abs/2408.02049)**

This repository is the official release code for our ECCV24 paper HVTrack.

HVTrack tracks a single 3D object in sparse point cloud sequences. Relative-pose-aware memory (RPM) carries information across frames. Base-expansion cross-attention (BEA) combines two spatial scales, and contextual point guided self-attention (CPA) compresses the search context. See the [paper](https://arxiv.org/pdf/2408.02049) for benchmark results on KITTI-HV and regular tracking.

<p align="center">
<img src="https://cdn.jsdelivr.net/gh/Mumuqiao/pictures/Image/hvtrack.png" width="800"/>
</p>

<p align="center">
<img src="https://cdn.jsdelivr.net/gh/Mumuqiao/pictures/Image/HVTrack_thumbnail.png" width="400"/>
</p>

## Implementation

HVTrack uses the dataset wrappers, Lightning task structure, DGCNN and X-RPN design from [CXTrack3D](https://github.com/slothfulxtx/cxtrack3d/tree/a9eb6726905b03ccb4f6daceca82e147f5298e43). The adapted portions are Copyright (c) 2022 slothfulxtx and distributed under the [MIT license](LICENSE).

### From an annotated frame to a tracklet

1. The [sequence sampler](datasets/sequence.py) produces one initial template and seven search frames. Training crops each search frame around a perturbed previous ground-truth box. [HVTrack](models/HVTrack/model.py) runs DGCNN once on the full batch of frames, then processes them in temporal order.
2. [Relative-pose-aware memory](models/HVTrack/transformer.py) stores the projected input to each transformer layer, point coordinates, foreground probabilities and a sine/cosine observation angle. The first frame supplies the initial mask and angle. Later frames feed back the predicted mask and the highest-scoring proposal's detached angle. Training retains two frames and testing retains six. See [Figure 3](https://arxiv.org/pdf/2408.02049#page=6).
3. [BEA and CPA](modules/transformer_layer.py) use two heads for all historical points and two for EdgeConv features at one eighth of the point count. In the default CPA configuration, the 128 search points are ranked and split into groups of 32, 64 and 32, then pooled into 4, 32 and 16 tokens. The nuScenes Pedestrian config allocates 8 instead of 4 tokens to the first group in layer two. KITTI Pedestrian, Van, Cyclist and nuScenes Truck retain unpooled self-attention in their supplied configs. Set `context_pooling: true` before training to use CPA for these categories.
4. [EXRPN](models/HVTrack/exrpn.py) predicts masks, center votes, boxes, objectness and observation angles. [HVTrackTask](tasks/hvtrack_task.py) sums the five weighted losses over the seven search frames, following [Section 3.6](https://arxiv.org/pdf/2408.02049#page=9). The weights for center, mask, angle, objectness and box are 10, 0.2, 1, 1 and 1.
5. Online evaluation initializes a fresh history for each tracklet. Each step crops around the previous prediction and encodes only the new frame. An empty or single-point search crop reuses the previous displacement and leaves the history unchanged. [BaseTask](tasks/base_task.py) evaluates the returned tracklet.

## Setup

Use Python 3.10 or newer in a virtual environment. Install a PyTorch build for your hardware, then run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic data. Standard PyTorch implements all required point operations. On CUDA, HVTrack uses PyTorch3D for accelerated nearest-neighbor search when available. For farthest-point sampling it prefers `pointnet2_ops`, followed by PyTorch3D and plain PyTorch. For nuScenes, also install `nuscenes-devkit`.

## Data

Set `--data_root` to the appropriate directory or edit a category file in [configs](configs). The category settings override [base.yaml](configs/base.yaml).

| Dataset | Expected contents of the data root | Splits |
| --- | --- | --- |
| KITTI tracking | `calib/0000.txt`, `label_02/0000.txt`, `velodyne/0000/000000.bin` and the remaining scenes | Train 0000–0016, validate 0017–0018, test 0019–0020 |
| nuScenes | Official `v1.0-trainval/` metadata and `samples/LIDAR_TOP/` scans | Train on `train_track`, evaluate on validation keyframes. Debug uses `v1.0-mini`. |
| Waymo SOT | `benchmark/validation/{vehicle,pedestrian}/` or `benchmark/{vehicle,pedestrian}/` with `bench_list.json` and difficulty lists, `gt_info/*.npz`, `pc/raw_pc/*.npz` and optional `ego_info/*.npz` for observation angles | Evaluation only |

Training caches cropped frames in the data root. Set `dataset_cfg.cache_train` to `false` for a read-only dataset. Use trusted local caches and Waymo archives.

## Train and evaluate

```bash
python main.py configs/hvtrack_kitti_car_cfg.yaml --data_root data/KITTI/training \
  --validation_split val --gpus 0
python main.py configs/hvtrack_kitti_car_cfg.yaml --data_root data/KITTI/training \
  --phase test --resume_from path/to/last.ckpt --gpus 0
```

Training drops incomplete batches. By default, the trainer uses the `test` split for epoch evaluation and checkpoint selection. On KITTI this includes scenes 0019–0020, so those scores are not an independent test. For held-out evaluation, train with `--validation_split val` to select checkpoints on scenes 0017–0018 and reserve 0019–0020 for the final test.

Use `--cpu --debug --interval 1` for a one-batch KITTI check on scenes 0000 and 0019. With `--validation_split val`, debug validation uses 0018. Full training uses 8 frames per sample and 1024 points per frame. Adjust `train_cfg.batch_size` for available memory.

`--interval N` splits each tracklet into all N temporal offsets, retaining each frame once. The default stride depends on the category. `--interval 1` selects regular tracking. `--interval all` combines strides 1, 2, 3, 5 and 10 for training and uses stride 5 for evaluation. Training skips tracks shorter than the configured sequence length after subsampling.

For KITTI-HV, train a separate model per interval and use the same crop settings for evaluation. Changing the stride alone preserves the YAML crop size. Set both options explicitly, e.g. `--interval 5 --frame_offset 4` for Car. These enlargement offsets in meters come from [Table 7](https://arxiv.org/pdf/2408.02049#page=20).

| Interval | Car | Pedestrian | Van | Cyclist |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | 2 | 2 |
| 2 | 2 | 2 | 3 | 2 |
| 3 | 3 | 2 | 3 | 2 |
| 5 | 4 | 2 | 5 | 3 |
| 10 | 7 | 3 | 8 | 4 |

Runs write the resolved configuration, CSV metrics and training checkpoints under `workspace/<run_name>/<timestamp>/`. Test runs report success and precision AUC and write per-tracklet boxes to `result.json`. Use `--resume_from` during training to continue a Lightning checkpoint or `--weights` to load model parameters only. Weight loading is strict. Match the checkpoint's context pooling setting when transferring between categories. For example, add `context_pooling: false` to the Waymo pedestrian configuration when using the default KITTI pedestrian weights.
