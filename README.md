# ARD100 Benchmark

**Tiny Object Detection in Long-Range Videos: An Attribute-Stratified Benchmark on ARD100**  
Zan Yang and Xiaogang Fu

The study compares six detectors on 35 test videos from ARD100. Each detector uses the same checkpoint for the 640 and 1280 input sizes. The four video lists in [splits](splits/) preserve the original 65/35 partition and divide the 65 training videos into 52 for training and 13 for validation.

## Prediction tables

[Predictions](predictions/) contains one CSV per model and input size. Each file covers 72,631 test frames, including 998 frames with no target. Filenames ending in `_i1280` identify the 1280 runs. The other six files cover the 640 runs. The identifier `yolomg_paper` refers to YOLOMG-Arch.

A blank `top1_score` means no detection passed the validation threshold. To check video-macro recall, group the rows by `video_id`, divide the sum of `localized_iou50` by the sum of `target_present` in each group, then average the 35 ratios. Recomputing AP requires the original scored boxes, which the frame summaries omit.

## Experiment records

- [Dataset manifest](manifests/dataset_manifest.json) lists frame and annotation counts.
- [Test manifest](manifests/locked_test_manifest.json) records all 12 runs. Match each CSV filename to its `output_id` and compare its SHA-256 with `frame_metrics_sha256`. The field `prediction_sha256` refers to the separate raw detections.
- [Test configuration](configs/test_lock.json) links each run to its [validation threshold](results/metrics/). The field `portable_test_lock_sha256` in the test manifest identifies this copy of the configuration.
- [Checkpoint checksums](checkpoints.sha256) identify the six weight files. Model weights are external to this repository.

## Training and evaluation

The [scripts](scripts/) directory contains the data builders, training scripts (`train_*.py`), inference scripts (`infer_*.py`), [checkpoint validation](scripts/validate_primary_checkpoint.py) and [evaluation](scripts/evaluate_predictions.py).

The [original ARD100 and YOLOMG repository](https://github.com/Irisky123/YOLOMG) provides the upstream data and code. The builders also expect a prepared training split and `manifests/dataset_lineage.csv` under the external source directory. See [path settings](scripts/public_paths.py) and the [Ultralytics dataset configuration](configs/ard100_rgb_trainval.yaml). The source data, lineage file and external YOLOMG code are separate from these study records.

<details>
<summary>Copyright and attribution</summary>

The following notice applies to the original benchmark code and documentation. ARD100 and the external YOLOMG software remain subject to their authors' terms.

```text
MIT License

Copyright (c) 2026 ARD100 benchmark authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
