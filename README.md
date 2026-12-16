# SlimFormerPlusPlus

A [3D Slicer](https://www.slicer.org) extension that segments 9 abdominal
organs in CT with SlimFormer++: liver, spleen, both kidneys, gallbladder,
stomach, pancreas, aorta and inferior vena cava. It runs on an ordinary CPU on
Windows, macOS and Linux; an NVIDIA GPU is used if present.

Trained on [AbdomenAtlas 1.0](https://github.com/MrGiovanni/AbdomenAtlas)
(5,195 abdominal CT scans), SlimFormer++ has 6.0 M parameters: about a tenth of
the parameters and a fifth of the computation of the smallest network it was
compared with, and the highest mean Dice ([below](#accurate-with-few-parameters)).

**For research use only. Not a medical device; do not use the results for
diagnosis or treatment.**

![SlimFormer++ segmentation of the Panoramix sample CT in 3D Slicer](Screenshots/Screenshot01.png)

<table>
  <tr>
    <th>SlimFormer++</th>
    <th>TotalSegmentator</th>
  </tr>
  <tr>
    <td><img src="Screenshots/SlimFormerPlusPlus-3D.gif" width="360" alt="Rotating 3D view of the 9 organs segmented by SlimFormer++"></td>
    <td><img src="Screenshots/TotalSegmentator-3D.gif" width="360" alt="Rotating 3D view of the same 9 organs segmented by TotalSegmentator"></td>
  </tr>
</table>

The same CT segmented by both tools.

## Accurate with few parameters

All networks trained on AbdomenAtlas 1.0 and tested on the same 743
TotalSegmentator v2.0.1 CT scans of the Touchstone Benchmark (not used for
training). Mean Dice and NSD (1.5 mm tolerance) over the 9 organs; GFLOPs for
one 128 × 128 × 128 input.

| Network | Parameters (M) | GFLOPs | Dice (%) | NSD (%) |
| --- | ---: | ---: | ---: | ---: |
| **SlimFormer++** (Standard mode) | **6.00** | **482.4** | **85.09** | **83.05** |
| STU-Net-L¹ | 440.11 | 28741.2 | 82.97 | 78.91 |
| STU-Net-H¹ | 1457.04 | 95111.7 | 82.68 | 78.55 |
| nnU-Net ResEnc L | 102.27 | 5271.8 | 82.66 | 78.60 |
| STU-Net-B | 58.17 | 3806.9 | 82.52 | 78.21 |
| MedNeXt | 61.78 | 2512.3 | 80.87 | 76.90 |

Other networks: computed from the per-case results of the
[Touchstone Benchmark](https://github.com/MrGiovanni/Touchstone). SlimFormer++:
our evaluation, with test-time augmentation.

¹ Results for 656 of the 743 scans; on those, SlimFormer++ scores 85.40 / 83.34.

## Two modes, CPU only

| Mode | Voxels | Time for the sample CT |
| --- | --- | --- |
| **Standard** | 1.5 mm | ~1 min |
| **Fast** | 3 mm | ~15 s |

The Panoramix sample CT in 3D Slicer on an Apple M5 laptop CPU (10 threads);
scans that cover more of the body take longer.

## Installation

Requires 3D Slicer 5.10 or later.

1. Download this repository (**Code → Download ZIP**) and unzip it to a folder
   you will keep.
2. In **View → Extensions Manager**, install **PyTorch** and **NNUNet**.
3. In **Edit → Application Settings → Modules**, add the unzipped
   `SlimFormerPlusPlus` folder (the one with `SlimFormerPlusPlus.py`) to
   *Additional module paths*, click **OK** and restart Slicer.

The first **Segment** asks to install PyTorch and nnU-Net into Slicer; click
**OK** (once only). If Slicer asks to restart, restart and click **Segment**
again. The weights (about 22 MB per mode) are downloaded on first use.

<!-- TODO: after the extension is in the Extensions Index, replace steps 1-3 with
"In the Extensions Manager, install SlimFormerPlusPlus and restart Slicer." -->

## Usage

1. Load an abdominal CT, or **CTA abdomen (Panoramix)** from the Sample Data
   module.
2. Open **SlimFormer++** (category *Segmentation*), select the CT and a mode.
3. Click **Segment**. Correct the result in the Segment Editor if needed.

- No internet? Download the model `.zip` from
  [Releases](https://github.com/WHHHHHY822/SlicerSlimFormerPlusPlus/releases) and
  use *Advanced → Install from file*.
- Images not in Hounsfield units: turn off *Advanced → Crop to body*.

## Model

SlimFormer++ with window self-attention in encoder 1 (the Mamba-free
implementation in the
[SlimFormer++ repository](https://github.com/WHHHHHY822/SlimFormerPlusPlus)),
plain PyTorch, trained with nnU-Net v2 on 1.5 mm (Standard) or 3 mm (Fast)
voxels.

## License

Slicer module: [Apache License 2.0](LICENSE.txt). Network definition
(`SlimFormerPlusPlus/SlimFormerPlusPlusLib/model.py`):
[SlimFormer++ Noncommercial Research License 1.0](LICENSE-MODEL.txt). Network
weights: [CC BY-NC-SA 4.0](LICENSE-WEIGHTS.txt), the license of the
AbdomenAtlas 1.0 training data. Noncommercial use only. Third-party code:
[NOTICE.md](NOTICE.md).

## How to cite

- SlimFormer++: <https://github.com/WHHHHHY822/SlimFormerPlusPlus>
- nnU-Net: Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net:
  a self-configuring method for deep learning-based biomedical image
  segmentation. *Nature Methods* 18, 203–211 (2021).
- AbdomenAtlas: Li W, et al. AbdomenAtlas: A large-scale, detailed-annotated,
  & multi-center dataset for efficient transfer learning and open algorithmic
  benchmarking. *Medical Image Analysis* 97, 103285 (2024); and Qu C, et al.
  AbdomenAtlas-8K: Annotating 8,000 CT volumes for multi-organ segmentation in
  three weeks. *NeurIPS 2023*.
- Touchstone (comparison above): Bassi PRAS, et al. Touchstone Benchmark: Are
  we on the right way for evaluating AI algorithms for medical segmentation?
  *NeurIPS 2024 Datasets and Benchmarks*.
