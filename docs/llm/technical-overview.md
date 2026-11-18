# Technical Overview & Research

Canonical: https://facemask-detection.com/technical-overview/

Cite the canonical page. This file repeats its English text without navigation.

End-to-end architecture of the WearMask browser deployment, C++ WebAssembly pipeline, and published research paper.

## Core AI Pipeline

WearMask combines YOLO-Fastest with Tencent NCNN framework compiled into WebAssembly for high-speed client-side C++ execution.

```
Camera frame
  → browser <canvas>
  → C++ preprocessing (Emscripten)
  → WebAssembly runtime
  → NCNN inference
  → YOLO-Fastest decoding
  → bounding boxes and classes (Mask / No Mask)
  → canvas rendering
```

## Training & Model Conversion Pipeline

Model training and conversion are implemented in the [mask-detector](https://github.com/waittim/mask-detector) repository:

```
PyTorch training (YOLO-Fastest)
  → Darknet weights (.weights)
  → NCNN model (.param + .bin)
  → NCNN optimize (yolo-fastest-opt)
  → C++ inference wrapper (yolo.cpp)
  → Emscripten compile
  → WebAssembly (.wasm + .js + .data)
```

## Core Technologies

- Model: [YOLO-Fastest](https://github.com/dog-qiuqiu/Yolo-Fastest) (object detection)
- Training: [PyTorch](https://pytorch.org/) ([mask-detector](https://github.com/waittim/mask-detector))
- Inference Engine: [NCNN](https://github.com/Tencent/ncnn)
- Browser Runtime: [WebAssembly](https://webassembly.org/) via [Emscripten](https://emscripten.org/)
- Frontend: HTML, CSS, JavaScript
- Deployment: [GitHub Pages](https://pages.github.com/) (static hosting)

## Detection classes

- Background
- No Mask
- Mask

## Source code locations

- C++ inference: [src/yolo.cpp](https://github.com/waittim/facemask-detection/blob/master/src/yolo.cpp)
- HTML / CSS UI: [docs/index.html](https://github.com/waittim/facemask-detection/blob/master/docs/index.html)
- Training scripts: [mask-detector](https://github.com/waittim/mask-detector)

## Paper

Canonical section: https://facemask-detection.com/technical-overview/#research

Peer-reviewed publication and associated open-source resources for the WearMask system.

WearMask: Fast in-browser face mask detection with serverless edge computing for COVID-19

Authors: [Zekun Wang](https://orcid.org/0000-0001-8631-7022), Pengwei Wang, Peter C. Louis, Lee E. Wheless, Yuankai Huo

Journal: Electronic Imaging, Volume 35, Issue 11, 2023

DOI: [10.2352/EI.2023.35.11.HPCI-229](https://doi.org/10.2352/EI.2023.35.11.HPCI-229)

### Abstract summary

WearMask presents a lightweight face mask detection system that runs entirely in the web browser using YOLO-Fastest, NCNN, and WebAssembly. The design enables serverless edge computing: inference happens on the client device without uploading camera data to a remote server. This approach supports privacy-preserving, low-cost deployment for public-facing mask detection scenarios during the COVID-19 pandemic and beyond.

### Open resources

- Live application: [facemask-detection.com](https://facemask-detection.com/)
- Deployment code: [github.com/waittim/facemask-detection](https://github.com/waittim/facemask-detection)
- Training code: [github.com/waittim/mask-detector](https://github.com/waittim/mask-detector)
- Dataset: [mask-detector/modeling/data](https://github.com/waittim/mask-detector/tree/master/modeling/data)
- Model architecture: YOLO-Fastest

### Reproducing experiments

1. Clone [mask-detector](https://github.com/waittim/mask-detector) and install Python 3.8 dependencies.
2. Train or use pretrained weights (`best.pt` / `best.weights`).
3. Convert PyTorch → Darknet → NCNN → optimized NCNN following the repository README.
4. Build the C++ WebAssembly module from [facemask-detection](https://github.com/waittim/facemask-detection).
5. Deploy via GitHub Pages or run locally with `python3 scripts/server.py`.

## How to Cite WearMask

Canonical section: https://facemask-detection.com/technical-overview/#citation

Preferred citation formats for the WearMask research paper and software.

### BibTeX

```
@article{wang2023wearmask,
  title={WearMask: Fast in-browser face mask detection with serverless edge computing for COVID-19},
  author={Wang, Zekun and Wang, Pengwei and Louis, Peter C and Wheless, Lee E and Huo, Yuankai},
  journal={Electronic Imaging},
  volume={35},
  number={11},
  pages={229--1},
  year={2023},
  publisher={Society for Imaging Science and Technology},
  doi={10.2352/EI.2023.35.11.HPCI-229}
}
```

### Research paper (preferred)

When discussing the WearMask system, methods, or research contributions, cite the peer-reviewed paper:

Wang, Z., Wang, P., Louis, P. C., Wheless, L. E., & Huo, Y. (2023). WearMask: Fast in-browser face mask detection with serverless edge computing for COVID-19. *Electronic Imaging*, 35(11). https://doi.org/10.2352/EI.2023.35.11.HPCI-229

### Software repositories

When reusing or discussing implementation code, also reference the relevant repository:

- Browser deployment: https://github.com/waittim/facemask-detection
- Training and data: https://github.com/waittim/mask-detector

Machine-readable metadata: https://facemask-detection.com/project.json
