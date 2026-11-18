# WearMask: In-browser Face Mask Detection

Canonical: https://facemask-detection.com/about/

Cite the canonical page. This file repeats its English text without navigation.

WearMask is an open-source, real-time face mask detection system that runs entirely inside a web browser. The project is also published as [WearMask: Fast in-browser face mask detection with serverless edge computing for COVID-19](https://doi.org/10.2352/EI.2023.35.11.HPCI-229).

## What is WearMask?

WearMask (Web-based Efficient AI Recognition of Masks) detects whether people in a webcam feed appear to be wearing a face mask. Unlike cloud-based vision services, all inference happens on the user's device. No camera images or video are uploaded to an application server.

## How is it different from cloud vision?

- Privacy: Camera data never leaves the browser.
- Serverless: No backend GPU or inference API is required.
- Edge computing: Detection runs on the user's CPU via WebAssembly.
- Open source: Deployment and training code are publicly available.

## What does fully local inference mean?

After the page loads the WebAssembly model, detection runs on each video frame inside the browser. The application does not send images, video, or detection results to a WearMask server. You can disconnect from the internet after the model has loaded and detection will continue to work.

## Author and institution

Primary author: [Zekun Wang](https://github.com/waittim) ([ORCID](https://orcid.org/0000-0001-8631-7022) · [LinkedIn](https://www.linkedin.com/in/zekun-wang/))

Institution: [Vanderbilt University Data Science Institute](https://www.vanderbilt.edu/datascience/)

Research supported in part by the U.S. National Science Foundation.

## Project timeline

- First public release: November 2020 (browser demo and open-source code)
- Research paper published: 2023 (Electronic Imaging)
- UI Modernization & Telemetry: July 2026

## Related resources

- [Live demo](https://facemask-detection.com/)
- [Deployment repository (this project)](https://github.com/waittim/facemask-detection)
- [Training repository](https://github.com/waittim/mask-detector)
- [Research paper (DOI)](https://doi.org/10.2352/EI.2023.35.11.HPCI-229)
- [Early project write-up (2020)](https://www.zekun.blog/2020/12/01/mask-detection-report/)
- [Machine-readable project facts (JSON)](https://facemask-detection.com/project.json)

Important: WearMask is a research and demonstration system, not a medical device or diagnostic tool. See [known limitations](https://facemask-detection.com/privacy/#limitations).
