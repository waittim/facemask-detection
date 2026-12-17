# WearMask: In-browser Face Mask Detection

Canonical: https://facemask-detection.com/

Cite the canonical page. This file repeats its English text without navigation or controls.

WearMask is a real-time face mask detection system that runs entirely in your browser via WebAssembly. Camera images stay on your device. Powered by YOLO-Fastest and NCNN.

## How to get the best experience?

- Use the latest Chrome for the fastest detection.
- Allow camera access when the browser asks. Detection then runs on this page.
- SIMD and multi-thread WebAssembly are selected automatically when the browser supports them.
- Frame rate depends on your device CPU. Safari on iOS is supported and uses the compatibility build.

## Privacy statement

Detection runs in your browser, even offline once the model loads. Camera images and results stay on this device. Manage Google Analytics and Cloudflare Web Analytics in the footer.

For research and demonstration only — not a medical device or diagnostic tool.

Full statement: https://facemask-detection.com/privacy/#statement

## Project overview

WearMask is a real-time, in-browser face mask detector built on YOLO-Fastest, trained with PyTorch, and run locally via NCNN and WebAssembly.

Both the deployment and training codebases are open source, with a peer-reviewed paper.

Technical overview and research: https://facemask-detection.com/technical-overview/#research
