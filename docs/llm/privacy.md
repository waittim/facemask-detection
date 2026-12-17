# Privacy & Limitations

Canonical: https://facemask-detection.com/privacy/

Cite the canonical page. This file repeats its English text without navigation.

How WearMask handles camera data, user privacy commitments, and known system boundaries.

## Client-side processing

WearMask performs all face mask detection entirely inside your web browser using WebAssembly. Camera frames are processed locally on your device. No images, video, or detection results are uploaded to a WearMask application server.

### What is not collected

- Zero image storage: Camera images or video are never stored or uploaded remotely.
- Local detection results: Detection results are never transmitted to backend databases.
- No account required: No registration, sign-in, or personal identification is needed.

## Offline Operation

After the WebAssembly model files are loaded, detection can continue even if you disconnect from the internet. The initial page load requires network access to download the application and model assets.

## Analytics settings

Google Analytics 4 measures visits and engagement. Google receives the page path, referring site, browser and device details, and validated UTM campaign tags from the link. Advertising features are off. Camera images, snapshots and detection results stay on your device.

Cloudflare estimates your region from your network. Google Analytics cookies are on by default in the US, Australia, New Zealand, Japan and Hong Kong. Elsewhere, or if the region is unknown, Google receives cookieless signals until you allow cookies.

Cloudflare Web Analytics measures page views, visits and load times without cookies. We skip this measurement in the European Economic Area, the UK and Switzerland, and when the region is unknown.

Use Analytics settings in the footer to change your choice. This browser remembers permission for 180 days. Declining stops both analytics tools and clears this site’s Google Analytics cookies. Your refusal lasts until you change your choice or clear site data.

[How Google uses data from this site](https://policies.google.com/technologies/partner-sites)

[How Cloudflare measures traffic](https://developers.cloudflare.com/speed/observatory/rum-beacon/#privacy-information)

## System Limitations & Scope

Canonical section: https://facemask-detection.com/privacy/#limitations

Not a medical device. WearMask is a research prototype and public demonstration. It must not be used for medical diagnosis, clinical decision-making, or regulatory compliance without independent validation.

### Detection Accuracy & Edge Cases

- Detection performance depends on camera resolution, lighting, and frame rates.
- Low light, heavy shadows, or strong backlighting may reduce accuracy.
- Extreme side angles, small faces, or heavy physical occlusions may cause missed detections.
- The model evaluates visual mask presence, not medical filter rating or seal tightness.

### Browser & Hardware Dependencies

- Inference speed varies across devices depending on CPU capabilities.
- Modern Chrome with WebAssembly SIMD and multi-threading provides optimal performance.
- Safari on iOS is supported but typically runs at a lower frame rate.
- Older browsers without WebAssembly support cannot run the demo.

### Scope of use

- Designed for research, education, and demonstration purposes.
- Not validated for high-stakes public health enforcement.
- Does not verify mask type (N95, surgical, cloth) or proper coverage beyond visual detection.
- May produce false positives or false negatives in real-world conditions.

### Model and data

- Trained on a specific dataset; generalization to all populations and environments is not guaranteed.
- Model weights and architecture reflect 2020–2023 research; no continuous retraining is provided.

## Full Legal Service Statement

Canonical section: https://facemask-detection.com/privacy/#statement

By using the WearMask detection service (the "Service"), you agree to the following terms. If you do not agree, please stop using this service immediately.

### 1. Service Content & Usage

This service is provided as a web page. Upon granting camera access in your browser, the system runs on-device AI computer vision models to perform real-time mask detection and provide visual alerts.

### 2. Privacy & Data Protection

#### 2.1 Local Processing & No Biometrics

Powered by WebAssembly, all image processing and neural network inference execute locally in your browser. WearMask does not store facial images, nor does it extract or construct any biometric facial recognition templates.

#### 2.2 Zero Audio & Video Uploads

Camera video feeds, frames, and audio never leave your device and are never transmitted to remote servers or third-party cloud infrastructure.

#### 2.3 Permission Revocation

You may revoke or reset camera access permissions at any time through your browser's site settings. Once permissions are revoked, mask detection operations cease immediately.

#### 2.4 Technical Access Logs

Hosting providers may log IP addresses, browser details and request times to deliver and secure the site. These server logs are separate from optional browser analytics.

### 3. Technical Limitations & Disclaimer

#### 3.1 Advisory Only (Non-Medical)

Computer vision accuracy is subject to lighting conditions, occlusions, camera angle, and hardware performance, which may result in false positives or missed detections. Detection outputs serve strictly as informational guidance and do not constitute medical diagnosis or official public health regulatory compliance verification.

#### 3.2 Limitation of Liability

To the fullest extent permitted by law, WearMask and its contributors disclaim liability for any direct, indirect, or incidental damages (including regulatory fines, health consequences, or business interruption) arising from use or inability to use this service.

### 4. User Conduct & Intellectual Property

#### 4.1 Compliance & Fair Use

You agree to use this service in compliance with all applicable laws and regulations and agree not to engage in malicious attacks, service disruption, or unauthorized security testing.

#### 4.2 Intellectual Property

Interface designs, model assets, and project materials are protected by applicable intellectual property rights and open-source licenses. Commercial redistribution or misappropriation without authorization is prohibited.

### 5. Notice & Policy Updates

We may update this statement to reflect changes in regulatory policy or technology. Revised statements become effective upon publication on this site. Please review this page periodically.

### 6. Contact Information

If you have questions, feedback, or inquiries regarding this statement, please reach out via [GitHub Issues](https://github.com/waittim/facemask-detection/issues) or email [feedback@facemask-detection.com](mailto:feedback@facemask-detection.com).

Updated December 16, 2026
