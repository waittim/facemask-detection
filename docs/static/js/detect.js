/* WearMask in-browser detection. One animation loop, one pair of video listeners. */
(function () {
    'use strict';

    var MAX_DETECTIONS = 20;
    var DETECTION_STRIDE = 6;
    var started = false;

    function initializeDetection(translations) {
        if (started) return;
        started = true;

        var Module = window.Module = window.Module || {};
        var hasSimd = false;
        var hasThreads = false;
        var hardwareKnown = false;
        var wasmModuleLoaded = false;

        var classNames = resolveTranslation('detection.labels', ['background', 'No Mask', 'Mask']);
        var detectionStatus = {
            welcome: resolveTranslation('detection.status.welcome', 'Welcome!'),
            maskWarning: resolveTranslation('detection.status.maskWarning', 'Please wear a mask!')
        };
        var loadingLabel = resolveTranslation('status.loading', 'Loading...');

        var isDetectionPaused = false;
        var currentFacingMode = 'user';
        var lastFrameTime = performance.now();
        var frameCount = 0;
        var currentFps = 0;
        var currentStream = null;
        var streamGeneration = 0;

        var INFER_W = 320;
        var INFER_H = 240;
        var INFER_INTERVAL_MS = 80;
        var TELEMETRY_UPDATE_MS = 500;
        var performanceModeEnabled = true;
        var inferCanvas = null;
        var inferCtx = null;
        var cachedDetections = [];
        var cachedMaskCount = 0;
        var cachedNoMaskCount = 0;
        var cachedRemindCtx = '';
        var lastInferTime = 0;
        var inferInFlight = false;
        var lastTelemetryUpdate = 0;
        var lastStatusKey = '';
        var dst = null;
        var dstByteLength = 0;
        var resultarray = null;
        var resultbuffer = null;
        var lastInferLatency = 0;
        var filterRunning = false;
        var frameLogged = false;
        var modelFailed = false;

        var video = document.getElementById('video');
        var canvas = document.getElementById('canvas');
        var ctx = canvas.getContext('2d');

        try {
            performanceModeEnabled = localStorage.getItem('wearmask.performance_mode') !== 'false';
        } catch (e) {}

        window.WearMaskUpdateDetectionI18n = function () {
            classNames = resolveTranslation('detection.labels', ['background', 'No Mask', 'Mask']);
            detectionStatus = {
                welcome: resolveTranslation('detection.status.welcome', 'Welcome!'),
                maskWarning: resolveTranslation('detection.status.maskWarning', 'Please wear a mask!')
            };
            loadingLabel = resolveTranslation('status.loading', 'Loading...');
            cachedRemindCtx = cachedNoMaskCount > 0 ? detectionStatus.maskWarning : detectionStatus.welcome;
            lastStatusKey = '';
            updateTelemetryUI(true);
            syncControlLabels();
            if (hardwareKnown) refreshHardwareBadges();
            if (modelFailed) showModelError();
        };

        function syncControlLabels() {
            var btnPause = document.getElementById('btn-pause');
            var labelPause = document.getElementById('label-pause');
            var btnFlip = document.getElementById('btn-flip');
            var btnSnapshot = document.getElementById('btn-snapshot');
            var btnToggleTelemetry = document.getElementById('btn-toggle-telemetry');
            if (btnPause) {
                var pauseKey = isDetectionPaused ? 'controls.resume' : 'controls.pause';
                var pauseFallback = isDetectionPaused ? 'Resume' : 'Pause';
                var pauseText = resolveTranslation(pauseKey, pauseFallback);
                btnPause.setAttribute('aria-label', pauseText);
                if (labelPause) labelPause.textContent = pauseText;
            }
            if (btnFlip) btnFlip.setAttribute('aria-label', resolveTranslation('controls.switchCamera', 'Switch camera'));
            if (btnSnapshot) btnSnapshot.setAttribute('aria-label', resolveTranslation('controls.snapshot', 'Take snapshot'));
            if (btnToggleTelemetry) btnToggleTelemetry.setAttribute('aria-label', resolveTranslation('controls.toggleTelemetry', 'Toggle dashboard'));
        }

        Module.onRuntimeInitialized = function () {
            wasmModuleLoaded = true;
            var loadingOverlay = document.getElementById('loading-overlay');
            var statusBanner = document.getElementById('status-banner');
            var remindElement = document.getElementById('remind');
            var cameraError = document.getElementById('camera-error-overlay');
            if (loadingOverlay) {
                setTimeout(function () {
                    loadingOverlay.classList.add('hidden');
                    var cameraBlocked = cameraError && !cameraError.classList.contains('hidden');
                    if (statusBanner && !cameraBlocked) {
                        setRemindText(remindElement, detectionStatus.welcome, 'status-neutral');
                        statusBanner.classList.remove('hidden');
                    }
                }, 300);
            }
            if (video.srcObject && !video.paused && !video.ended) startFilter();
        };

        function refreshHardwareBadges() {
            updateHardwareBadges(
                'accel-simd',
                hasSimd,
                resolveTranslation('telemetry.simdActive', 'SIMD enabled'),
                resolveTranslation('telemetry.simdInactive', 'SIMD off')
            );
            updateHardwareBadges(
                'accel-threads',
                hasThreads,
                resolveTranslation('telemetry.threadsActive', 'Multi-thread'),
                resolveTranslation('telemetry.threadsInactive', 'Single thread')
            );
        }

        function updateHardwareBadges(id, isActive, activeText, inactiveText) {
            var el = document.getElementById(id);
            if (!el) return;
            el.className = isActive ? 'accel-badge active' : 'accel-badge inactive';
            var label = el.querySelector('.accel-badge-label');
            if (label) label.textContent = isActive ? activeText : inactiveText;
        }

        function showModelError() {
            modelFailed = true;
            var loadingOverlay = document.getElementById('loading-overlay');
            if (!loadingOverlay) return;
            var spinner = loadingOverlay.querySelector('.spinner');
            if (spinner) spinner.classList.add('hidden');
            var title = loadingOverlay.querySelector('[data-i18n="overlay.initializing"]');
            if (title) title.textContent = resolveTranslation('overlay.failed', 'Could not load the on-device model.');
        }

        function loadWasmModule(moduleName) {
            Module.locateFile = function (path) {
                var modelDir = moduleName.substring(0, moduleName.lastIndexOf('/') + 1);
                return modelDir + path;
            };
            return fetch(moduleName + '.wasm').then(function (response) {
                if (!response.ok) throw new Error('HTTP ' + response.status + ' for ' + moduleName + '.wasm');
                return response.arrayBuffer();
            }).then(function (buffer) {
                Module.wasmBinary = buffer;
                return new Promise(function (resolve, reject) {
                    var script = document.createElement('script');
                    script.src = moduleName + '.js';
                    script.onload = function () { resolve(); };
                    script.onerror = function () { reject(new Error('Failed to load ' + moduleName + '.js')); };
                    document.body.appendChild(script);
                });
            });
        }

        var fastModule = 'static/model/yolo';
        var compatModule = 'static/model/ios/yolo-ios';

        wasmFeatureDetect.simd().then(function (simdSupported) {
            hasSimd = !!simdSupported;
            return wasmFeatureDetect.threads();
        }).then(function (threadsSupported) {
            hasThreads = !!threadsSupported;
            hardwareKnown = true;
            refreshHardwareBadges();
            var preferFast = hasSimd && hasThreads;
            if (!preferFast) return loadWasmModule(compatModule);
            return loadWasmModule(fastModule).catch(function (err) {
                console.error('Fast inference build failed; using the compatibility build.', err);
                hasSimd = false;
                hasThreads = false;
                refreshHardwareBadges();
                return loadWasmModule(compatModule);
            });
        }).catch(function (err) {
            console.error('Failed to load the inference module.', err);
            showModelError();
        });

        function getInferContext() {
            if (!inferCanvas) {
                inferCanvas = document.createElement('canvas');
                inferCanvas.width = INFER_W;
                inferCanvas.height = INFER_H;
                inferCtx = inferCanvas.getContext('2d', { willReadFrequently: true });
            }
            return inferCtx;
        }

        function ensureDstBuffer(byteLength) {
            if (!dst || dstByteLength !== byteLength) {
                if (dst && typeof _free === 'function') _free(dst);
                dst = _malloc(byteLength);
                dstByteLength = byteLength;
            }
        }

        function ensureResultBuffer() {
            if (!resultarray) resultarray = new Float32Array(DETECTION_STRIDE * MAX_DETECTIONS);
            if (!resultbuffer) {
                resultbuffer = _malloc(DETECTION_STRIDE * MAX_DETECTIONS * Float32Array.BYTES_PER_ELEMENT);
                HEAPF32.set(resultarray, resultbuffer / Float32Array.BYTES_PER_ELEMENT);
            }
        }

        function drawVideoFrame(target, width, height) {
            target.save();
            target.scale(-1, 1);
            target.drawImage(video, -width, 0, width, height);
            target.restore();
        }

        function readResultArray() {
            var start = resultbuffer / Float32Array.BYTES_PER_ELEMENT;
            return HEAPF32.subarray(start, start + DETECTION_STRIDE * MAX_DETECTIONS);
        }

        function parseDetectionResults(values, scaleX, scaleY) {
            var detections = [];
            var remindCtx = detectionStatus.welcome;
            var maskCount = 0;
            var noMaskCount = 0;
            var sx = scaleX || 1;
            var sy = scaleY || 1;

            for (var i = 0; i < MAX_DETECTIONS; i++) {
                var label = values[i * DETECTION_STRIDE + 0];
                var prob = values[i * DETECTION_STRIDE + 1];
                var bboxX = values[i * DETECTION_STRIDE + 2] * sx;
                var bboxY = values[i * DETECTION_STRIDE + 3] * sy;
                var bboxW = values[i * DETECTION_STRIDE + 4] * sx;
                var bboxH = values[i * DETECTION_STRIDE + 5] * sy;
                if (label == -233) continue;

                var colorBase;
                var colorBg;
                if (label == 1) {
                    noMaskCount++;
                    colorBase = 'rgba(239, 68, 68, 1)';
                    colorBg = 'rgba(239, 68, 68, 0.25)';
                    remindCtx = detectionStatus.maskWarning;
                } else {
                    maskCount++;
                    colorBase = 'rgba(16, 185, 129, 1)';
                    colorBg = 'rgba(16, 185, 129, 0.25)';
                    if (remindCtx !== detectionStatus.maskWarning) remindCtx = detectionStatus.welcome;
                }

                detections.push({
                    label: label,
                    prob: prob,
                    x: bboxX,
                    y: bboxY,
                    w: bboxW,
                    h: bboxH,
                    colorBase: colorBase,
                    colorBg: colorBg
                });
            }

            return {
                detections: detections,
                maskCount: maskCount,
                noMaskCount: noMaskCount,
                remind_ctx: remindCtx
            };
        }

        function drawDetections(target, detections) {
            for (var i = 0; i < detections.length; i++) {
                var det = detections[i];
                var labelText = classNames[det.label] + ' ' + Math.round(det.prob * 100) + '%';
                target.fillStyle = det.colorBg;
                target.fillRect(det.x, det.y, det.w, det.h);
                target.lineWidth = 3;
                target.strokeStyle = det.colorBase;
                target.lineJoin = 'round';
                target.strokeRect(det.x, det.y, det.w, det.h);
                target.font = 'bold 14px system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
                var textWidth = target.measureText(labelText).width;
                var textHeight = 22;
                var padding = 8;
                var labelX = det.x;
                var labelY = det.y - 28;
                if (labelY < 0) labelY = det.y + 8;
                target.fillStyle = det.colorBase;
                target.beginPath();
                if (target.roundRect) {
                    target.roundRect(labelX, labelY, textWidth + padding * 2, textHeight + 4, 6);
                } else {
                    target.rect(labelX, labelY, textWidth + padding * 2, textHeight + 4);
                }
                target.fill();
                target.fillStyle = '#ffffff';
                target.textBaseline = 'middle';
                target.fillText(labelText, labelX + padding, labelY + (textHeight + 4) / 2);
            }
        }

        function applyDetectionState(parsed) {
            cachedDetections = parsed.detections;
            cachedMaskCount = parsed.maskCount;
            cachedNoMaskCount = parsed.noMaskCount;
            cachedRemindCtx = parsed.remind_ctx;
        }

        function updateTelemetryUI(force) {
            var now = performance.now();
            if (!force && now - lastTelemetryUpdate < TELEMETRY_UPDATE_MS) return;
            lastTelemetryUpdate = now;

            var fpsEl = document.getElementById('metric-fps');
            if (fpsEl) fpsEl.textContent = currentFps;
            var latencyEl = document.getElementById('metric-latency');
            if (latencyEl) latencyEl.textContent = lastInferLatency > 0 ? lastInferLatency.toFixed(1) + ' ms' : '--';
            var maskCountEl = document.getElementById('metric-mask-count');
            var noMaskCountEl = document.getElementById('metric-nomask-count');
            if (maskCountEl) maskCountEl.textContent = cachedMaskCount;
            if (noMaskCountEl) noMaskCountEl.textContent = cachedNoMaskCount;
            updateStatus(cachedRemindCtx, cachedMaskCount, cachedNoMaskCount);
        }

        function inferFromContext(source, srcW, srcH, scaleX, scaleY) {
            var t0 = performance.now();
            var imageData = source.getImageData(0, 0, srcW, srcH);
            ensureDstBuffer(imageData.data.length);
            HEAPU8.set(imageData.data, dst);
            _yolo_ncnn(dst, srcW, srcH, resultbuffer);
            lastInferLatency = performance.now() - t0;
            return parseDetectionResults(readResultArray(), scaleX, scaleY);
        }

        function inferenceReady() {
            return wasmModuleLoaded && typeof _yolo_ncnn === 'function' && typeof _malloc === 'function';
        }

        function renderFrame() {
            if (!video.srcObject || video.readyState < 2 || video.paused || video.ended || isDetectionPaused) return;

            var now = performance.now();
            frameCount++;
            if (now - lastFrameTime >= 1000) {
                currentFps = Math.round((frameCount * 1000) / (now - lastFrameTime));
                frameCount = 0;
                lastFrameTime = now;
            }

            var viewW = canvas.width;
            var viewH = canvas.height;
            drawVideoFrame(ctx, viewW, viewH);
            if (!inferenceReady()) return;
            ensureResultBuffer();

            if (performanceModeEnabled) {
                if (!inferInFlight && now - lastInferTime >= INFER_INTERVAL_MS) {
                    lastInferTime = now;
                    inferInFlight = true;
                    try {
                        var ictx = getInferContext();
                        drawVideoFrame(ictx, INFER_W, INFER_H);
                        applyDetectionState(inferFromContext(ictx, INFER_W, INFER_H, viewW / INFER_W, viewH / INFER_H));
                    } finally {
                        inferInFlight = false;
                    }
                }
                drawDetections(ctx, cachedDetections);
                updateTelemetryUI(false);
            } else {
                applyDetectionState(inferFromContext(ctx, viewW, viewH, 1, 1));
                drawDetections(ctx, cachedDetections);
                updateTelemetryUI(true);
            }
        }

        function sFilter() {
            try {
                renderFrame();
            } catch (err) {
                if (!frameLogged) {
                    console.error('Detection frame failed', err);
                    frameLogged = true;
                }
            }
            window.requestAnimationFrame(sFilter);
        }

        function startFilter() {
            if (filterRunning || !wasmModuleLoaded) return;
            filterRunning = true;
            cachedRemindCtx = detectionStatus.welcome;
            sFilter();
        }

        function stopStreamTracks(stream) {
            if (!stream) return;
            stream.getTracks().forEach(function (track) { track.stop(); });
        }

        function initializeStream() {
            var generation = ++streamGeneration;
            stopStreamTracks(currentStream);
            currentStream = null;
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                toggleCameraModal(false);
                return;
            }
            var constraints = {
                audio: false,
                video: { width: 640, height: 480, facingMode: currentFacingMode }
            };
            navigator.mediaDevices.getUserMedia(constraints).then(function (mediaStream) {
                if (generation !== streamGeneration) {
                    stopStreamTracks(mediaStream);
                    return;
                }
                currentStream = mediaStream;
                video.srcObject = mediaStream;
                toggleCameraModal(true);
                var playPromise = video.play();
                if (playPromise && typeof playPromise.catch === 'function') playPromise.catch(function () {});
            }).catch(function (err) {
                if (generation !== streamGeneration) return;
                console.log('Camera error:', err && err.message ? err.message : err);
                toggleCameraModal(false);
            });
        }

        video.addEventListener('play', function () {
            startFilter();
        });

        video.addEventListener('loadedmetadata', function () {
            if (video.videoWidth > 0 && video.videoHeight > 0) {
                var viewW = 640;
                var viewH = viewW / (video.videoWidth / video.videoHeight);
                canvas.width = viewW;
                canvas.height = viewH;
            }
        });

        function setRemindText(remindElement, statusText, pillKind) {
            if (!remindElement) return;
            remindElement.className = 'status-pill ' + pillKind + ' inline-flex items-center space-x-3';
            remindElement.textContent = statusText;
        }

        function updateStatus(remindCtx, maskCount, noMaskCount) {
            var remindElement = document.getElementById('remind');
            var statusBanner = document.getElementById('status-banner');
            var stageElement = document.getElementById('video-stage');
            if (!remindElement) return;

            var statusKey = (noMaskCount > 0 ? 'warn' : (maskCount > 0 ? 'ok' : 'neutral')) + '|' + (remindCtx || loadingLabel);
            if (statusKey === lastStatusKey) return;
            lastStatusKey = statusKey;

            if (statusBanner) {
                statusBanner.classList.remove('hidden');
                statusBanner.setAttribute('aria-live', noMaskCount > 0 ? 'assertive' : 'polite');
            }

            if (noMaskCount > 0) {
                setRemindText(remindElement, remindCtx || loadingLabel, 'status-warn');
                if (stageElement) stageElement.className = 'video-stage w-full mx-auto status-nomask';
            } else if (maskCount > 0) {
                setRemindText(remindElement, remindCtx || loadingLabel, 'status-ok');
                if (stageElement) stageElement.className = 'video-stage w-full mx-auto status-mask';
            } else {
                setRemindText(remindElement, remindCtx || loadingLabel, 'status-neutral');
                if (stageElement) stageElement.className = 'video-stage w-full mx-auto';
            }
        }

        function setupPerformanceToggle() {
            var toggle = document.getElementById('toggle-perf-mode');
            if (!toggle) return;
            toggle.checked = performanceModeEnabled;
            toggle.addEventListener('change', function () {
                if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('selection');
                performanceModeEnabled = toggle.checked;
                try {
                    localStorage.setItem('wearmask.performance_mode', performanceModeEnabled ? 'true' : 'false');
                } catch (e) {}
                dstByteLength = 0;
                cachedDetections = [];
                cachedMaskCount = 0;
                cachedNoMaskCount = 0;
                cachedRemindCtx = detectionStatus.welcome;
                lastStatusKey = '';
            });
        }

        function setupInteractiveControls() {
            var btnPause = document.getElementById('btn-pause');
            var iconPause = document.getElementById('icon-pause');
            var iconPlay = document.getElementById('icon-play');
            var labelPause = document.getElementById('label-pause');
            var btnFlip = document.getElementById('btn-flip');
            var btnSnapshot = document.getElementById('btn-snapshot');
            var btnToggleTelemetry = document.getElementById('btn-toggle-telemetry');
            syncControlLabels();

            if (btnPause) {
                btnPause.addEventListener('click', function () {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('light');
                    isDetectionPaused = !isDetectionPaused;
                    btnPause.classList.toggle('active', isDetectionPaused);
                    btnPause.setAttribute('aria-pressed', isDetectionPaused ? 'true' : 'false');
                    if (isDetectionPaused) {
                        iconPause.classList.add('hidden');
                        iconPlay.classList.remove('hidden');
                    } else {
                        iconPlay.classList.add('hidden');
                        iconPause.classList.remove('hidden');
                    }
                    syncControlLabels();
                });
            }

            if (btnFlip) {
                btnFlip.addEventListener('click', function () {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('light');
                    currentFacingMode = currentFacingMode === 'user' ? 'environment' : 'user';
                    initializeStream();
                    showToast(resolveTranslation('toast.switchingCamera', 'Switching camera...'));
                });
            }

            var btnRetryCamera = document.getElementById('btn-retry-camera');
            if (btnRetryCamera) {
                btnRetryCamera.addEventListener('click', function () {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('medium');
                    initializeStream();
                    showToast(resolveTranslation('toast.retryCamera', 'Retrying camera...'));
                });
            }

            if (btnSnapshot) {
                btnSnapshot.addEventListener('click', function () {
                    if (!canvas) return;
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('medium');
                    var link = document.createElement('a');
                    link.download = 'wearmask_snapshot_' + Date.now() + '.png';
                    link.href = canvas.toDataURL('image/png');
                    link.click();
                    showToast(resolveTranslation('toast.snapshotSaved', 'Snapshot saved'));
                });
            }

            var btnCloseTelemetry = document.getElementById('btn-close-telemetry');
            var workspaceGrid = document.getElementById('workspace-grid');
            var telemetryCol = document.getElementById('telemetry-col');
            var isTelemetryVisible = false;
            try { isTelemetryVisible = localStorage.getItem('wearmask.telemetry_visible') === 'true'; } catch (e) {}

            function applyTelemetryVisibility(visible) {
                isTelemetryVisible = visible;
                try { localStorage.setItem('wearmask.telemetry_visible', visible ? 'true' : 'false'); } catch (e) {}
                if (btnToggleTelemetry) {
                    btnToggleTelemetry.classList.toggle('active', visible);
                    btnToggleTelemetry.setAttribute('aria-expanded', visible ? 'true' : 'false');
                }
                if (!telemetryCol || !workspaceGrid) return;
                workspaceGrid.classList.toggle('is-telemetry-collapsed', !visible);
                telemetryCol.setAttribute('aria-hidden', visible ? 'false' : 'true');
            }

            if (workspaceGrid) workspaceGrid.classList.add('no-transition');
            applyTelemetryVisibility(isTelemetryVisible);
            requestAnimationFrame(function () {
                requestAnimationFrame(function () {
                    if (workspaceGrid) workspaceGrid.classList.remove('no-transition');
                });
            });

            if (btnToggleTelemetry) {
                btnToggleTelemetry.addEventListener('click', function () {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('selection');
                    applyTelemetryVisibility(!isTelemetryVisible);
                });
            }

            if (btnCloseTelemetry) {
                btnCloseTelemetry.addEventListener('click', function () {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('selection');
                    applyTelemetryVisibility(false);
                    if (btnToggleTelemetry) btnToggleTelemetry.focus();
                });
            }

            setupTelemetryGesture(applyTelemetryVisibility, function () { return isTelemetryVisible; });
        }

        function setupTelemetryGesture(applyTelemetryVisibility, isVisible) {
            var panel = document.querySelector('.telemetry-panel');
            var telemetryCol = document.getElementById('telemetry-col');
            var handleBar = document.querySelector('.telemetry-drag-handle-bar');
            var header = document.querySelector('.telemetry-panel-header');
            if (!panel || !telemetryCol) return;

            var startY = 0;
            var currentY = 0;
            var isDragging = false;
            var history = [];
            var panelHeight = 0;

            function rubberband(overshoot, dimension, constant) {
                constant = constant || 0.55;
                return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot));
            }

            function project(initialVelocity, decelerationRate) {
                decelerationRate = decelerationRate || 0.998;
                return (initialVelocity / 1000) * decelerationRate / (1 - decelerationRate);
            }

            function onPointerDown(e) {
                if (window.innerWidth >= 1024 || !isVisible()) return;
                if (e.target && e.target.closest && e.target.closest('button, input, a, label')) return;
                startY = e.clientY;
                currentY = 0;
                isDragging = false;
                panelHeight = panel.offsetHeight || 320;
                history = [{ y: e.clientY, time: performance.now() }];
                var captureTarget = handleBar || header || panel;
                try { captureTarget.setPointerCapture(e.pointerId); } catch (err) {}
            }

            function onPointerMove(e) {
                if (!history.length || window.innerWidth >= 1024 || !isVisible()) return;
                var now = performance.now();
                var rawDelta = e.clientY - startY;
                if (!isDragging) {
                    if (Math.abs(rawDelta) > 8) {
                        isDragging = true;
                        panel.style.transition = 'none';
                    } else {
                        return;
                    }
                }
                history.push({ y: e.clientY, time: now });
                if (history.length > 5) history.shift();
                if (rawDelta < 0) currentY = -rubberband(Math.abs(rawDelta), panelHeight, 0.55);
                else currentY = rawDelta;
                panel.style.transform = 'translateY(' + currentY + 'px)';
            }

            function onPointerUp() {
                if (!isDragging) {
                    history = [];
                    return;
                }
                isDragging = false;
                panel.style.transition = 'transform var(--ws-duration) var(--ws-ease)';
                var velocity = 0;
                if (history.length >= 2) {
                    var first = history[0];
                    var last = history[history.length - 1];
                    var dt = (last.time - first.time) / 1000;
                    if (dt > 0.001) velocity = (last.y - first.y) / dt;
                }
                history = [];
                var projected = currentY + project(velocity);
                var shouldDismiss = (projected > panelHeight * 0.35 && currentY > 30) || (velocity > 380 && currentY > 20);
                if (shouldDismiss) {
                    if (window.WearMaskHaptics) window.WearMaskHaptics.trigger('light');
                    panel.style.transform = '';
                    panel.style.transition = '';
                    applyTelemetryVisibility(false);
                } else {
                    panel.style.transform = '';
                    setTimeout(function () { panel.style.transition = ''; }, 350);
                }
            }

            var dragTarget = handleBar || header;
            if (!dragTarget) return;
            dragTarget.addEventListener('pointerdown', onPointerDown);
            dragTarget.addEventListener('pointermove', onPointerMove);
            dragTarget.addEventListener('pointerup', onPointerUp);
            dragTarget.addEventListener('pointercancel', onPointerUp);
        }

        var toastHideTimer = null;
        function showToast(msg) {
            var toast = document.getElementById('toast-msg');
            if (!toast) return;
            toast.textContent = msg;
            toast.classList.remove('show');
            void toast.offsetWidth;
            toast.classList.add('show');
            if (toastHideTimer) clearTimeout(toastHideTimer);
            toastHideTimer = setTimeout(function () { toast.classList.remove('show'); }, 2200);
        }

        function toggleCameraModal(success) {
            var overlay = document.getElementById('camera-error-overlay');
            var statusBanner = document.getElementById('status-banner');
            var loadingOverlay = document.getElementById('loading-overlay');
            if (!overlay) return;
            if (success) {
                overlay.classList.add('hidden');
            } else {
                overlay.classList.remove('hidden');
                if (loadingOverlay) loadingOverlay.classList.add('hidden');
                if (statusBanner) statusBanner.classList.add('hidden');
            }
        }

        function resolveTranslation(path, fallback) {
            if (window.WearMaskI18n) return WearMaskI18n.t(path, fallback);
            if (!translations || !path) return fallback;
            var value = path.split('.').reduce(function (acc, key) {
                return acc && acc[key] !== undefined ? acc[key] : undefined;
            }, translations);
            return value !== undefined ? value : fallback;
        }

        function ready(fn) {
            if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', fn);
            else fn();
        }

        ready(function () {
            setupInteractiveControls();
            setupPerformanceToggle();
            initializeStream();
        });
    }

    window.WearMaskOnI18nReady = function (dict) {
        initializeDetection(dict || {});
    };
    window.WearMaskOnI18nChange = function () {
        if (typeof window.WearMaskUpdateDetectionI18n === 'function') {
            window.WearMaskUpdateDetectionI18n();
        }
    };
})();
