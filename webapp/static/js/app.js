/**
 * CANOPY // Earth Observation & Forest Dynamics Laboratory
 * Minimalist Remote Sensing Client Engine
 */

document.addEventListener("DOMContentLoaded", () => {
    // Theme Management (Light / Dark Mode)
    const themeToggleBtn = document.getElementById("theme-toggle");
    const currentTheme = localStorage.getItem("canopy_theme") || "light";
    document.documentElement.setAttribute("data-theme", currentTheme);

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener("click", () => {
            const nextTheme = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
            document.documentElement.setAttribute("data-theme", nextTheme);
            localStorage.setItem("canopy_theme", nextTheme);
        });
    }

    // Interactive Split Slider Elements
    const splitBox = document.getElementById("split-box");
    const splitDivider = document.getElementById("split-divider");
    const splitClipped = document.getElementById("split-clipped");
    const imgBaseline = document.getElementById("img-baseline");
    const imgSurveillance = document.getElementById("img-surveillance");

    // Quad View Elements
    const quadT1 = document.getElementById("quad-t1");
    const quadT2 = document.getElementById("quad-t2");
    const quadOverlay = document.getElementById("quad-overlay");
    const quadMask = document.getElementById("quad-mask");

    // Density Map & Mask Elements
    const imgHeatmap = document.getElementById("img-heatmap");
    const imgMask = document.getElementById("img-mask");

    // Inputs & Form Controls
    const analysisForm = document.getElementById("analysis-form");
    const fileT1 = document.getElementById("file-t1");
    const fileT2 = document.getElementById("file-t2");
    const labelT1 = document.getElementById("label-t1");
    const labelT2 = document.getElementById("label-t2");
    const threshInput = document.getElementById("thresh-input");
    const threshDisplay = document.getElementById("thresh-display");
    const runBtn = document.getElementById("run-btn");
    const btnSpinner = document.getElementById("btn-spinner");
    const btnIconPlay = document.getElementById("btn-icon-play");
    const btnTextLabel = document.getElementById("btn-text-label");

    // KPI & Telemetry Elements
    const alertBadge = document.getElementById("alert-badge");
    const alertHeading = document.getElementById("alert-heading");
    const alertDesc = document.getElementById("alert-desc");
    const statLossPct = document.getElementById("stat-loss-pct");
    const statRetention = document.getElementById("stat-retention");
    const statAreaHa = document.getElementById("stat-area-ha");
    const statAreaKm = document.getElementById("stat-area-km");
    const statCarbon = document.getElementById("stat-carbon");
    const statVehicles = document.getElementById("stat-vehicles");
    const btnDownloadMask = document.getElementById("btn-download-mask");
    const sessionTag = document.getElementById("session-tag");

    let isSliding = false;
    let latestAnalysisData = null;

    // ==========================================================================
    // 1. COMPARISON SLIDER SWIPE LOGIC
    // ==========================================================================
    function moveSplitDivider(clientX) {
        if (!splitBox) return;
        const rect = splitBox.getBoundingClientRect();
        let posX = clientX - rect.left;
        posX = Math.max(0, Math.min(rect.width, posX));
        const percentage = (posX / rect.width) * 100;

        if (splitDivider && splitClipped) {
            splitDivider.style.left = `${percentage}%`;
            splitClipped.style.clipPath = `polygon(0 0, ${percentage}% 0, ${percentage}% 100%, 0 100%)`;
        }
    }

    if (splitBox) {
        splitBox.addEventListener("mousedown", (e) => {
            isSliding = true;
            moveSplitDivider(e.clientX);
        });

        window.addEventListener("mousemove", (e) => {
            if (!isSliding) return;
            moveSplitDivider(e.clientX);
        });

        window.addEventListener("mouseup", () => {
            isSliding = false;
        });

        splitBox.addEventListener("touchstart", (e) => {
            isSliding = true;
            moveSplitDivider(e.touches[0].clientX);
        }, { passive: true });

        window.addEventListener("touchmove", (e) => {
            if (!isSliding) return;
            moveSplitDivider(e.touches[0].clientX);
        }, { passive: true });

        window.addEventListener("touchend", () => {
            isSliding = false;
        });
    }

    // ==========================================================================
    // 2. VIEWPORT MODE SWITCHING
    // ==========================================================================
    window.switchMode = (modeName) => {
        const modeButtons = document.querySelectorAll(".mode-tab-btn");
        modeButtons.forEach((btn) => {
            btn.classList.toggle("active", btn.getAttribute("data-mode") === modeName);
        });

        const stageViews = document.querySelectorAll(".stage-view");
        stageViews.forEach((v) => v.classList.remove("active"));

        const activeStage = document.getElementById(`view-${modeName}`);
        if (activeStage) activeStage.classList.add("active");
    };

    // ==========================================================================
    // 3. THRESHOLD CONTROLLER
    // ==========================================================================
    if (threshInput && threshDisplay) {
        threshInput.addEventListener("input", (e) => {
            threshDisplay.textContent = parseFloat(e.target.value).toFixed(2);
        });
    }

    // ==========================================================================
    // 4. CUSTOM FILE INGESTION
    // ==========================================================================
    function setupFileInput(inputElement, labelElement) {
        if (!inputElement) return;
        inputElement.addEventListener("change", () => {
            if (inputElement.files && inputElement.files[0]) {
                const fileName = inputElement.files[0].name;
                const truncated = fileName.length > 18 ? fileName.substring(0, 15) + "..." : fileName;
                labelElement.textContent = truncated;
            }
        });
    }

    setupFileInput(fileT1, labelT1);
    setupFileInput(fileT2, labelT2);

    // ==========================================================================
    // 5. SCENARIO PRESETS
    // ==========================================================================
    const scenarioData = {
        1: { title: "Rondônia Sector 7", tag: "SCN-01 RONDÔNIA", t1: "/static/samples/scenario_1_t1.jpg", t2: "/static/samples/scenario_1_t2.jpg" },
        2: { title: "Pará River Basin", tag: "SCN-02 PARÁ BASIN", t1: "/static/samples/scenario_2_t1.jpg", t2: "/static/samples/scenario_2_t2.jpg" },
        3: { title: "Mato Grosso Fringe", tag: "SCN-03 MATO GROSSO", t1: "/static/samples/scenario_3_t1.jpg", t2: "/static/samples/scenario_3_t2.jpg" },
        4: { title: "Tapajós Corridor", tag: "SCN-04 TAPAJÓS", t1: "/static/samples/scenario_4_t1.jpg", t2: "/static/samples/scenario_4_t2.jpg" },
    };

    window.loadScenario = async (id) => {
        const scenario = scenarioData[id];
        if (!scenario) return;

        const chips = document.querySelectorAll(".preset-chip");
        chips.forEach((c, idx) => c.classList.toggle("active", idx + 1 === id));

        if (sessionTag) sessionTag.textContent = `// ${scenario.tag}`;

        try {
            const [r1, r2] = await Promise.all([fetch(scenario.t1), fetch(scenario.t2)]);
            const [b1, b2] = await Promise.all([r1.blob(), r2.blob()]);

            const fileObj1 = new File([b1], `scenario_${id}_t1.jpg`, { type: "image/jpeg" });
            const fileObj2 = new File([b2], `scenario_${id}_t2.jpg`, { type: "image/jpeg" });

            const dt1 = new DataTransfer();
            dt1.items.add(fileObj1);
            fileT1.files = dt1.files;

            const dt2 = new DataTransfer();
            dt2.items.add(fileObj2);
            fileT2.files = dt2.files;

            labelT1.textContent = "Preset (T1)";
            labelT2.textContent = "Preset (T2)";

            imgBaseline.src = scenario.t1;
            imgSurveillance.src = scenario.t2;

            triggerInference();
        } catch (err) {
            console.error("Scenario load error:", err);
        }
    };

    // ==========================================================================
    // 6. INFERENCE EXECUTION
    // ==========================================================================
    if (analysisForm) {
        analysisForm.addEventListener("submit", (e) => {
            e.preventDefault();
            triggerInference();
        });
    }

    async function triggerInference() {
        if (!fileT1.files[0] || !fileT2.files[0]) {
            alert("Please provide both T1 (Baseline) and T2 (Surveillance) feeds.");
            return;
        }

        btnIconPlay.classList.add("hidden");
        btnSpinner.classList.remove("hidden");
        btnTextLabel.textContent = "Analyzing Feeds...";
        runBtn.disabled = true;

        const formPayload = new FormData();
        formPayload.append("t1_image", fileT1.files[0]);
        formPayload.append("t2_image", fileT2.files[0]);
        formPayload.append("threshold", threshInput ? threshInput.value : "0.50");

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formPayload,
            });

            const data = await response.json();

            if (data.success) {
                applyResults(data);
            } else {
                alert(`Analysis Error: ${data.error || "Inference exception"}`);
            }
        } catch (error) {
            console.error("Inference network error:", error);
        } finally {
            btnIconPlay.classList.remove("hidden");
            btnSpinner.classList.add("hidden");
            btnTextLabel.textContent = "Analyze Satellite Feeds";
            runBtn.disabled = false;
        }
    }

    // ==========================================================================
    // 7. APPLY RESULTS TO VIEWPORT & KPIS
    // ==========================================================================
    function applyResults(data) {
        latestAnalysisData = data;
        const assets = data.assets;
        const m = data.metrics;

        // Viewport Layers
        if (imgBaseline) imgBaseline.src = assets.t1_url;
        if (imgSurveillance) imgSurveillance.src = assets.overlay_url;

        if (quadT1) quadT1.src = assets.t1_url;
        if (quadT2) quadT2.src = assets.t2_url;
        if (quadOverlay) quadOverlay.src = assets.overlay_url;
        if (quadMask) quadMask.src = assets.mask_url;

        if (imgHeatmap) imgHeatmap.src = assets.heatmap_url;
        if (imgMask) imgMask.src = assets.mask_url;

        // Severity Callout
        if (alertBadge) {
            alertBadge.className = `alert-badge-top ${m.severity_code}`;
            alertBadge.textContent = m.severity_label;
        }
        if (alertHeading) {
            alertHeading.textContent = m.severity_code === "critical" ? "Critical Clearcutting Detected"
                : m.severity_code === "high" ? "Severe Forest Degradation"
                : m.severity_code === "moderate" ? "Moderate Canopy Disturbance" : "Canopy Retention Stable";
        }
        if (alertDesc) alertDesc.textContent = m.severity_desc;

        // KPI Numbers
        if (statLossPct) statLossPct.textContent = `${m.change_percentage}%`;
        if (statRetention) statRetention.textContent = `${m.canopy_retention_pct}%`;
        if (statAreaHa) statAreaHa.innerHTML = `${m.area_hectares} <span class="unit">ha</span>`;
        if (statAreaKm) statAreaKm.textContent = `${m.area_sq_km} km²`;
        if (statCarbon) statCarbon.innerHTML = `${m.carbon_tons_co2.toLocaleString()} <span class="unit">t</span>`;
        if (statVehicles) statVehicles.textContent = m.vehicle_equiv_years.toLocaleString();

        // Download Action
        if (btnDownloadMask) {
            btnDownloadMask.href = assets.mask_url;
            btnDownloadMask.setAttribute("download", `loss_mask_${data.session_id}.png`);
        }
    }

    // Telemetry Init
    fetch("/api/system-status")
        .then((r) => r.json())
        .then((info) => {
            const chip = document.getElementById("telemetry-chip");
            if (chip && info.status) {
                chip.textContent = `PlanetScope 3.7m • Siamese U-Net Active (${info.parameters ? (info.parameters / 1e6).toFixed(1) + 'M params' : '31M'})`;
            }
        })
        .catch(() => {});

    // Trigger Initial Scenario 1 automatically
    loadScenario(1);
});


/* ==========================================================================
   Mission-control interaction polish (non-invasive enhancements)
   ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
    // Give the active scenario a clear keyboard and screen-reader state.
    document.querySelectorAll(".preset-chip").forEach((chip) => {
        chip.setAttribute("aria-pressed", chip.classList.contains("active") ? "true" : "false");
        chip.addEventListener("click", () => {
            document.querySelectorAll(".preset-chip").forEach((item) => item.setAttribute("aria-pressed", "false"));
            chip.setAttribute("aria-pressed", "true");
        });
    });

    // Soft magnetic response on the primary analysis action.
    const action = document.getElementById("run-btn");
    if (action && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        action.addEventListener("pointermove", (event) => {
            const rect = action.getBoundingClientRect();
            const x = (event.clientX - rect.left - rect.width / 2) * 0.035;
            const y = (event.clientY - rect.top - rect.height / 2) * 0.08;
            action.style.setProperty("--pointer-x", `${x}px`);
            action.style.setProperty("--pointer-y", `${y}px`);
        });
        action.addEventListener("pointerleave", () => {
            action.style.removeProperty("--pointer-x");
            action.style.removeProperty("--pointer-y");
        });
    }

    // Add a gentle entrance to the result dashboard when fresh inference lands.
    const results = document.querySelector(".editorial-dossier");
    if (results) {
        const observer = new MutationObserver(() => {
            results.classList.remove("results-updated");
            requestAnimationFrame(() => results.classList.add("results-updated"));
        });
        observer.observe(results, { childList: true, subtree: true, characterData: true });
    }
});


/* Plain-language descriptions for the observation modes. */
document.addEventListener("DOMContentLoaded", () => {
    const help = document.getElementById("view-help");
    const descriptions = {
        slider: "<strong>Compare dates:</strong> drag the centre handle left or right to compare the earlier image (T1) with the later image (T2).",
        quad: "<strong>All 4 views:</strong> inspect the earlier image, later image, predicted overlay and binary change mask side by side.",
        heatmap: "<strong>Change intensity:</strong> warmer/brighter regions indicate areas where the model assigns a stronger change score. This is a model output, not a certainty map.",
        mask: "<strong>Detected loss:</strong> this is the thresholded, binary prediction. Highlighted pixels are classified as change; dark pixels are classified as no change."
    };
    document.querySelectorAll(".mode-tab-btn").forEach((button) => {
        button.addEventListener("click", () => {
            if (help) help.innerHTML = descriptions[button.dataset.mode] || descriptions.slider;
        });
    });
});
