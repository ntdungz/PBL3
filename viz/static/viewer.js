// Trình xem 3D CORE-LEO: nạp manifest.json, mỗi phương pháp một cặp <tên>.czml + <tên>.json.
(async function () {
  "use strict";
  const cfg = window.VIZ_CONFIG || {};
  const SVC = { delay_sensitive: "nhạy trễ", bandwidth_sensitive: "băng thông", best_effort: "best-effort" };
  const SVC_COLOR = { delay_sensitive: "#00e5ff", bandwidth_sensitive: "#ff40d2", best_effort: "#ffffff" };
  const STATE = ["bình thường", "tạm ngắt do cạn pin", "hỏng"];

  const opts = {
    animation: true, timeline: true, infoBox: true, selectionIndicator: true, homeButton: true,
    sceneModePicker: true, navigationHelpButton: false, fullscreenButton: true, shouldAnimate: true,
  };
  if (cfg.cesiumToken) {
    Cesium.Ion.defaultAccessToken = cfg.cesiumToken;
  } else {
    // không có token: ảnh NaturalEarthII đi kèm CesiumJS, tắt các dịch vụ cần Cesium ion
    opts.baseLayerPicker = false;
    opts.geocoder = false;
    opts.baseLayer = Cesium.ImageryLayer.fromProviderAsync(
      Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII")));
  }
  const viewer = new Cesium.Viewer("cesium", opts);
  viewer.scene.globe.enableLighting = false;   // Mặt Trời của mô phỏng cố định theo +x ECEF, khác Mặt Trời thật

  const $ = (id) => document.getElementById(id);
  const pct = (x, nd = 2) => (x == null ? "–" : (x * 100).toFixed(nd).replace(".", ",") + " %");
  const num = (x, nd = 2) => (x == null ? "–" : Number(x).toFixed(nd).replace(".", ","));

  const manifest = await (await fetch("manifest.json")).json();
  $("run").textContent = `${manifest.scenario} · tải ×${manifest.load} · seed ${manifest.seed}`;
  manifest.methods.forEach((m, i) => {
    const o = document.createElement("option");
    o.value = i; o.textContent = m.method; $("method").appendChild(o);
  });

  let meta = null, startJD = null, lastSlot = -1, first = true;

  function setGroupShow(prefix, show) {
    const ds = viewer.dataSources.get(0);
    if (!ds) return;
    for (const e of ds.entities.values) if (e.id.startsWith(prefix)) e.show = show;
  }
  function applyToggles() {
    setGroupShow("isl", $("c_isl").checked);
    setGroupShow("path", $("c_path").checked);
    setGroupShow("eclipse", $("c_ecl").checked);
    setGroupShow("gs", $("c_gs").checked);
  }
  ["c_isl", "c_path", "c_ecl", "c_gs"].forEach((id) => $(id).addEventListener("change", applyToggles));

  async function loadMethod(i) {
    const m = manifest.methods[i];
    const keepTime = viewer.clock.currentTime.clone();
    const keepMul = viewer.clock.multiplier;
    const [ds, mj] = await Promise.all([
      Cesium.CzmlDataSource.load(m.czml),
      fetch(m.meta).then((r) => r.json()),
    ]);
    viewer.dataSources.removeAll(true);
    await viewer.dataSources.add(ds);
    meta = mj;
    startJD = Cesium.JulianDate.fromIso8601(meta.epoch_iso);
    Cesium.JulianDate.addSeconds(startJD, meta.t0, startJD);
    const s = meta.summary;
    $("summary").textContent =
      `Cả lần chạy: mất gói ${pct(s.loss_rate)} · vi phạm QoS ${pct(s.qos_violation_rate)} · trễ ${num(s.delay_ms, 1)} ms`;
    $("llm").style.display = meta.epochs.length ? "" : "none";
    if (first) {
      first = false;
      const ll = meta.focus_latlon || [20, 110];
      viewer.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(ll[1], ll[0] - 10, 2.6e7), duration: 0 });
    } else {
      viewer.clock.currentTime = keepTime;
      viewer.clock.multiplier = keepMul;
    }
    lastSlot = -1;
    applyToggles();
    update();
  }
  $("method").addEventListener("change", (e) => loadMethod(+e.target.value));

  function slotAt(time) {
    if (!meta) return -1;
    const sec = Cesium.JulianDate.secondsDifference(time, startJD);
    const n = meta.slots.t.length;
    return Math.max(0, Math.min(n - 1, Math.floor(sec / meta.dt)));
  }

  function update() {
    if (!meta) return;
    const k = slotAt(viewer.clock.currentTime);
    if (k !== lastSlot) {
      lastSlot = k;
      const S = meta.slots;
      const t = S.t[k];
      $("s_t").textContent = `t = ${t.toFixed(0)} s`;
      $("s_active").textContent = S.n_active[k];
      let a = 0, c = 0;
      for (let j = Math.max(0, k - 9); j <= k; j++) if (S.loss_rate[j] != null) { a += S.loss_rate[j]; c++; }
      $("s_loss").textContent = c ? pct(a / c) : "–";
      $("s_queue").textContent = num(S.queue_mean[k], 2) + " gói";
      $("s_cong").textContent = S.n_congested_links[k];
      $("s_ecl").textContent = `${S.n_eclipse[k]} / ${meta.n_sats}`;
      $("s_dep").textContent = S.n_depleted[k] + (S.n_failed[k] ? ` (+${S.n_failed[k]} hỏng)` : "");
      $("s_soc").textContent = num(S.min_soc[k], 3);

      if (meta.epochs.length) {
        let ei = 0;
        meta.epochs.forEach((ep, i) => { if (ep.t <= t) ei = i; });
        const ep = meta.epochs[ei];
        $("ep").textContent = `${ei + 1} (từ t = ${ep.t.toFixed(0)} s)`;
        $("weights").innerHTML = Object.entries(ep.weights).map(([svc, w]) =>
          `<tr><td>${SVC[svc] || svc}</td><td class="v">${num(w.delay)}</td><td class="v">${num(w.congestion)}</td>` +
          `<td class="v">${num(w.energy)}</td></tr>`).join("");
        let note = ep.fallback ? "[dùng trọng số mặc định] " : "";
        if (ep.called === false) note += "[giữ trọng số chu kỳ trước – không có bất thường] ";
        $("reason").textContent = note + (ep.reasoning || "(không có)");
      }

      const fl = meta.paths[k] || [];
      $("flows").innerHTML = fl.filter((f) => f).map((f) =>
        `<div><span class="ln" style="background:${SVC_COLOR[f[1]]}"></span>${f[2]} → ${f[3]} ` +
        `<span class="muted">(${SVC[f[1]]}, ${f[4]} chặng)</span></div>`).join("") || "–";
    }
    showSelected(k);
  }

  function showSelected(k) {
    const e = viewer.selectedEntity;
    if (!e || !meta) { $("sel").textContent = "Bấm vào một vệ tinh để xem mức pin."; return; }
    const m = /^sat(\d+)$/.exec(e.id);
    if (m) {
      const i = +m[1];
      $("sel").innerHTML = `${e.name}<br>SoC ${meta.soc_pct[k][i]} % · ${STATE[meta.state[k][i]]}`;
    } else {
      $("sel").textContent = e.name || e.id;
    }
  }

  viewer.clock.onTick.addEventListener(update);
  viewer.selectedEntityChanged.addEventListener(() => showSelected(slotAt(viewer.clock.currentTime)));
  await loadMethod(0);
})();
