(() => {
  'use strict';

  const state = {
    meta: null,
    videoMode: 'i2v',
    bgColor: 'white',
    imageBase64: null,
    imageFilename: null,
    useExample: false,
    selectedPresetId: null,
    selectedFrames: 124,
    userPickedFrames: false,
    selectedGpu: 'a100',
    selectedModelId: 'gemini-4-neon:high',
    videos: [],
    activeVideoId: null,
    jobs: [],
    latestScriptText: '',
    latestJobId: null,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  function showToast(msg, duration = 2600) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), duration);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(`服务返回异常响应（HTTP ${res.status}）`);
    }
    if (!res.ok && data.ok === false) {
      throw new Error(data.error || `请求失败（HTTP ${res.status}）`);
    }
    if (!res.ok) {
      throw new Error(data.error || `请求失败（HTTP ${res.status}）`);
    }
    return data;
  }

  async function copyText(text, successMsg = '已复制到剪贴板') {
    if (!text) {
      showToast('暂无可复制的脚本内容');
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      showToast(successMsg);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      showToast(successMsg);
    }
  }

  function renderOrcaStatus(orca) {
    const btn = $('orcaStatusBtn');
    const txt = $('orcaStatusText');
    btn.classList.remove('status-checking', 'status-ok', 'status-warn');
    if (orca && orca.reachable) {
      btn.classList.add('status-ok');
      txt.textContent = '本机调度已连接（Orca 就绪）';
      btn.title = orca.message || 'Orca 在线，点击刷新状态';
    } else {
      btn.classList.add('status-warn');
      txt.textContent = orca && orca.orca_found ? 'Orca 未运行（可生成脚本兜底）' : '未检测到 Orca（可生成脚本）';
      btn.title = (orca && orca.message) || '点击重新检测';
    }
  }

  function setVideoMode(mode) {
    state.videoMode = mode === 't2v' ? 't2v' : 'i2v';
    const isI2v = state.videoMode === 'i2v';

    $('modeI2vBtn').classList.toggle('active', isI2v);
    $('modeI2vBtn').setAttribute('aria-selected', String(isI2v));
    $('modeT2vBtn').classList.toggle('active', !isI2v);
    $('modeT2vBtn').setAttribute('aria-selected', String(!isI2v));

    $('imageSection').classList.toggle('hidden', !isI2v);
    $('promptBlockTitle').textContent = isI2v ? '2. 镜头与动作模板' : '1. 镜头与动作模板';
    $('paramsBlockTitle').textContent = isI2v ? '3. 时长、显卡与执行模型' : '2. 时长、显卡与执行模型';

    if (!state.userPickedFrames) {
      state.selectedFrames = isI2v ? 124 : 39;
      renderFrameGrid();
    }
    renderPresets();
  }

  function renderPresets() {
    const container = $('presetChips');
    if (!state.meta) return;
    container.innerHTML = '';

    const modeMap = { i2v: '图生推荐', t2v: '文生推荐', both: '通用镜头' };
    state.meta.presets.forEach((preset) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const matchesMode = preset.mode === 'both' || preset.mode === state.videoMode;
      btn.className = 'preset-chip'
        + (state.selectedPresetId === preset.id ? ' active' : '')
        + (matchesMode ? '' : ' muted-mode');
      btn.innerHTML = `
        <span class="preset-name">${escapeHtml(preset.name)}</span>
        <span class="preset-tag">${modeMap[preset.mode] || preset.mode}</span>
      `;
      btn.title = preset.description;
      btn.addEventListener('click', () => {
        state.selectedPresetId = preset.id;
        $('promptInput').value = preset.prompt;
        const descEl = $('presetDesc');
        descEl.textContent = `${preset.name}：${preset.description}`;
        descEl.classList.remove('hidden');
        renderPresets();
      });
      container.appendChild(btn);
    });
  }

  function renderFrameGrid() {
    const container = $('frameGrid');
    if (!state.meta) return;
    container.innerHTML = '';
    state.meta.frames.forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'frame-card' + (state.selectedFrames === item.frames ? ' active' : '');
      const sec = (item.frames / 24).toFixed(2);
      btn.innerHTML = `
        <div class="frame-main">${item.frames} 帧 · ${sec} 秒</div>
        <div class="frame-sub">${escapeHtml(item.recommended_gpu)} · ${escapeHtml(item.note)}</div>
      `;
      btn.addEventListener('click', () => {
        state.selectedFrames = item.frames;
        state.userPickedFrames = true;
        renderFrameGrid();
      });
      container.appendChild(btn);
    });
  }

  function renderGpuGrid() {
    const container = $('gpuGrid');
    if (!state.meta) return;
    container.innerHTML = '';
    state.meta.gpu_preferences.forEach((gpu) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'radio-card' + (state.selectedGpu === gpu.id ? ' active' : '');
      btn.innerHTML = `
        <div class="radio-top">
          <span class="radio-title">${escapeHtml(gpu.label)}</span>
        </div>
        <div class="radio-desc">${escapeHtml(gpu.description)}</div>
      `;
      btn.addEventListener('click', () => {
        state.selectedGpu = gpu.id;
        renderGpuGrid();
      });
      container.appendChild(btn);
    });
  }

  function renderModelGrid() {
    const container = $('modelGrid');
    if (!state.meta) return;
    container.innerHTML = '';
    state.meta.models.forEach((m) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'radio-card' + (state.selectedModelId === m.id ? ' active' : '');
      btn.innerHTML = `
        <div class="radio-top">
          <span class="radio-title">${escapeHtml(m.label)}</span>
          ${m.badge ? `<span class="radio-badge">${escapeHtml(m.badge)}</span>` : ''}
        </div>
        <div class="radio-desc">${escapeHtml(m.description)}</div>
      `;
      btn.addEventListener('click', () => {
        state.selectedModelId = m.id;
        renderModelGrid();
      });
      container.appendChild(btn);
    });
  }

  async function requestImagePreview() {
    if (!state.useExample && !state.imageBase64) return;
    $('previewLoading').classList.remove('hidden');
    try {
      const payload = {
        bg_color: state.bgColor,
        use_example: state.useExample,
      };
      if (!state.useExample) {
        payload.image_base64 = state.imageBase64;
        payload.filename = state.imageFilename || 'upload.png';
      }
      const res = await apiJson('/api/preview-image', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      $('previewImg').src = res.preview_data_url;
      const bgLabel = state.bgColor === 'black' ? '黑底居中' : '白底居中';
      const kb = (res.size_bytes / 1024).toFixed(1);
      $('previewMeta').textContent = `${res.source_name} · 已适配 ${res.width}×${res.height}（${bgLabel}，${kb} KB）`;
      $('dropEmpty').classList.add('hidden');
      $('previewWrap').classList.remove('hidden');
    } catch (err) {
      showToast(`参考图预览失败：${err.message}`, 3600);
    } finally {
      $('previewLoading').classList.add('hidden');
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      showToast('请选择 PNG / JPG / WebP 等图片文件');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.imageBase64 = String(reader.result || '');
      state.imageFilename = file.name;
      state.useExample = false;
      requestImagePreview();
    };
    reader.onerror = () => showToast('读取图片文件失败');
    reader.readAsDataURL(file);
  }

  function clearImage() {
    state.imageBase64 = null;
    state.imageFilename = null;
    state.useExample = false;
    $('imageFileInput').value = '';
    $('previewImg').removeAttribute('src');
    $('previewWrap').classList.add('hidden');
    $('dropEmpty').classList.remove('hidden');
  }

  function setBgColor(bg) {
    state.bgColor = bg === 'black' ? 'black' : 'white';
    $('bgWhiteBtn').classList.toggle('active', state.bgColor === 'white');
    $('bgBlackBtn').classList.toggle('active', state.bgColor === 'black');
    if (state.useExample || state.imageBase64) {
      requestImagePreview();
    }
  }

  function setBusy(isBusy, label) {
    state.busy = isBusy;
    $('launchGeminiBtn').disabled = isBusy;
    $('scriptOnlyBtn').disabled = isBusy;
    $('launchGeminiBtn').textContent = isBusy && label === 'gemini'
      ? '正在生成脚本并调起 Gemini…'
      : '一键启动生成（Gemini 自动执行）';
    $('scriptOnlyBtn').textContent = isBusy && label === 'script_only'
      ? '正在生成 Colab 脚本…'
      : '只生成 Colab 脚本（手动粘贴用）';
  }

  function showFeedback(kind, title, body, metaText, scriptText, jobId) {
    const box = $('launchFeedback');
    box.classList.remove('hidden', 'feedback-success', 'feedback-warn', 'feedback-error');
    if (kind === 'success') box.classList.add('feedback-success');
    if (kind === 'warn') box.classList.add('feedback-warn');
    if (kind === 'error') box.classList.add('feedback-error');

    $('feedbackTitle').textContent = title;
    $('feedbackBody').textContent = body;
    $('feedbackMeta').textContent = metaText || '';
    state.latestScriptText = scriptText || '';
    state.latestJobId = jobId || null;

    $('scriptPreviewCode').textContent = scriptText || '';
    $('scriptPreviewDetails').classList.toggle('hidden', !scriptText);
    $('copyLatestScriptBtn').classList.toggle('hidden', !scriptText);
    $('openLatestJobDirBtn').classList.toggle('hidden', !jobId);
  }

  async function submitJob(launchMode) {
    if (state.busy) return;
    const prompt = ($('promptInput').value || '').trim();
    if (!prompt && !state.selectedPresetId) {
      showToast('请先选择一个镜头模板，或输入画面动作描述');
      $('promptInput').focus();
      return;
    }
    if (state.videoMode === 'i2v' && !state.useExample && !state.imageBase64) {
      showToast('图生视频需要先上传参考图，或点击「使用内置示例图」');
      return;
    }

    const steps = parseInt($('stepsInput').value, 10) || 20;
    const seed = parseInt($('seedInput').value, 10);
    const payload = {
      video_mode: state.videoMode,
      mode: launchMode === 'script_only' ? 'script_only' : state.videoMode,
      launch_mode: launchMode,
      prompt,
      preset: prompt ? null : state.selectedPresetId,
      frames: state.selectedFrames,
      steps,
      seed: Number.isNaN(seed) ? 42 : seed,
      bg_color: state.bgColor,
      gpu_preference: state.selectedGpu,
      model_id: state.selectedModelId,
      use_example: state.videoMode === 'i2v' ? state.useExample : false,
      image_base64: state.videoMode === 'i2v' && !state.useExample ? state.imageBase64 : null,
      image_filename: state.imageFilename,
    };

    setBusy(true, launchMode);
    try {
      const res = await apiJson('/api/launch', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      const job = res.job || {};
      const metaParts = [
        job.job_id ? `任务号：${job.job_id}` : '',
        job.frames ? `${job.frames} 帧（约 ${job.duration_s} 秒）` : '',
        job.gpu_label || '',
        job.model_label || '',
      ].filter(Boolean);

      if (launchMode === 'script_only') {
        showFeedback(
          'success',
          'Colab 脚本已生成',
          res.message || '请点击下方复制脚本，在 Colab 单元格中粘贴运行。',
          metaParts.join(' · '),
          res.script_text || '',
          job.job_id
        );
        $('scriptPreviewDetails').open = true;
        showToast('已生成自包含 Colab 脚本');
      } else if (res.launched) {
        const receipt = res.orca_receipt;
        let sessionHint = '';
        if (receipt && receipt.result) {
          const r = receipt.result;
          const sid = r.sessionId || r.orcaSessionId || (r.outcome && r.outcome.sessionId) || '';
          if (sid) sessionHint = ` · 会话回执：${sid}`;
        }
        showFeedback(
          'success',
          '已调起 Gemini 自动执行',
          res.message || 'Gemini 已接手本次出片任务，完成后成片将自动汇入右侧成片库。',
          metaParts.join(' · ') + sessionHint,
          res.script_text || '',
          job.job_id
        );
        $('scriptPreviewDetails').open = false;
        showToast('已成功调起 Gemini 执行会话');
      } else {
        showFeedback(
          'warn',
          '未能自动调起 Gemini（已保留兜底脚本）',
          `${res.error || '请检查 Orca 是否运行。'} ${res.fallback_hint || ''}`.trim(),
          metaParts.join(' · '),
          res.script_text || '',
          job.job_id
        );
        $('scriptPreviewDetails').open = true;
      }

      await Promise.all([loadJobs(), loadVideos()]);
    } catch (err) {
      showFeedback('error', '提交失败', err.message || '请检查输入参数后重试', '', '', null);
    } finally {
      setBusy(false, null);
    }
  }

  function selectVideo(video) {
    const player = $('mainVideoPlayer');
    const empty = $('playerEmpty');
    const bar = $('activeVideoBar');

    if (!video) {
      state.activeVideoId = null;
      player.pause();
      player.removeAttribute('src');
      player.classList.add('hidden');
      empty.classList.remove('hidden');
      bar.classList.add('hidden');
      renderVideoList();
      return;
    }

    const changed = state.activeVideoId !== video.id;
    state.activeVideoId = video.id;
    empty.classList.add('hidden');
    player.classList.remove('hidden');
    bar.classList.remove('hidden');

    if (changed || !player.getAttribute('src')) {
      player.src = video.url;
      player.load();
    }

    $('activeVideoTitle').textContent = video.name;
    $('activeVideoSub').textContent = `${video.source_label} · ${video.size_human} · 更新于 ${video.mtime_str}`;
    $('activeVideoDownload').href = video.download_url;
    $('activeVideoDownload').setAttribute('download', video.name);
    renderVideoList();
  }

  function renderVideoList() {
    const list = $('videoList');
    list.innerHTML = '';
    if (!state.videos.length) {
      list.innerHTML = '<div class="empty-state">暂未发现成片文件。生成完成后将自动显示在这里。</div>';
      return;
    }
    state.videos.forEach((v) => {
      const row = document.createElement('div');
      row.className = 'video-item' + (state.activeVideoId === v.id ? ' active' : '');
      row.innerHTML = `
        <div class="video-item-main">
          <div class="video-item-name" title="${escapeHtml(v.path)}">${escapeHtml(v.name)}</div>
          <div class="video-item-meta">
            <span class="source-tag ${escapeHtml(v.source)}">${escapeHtml(v.source_label)}</span>
            ${escapeHtml(v.size_human)} · ${escapeHtml(v.mtime_str)}
          </div>
        </div>
        <button class="btn btn-ghost btn-xs locate-btn" type="button">定位</button>
      `;
      row.addEventListener('click', (ev) => {
        if (ev.target.closest('.locate-btn')) return;
        selectVideo(v);
      });
      row.querySelector('.locate-btn').addEventListener('click', (ev) => {
        ev.stopPropagation();
        openFolder('video', v.id);
      });
      list.appendChild(row);
    });
  }

  async function loadVideos() {
    try {
      const res = await apiJson('/api/videos');
      state.videos = res.videos || [];
      if (state.videos.length) {
        const current = state.videos.find((v) => v.id === state.activeVideoId) || state.videos[0];
        selectVideo(current);
      } else {
        selectVideo(null);
      }
    } catch (err) {
      showToast(`加载成片库失败：${err.message}`);
    }
  }

  const STATUS_TEXT = {
    completed: '已完成',
    launched: '已调起 Gemini',
    script_ready: '脚本就绪',
    dry_run: '演练测试',
    launch_failed: '调起失败',
    failed: '执行失败',
    pending: '准备中',
  };

  function renderJobs() {
    const list = $('jobList');
    list.innerHTML = '';
    if (!state.jobs.length) {
      list.innerHTML = '<div class="empty-state">还没有调动记录。在左侧配置好画面和模板，点「一键启动生成」即可开始。</div>';
      return;
    }

    state.jobs.forEach((job) => {
      const card = document.createElement('div');
      card.className = 'job-card';
      const modeName = job.video_mode === 't2v' ? '文生视频' : '图生视频';
      const statusCls = job.status || 'script_ready';
      const statusText = STATUS_TEXT[statusCls] || statusCls;

      card.innerHTML = `
        <div class="job-top">
          <span class="job-title">${escapeHtml(job.job_id)}</span>
          <span class="job-badge ${escapeHtml(statusCls)}">${escapeHtml(statusText)}</span>
        </div>
        <div class="job-meta-row">
          <span>${escapeHtml(job.created_at || '')}</span>
          <span>${modeName}</span>
          <span>${job.frames || '-'} 帧${job.duration_s ? `（${job.duration_s}s）` : ''}</span>
          ${job.gpu_label ? `<span>${escapeHtml(job.gpu_label)}</span>` : ''}
          ${job.model_label ? `<span>${escapeHtml(job.model_label)}</span>` : ''}
        </div>
        <div class="job-prompt">${escapeHtml(job.prompt_summary || '（无提示词摘要）')}</div>
        <div class="job-actions">
          ${job.video_id ? '<button class="btn btn-soft btn-xs play-job-btn" type="button">播放成片</button>' : ''}
          ${job.has_script ? '<button class="btn btn-ghost btn-xs copy-job-btn" type="button">复制脚本</button>' : ''}
          <button class="btn btn-ghost btn-xs dir-job-btn" type="button">打开目录</button>
        </div>
      `;

      const playBtn = card.querySelector('.play-job-btn');
      if (playBtn) {
        playBtn.addEventListener('click', () => {
          const found = state.videos.find((v) => v.id === job.video_id);
          if (found) {
            selectVideo(found);
            $('mainVideoPlayer').scrollIntoView({ behavior: 'smooth', block: 'center' });
          } else {
            loadVideos();
          }
        });
      }

      const copyBtn = card.querySelector('.copy-job-btn');
      if (copyBtn) {
        copyBtn.addEventListener('click', async () => {
          try {
            const data = await apiJson(`/api/job-script?id=${encodeURIComponent(job.job_id)}`);
            await copyText(data.script_text, `已复制 ${job.job_id} 的 Colab 脚本`);
          } catch (err) {
            showToast(`读取脚本失败：${err.message}`);
          }
        });
      }

      card.querySelector('.dir-job-btn').addEventListener('click', () => {
        openFolder('job', job.job_id);
      });

      list.appendChild(card);
    });
  }

  async function loadJobs() {
    try {
      const res = await apiJson('/api/jobs');
      state.jobs = res.jobs || [];
      renderJobs();
    } catch (err) {
      showToast(`加载任务记录失败：${err.message}`);
    }
  }

  async function openFolder(target, id = '') {
    try {
      await apiJson('/api/open-folder', {
        method: 'POST',
        body: JSON.stringify({ target, id }),
      });
    } catch (err) {
      showToast(`打开文件夹失败：${err.message}`);
    }
  }

  async function refreshStatus(force = true) {
    try {
      const res = await apiJson(`/api/status?refresh=${force ? '1' : '0'}`);
      renderOrcaStatus(res.orca);
      if (force) showToast(res.orca && res.orca.reachable ? 'Orca 本机调度在线' : '已刷新连接状态');
    } catch {
      renderOrcaStatus({ reachable: false, orca_found: false, message: '无法连接本机工作台服务' });
    }
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function bindEvents() {
    $('orcaStatusBtn').addEventListener('click', () => refreshStatus(true));
    $('openRunsBtn').addEventListener('click', () => openFolder('runs'));

    $('modeI2vBtn').addEventListener('click', () => setVideoMode('i2v'));
    $('modeT2vBtn').addEventListener('click', () => setVideoMode('t2v'));

    $('bgWhiteBtn').addEventListener('click', () => setBgColor('white'));
    $('bgBlackBtn').addEventListener('click', () => setBgColor('black'));

    $('useExampleBtn').addEventListener('click', () => {
      state.useExample = true;
      state.imageBase64 = null;
      state.imageFilename = 'ref_640x384.png';
      requestImagePreview();
    });

    const dropZone = $('dropZone');
    const fileInput = $('imageFileInput');
    $('dropEmpty').addEventListener('click', () => fileInput.click());
    $('changeImageBtn').addEventListener('click', () => fileInput.click());
    $('clearImageBtn').addEventListener('click', clearImage);
    fileInput.addEventListener('change', (e) => handleSelectedFile(e.target.files[0]));

    dropZone.addEventListener('keydown', (e) => {
      if ((e.key === 'Enter' || e.key === ' ') && e.target === dropZone) {
        e.preventDefault();
        fileInput.click();
      }
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
      });
    });
    dropZone.addEventListener('drop', (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleSelectedFile(file);
    });

    $('randomSeedBtn').addEventListener('click', () => {
      $('seedInput').value = String(Math.floor(Math.random() * 999999) + 1);
    });

    $('launchGeminiBtn').addEventListener('click', () => submitJob('gemini'));
    $('scriptOnlyBtn').addEventListener('click', () => submitJob('script_only'));

    $('closeFeedbackBtn').addEventListener('click', () => $('launchFeedback').classList.add('hidden'));
    $('copyLatestScriptBtn').addEventListener('click', () => copyText(state.latestScriptText, '已复制 Colab 执行脚本'));
    $('openLatestJobDirBtn').addEventListener('click', () => {
      if (state.latestJobId) openFolder('job', state.latestJobId);
    });

    $('refreshVideosBtn').addEventListener('click', () => loadVideos().then(() => showToast('已刷新成片库')));
    $('refreshJobsBtn').addEventListener('click', () => loadJobs().then(() => showToast('已刷新任务列表')));
    $('activeVideoLocate').addEventListener('click', () => {
      if (state.activeVideoId) openFolder('video', state.activeVideoId);
    });
  }

  async function init() {
    bindEvents();
    try {
      const meta = await apiJson('/api/meta');
      state.meta = meta;
      state.selectedGpu = meta.default_gpu || 'a100';
      state.selectedModelId = meta.default_model_id || 'gemini-4-neon:high';

      if (meta.colab_studio_url) {
        $('openColabLink').href = meta.colab_studio_url;
        $('feedbackColabLink').href = meta.colab_studio_url;
      }
      if (!meta.has_example_image) {
        $('useExampleBtn').classList.add('hidden');
      }

      renderOrcaStatus(meta.orca);
      renderFrameGrid();
      renderGpuGrid();
      renderModelGrid();
      setVideoMode('i2v');

      // 默认选中第一个适合图生视频的模板作为示例体验（不强行覆盖，仅填好让用户所见即所得）
      const firstI2v = (meta.presets || []).find((p) => p.id === 'character_bounce') || (meta.presets || [])[0];
      if (firstI2v) {
        state.selectedPresetId = firstI2v.id;
        $('promptInput').value = firstI2v.prompt;
        $('presetDesc').textContent = `${firstI2v.name}：${firstI2v.description}`;
        $('presetDesc').classList.remove('hidden');
        renderPresets();
      }
    } catch (err) {
      showToast(`初始化工作台失败：${err.message}`, 4000);
    }

    await Promise.all([loadVideos(), loadJobs()]);

    // 轻量自动刷新（页面隐藏时暂停）
    setInterval(() => {
      if (document.visibilityState === 'visible') {
        loadJobs();
        loadVideos();
      }
    }, 15000);
  }

  init();
})();
