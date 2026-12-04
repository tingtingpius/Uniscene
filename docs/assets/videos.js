(() => {
  const section = document.querySelector('#videos');
  const scene = section.querySelector('#video-scene');
  const motionButtons = [...section.querySelectorAll('[data-motion]')];
  const videos = [...section.querySelectorAll('video')];
  const master = videos[0];
  const playButton = section.querySelector('#video-play');
  const progress = section.querySelector('#video-progress');
  const time = section.querySelector('#video-time');
  const status = section.querySelector('#video-status');
  const durations = { scene0000_00: 237.233333, scene0030_00: 93, scene0027_00: 47.1 };
  let motion = 'bullet';
  let playing = false;
  let selection = 0;

  function stamp(seconds) {
    const whole = Math.floor(seconds);
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
  }

  function duration() {
    return motion === 'bullet' ? 18 : durations[scene.value];
  }

  function updateTimeline(seconds) {
    progress.max = duration();
    progress.value = seconds;
    progress.setAttribute('aria-valuetext', `${Math.round(seconds)} seconds of ${Math.round(duration())} seconds`);
    time.textContent = `${stamp(seconds)} / ${stamp(duration())}`;
  }

  function pauseAll() {
    const wasPlaying = playing;
    playing = false;
    videos.forEach(video => video.pause());
    playButton.textContent = 'Play all';
    playButton.setAttribute('aria-label', 'Play all three GT videos');
    if (wasPlaying) status.textContent = 'Paused.';
  }

  function loadSources() {
    videos.forEach(video => {
      if (!video.getAttribute('src')) {
        video.src = `assets/gt-videos/${scene.value}_${motion}_${video.dataset.mode}.mp4`;
      } else if (video.error) video.load();
    });
  }

  async function playAll() {
    const current = selection;
    if (master.ended) videos.forEach(video => { video.currentTime = 0; });
    loadSources();
    playing = true;
    playButton.textContent = 'Pause all';
    playButton.setAttribute('aria-label', 'Pause all three GT videos');
    status.textContent = 'Loading videos…';
    try {
      await Promise.all(videos.map(video => video.play()));
      if (current === selection && playing) status.textContent = 'Playing a shared camera path across all three GT views.';
    } catch (error) {
      if (current !== selection || error.name === 'AbortError') return;
      pauseAll();
      status.textContent = 'Playback could not start. Press Play all to try again.';
    }
  }

  function changeSelection() {
    selection += 1;
    pauseAll();
    videos.forEach(video => {
      video.removeAttribute('src');
      video.poster = `assets/gt-videos/${scene.value}_${motion}_${video.dataset.mode}.jpg`;
      video.load();
    });
    updateTimeline(0);
    status.textContent = 'Select a scene and camera path, then press Play all.';
  }

  playButton.addEventListener('click', () => { if (playing) pauseAll(); else playAll(); });
  scene.addEventListener('change', changeSelection);
  motionButtons.forEach(button => button.addEventListener('click', () => {
    if (motion === button.dataset.motion) return;
    motion = button.dataset.motion;
    motionButtons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    changeSelection();
  }));

  videos.forEach(video => {
    video.addEventListener('play', () => { if (!playing) playAll(); });
    video.addEventListener('pause', () => { if (playing && !video.ended) pauseAll(); });
    video.addEventListener('error', () => {
      if (!video.getAttribute('src')) return;
      pauseAll();
      status.textContent = 'A video could not be loaded. Press Play all to retry.';
    });
  });

  master.addEventListener('timeupdate', () => {
    updateTimeline(master.currentTime);
    if (!playing || master.seeking) return;
    videos.slice(1).forEach(video => {
      if (video.readyState >= 3 && !video.seeking && Math.abs(video.currentTime - master.currentTime) > 0.25) {
        video.currentTime = master.currentTime;
      }
    });
  });
  master.addEventListener('seeking', () => {
    videos.slice(1).forEach(video => {
      if (video.readyState >= 1 && Math.abs(video.currentTime - master.currentTime) > 0.15) video.currentTime = master.currentTime;
    });
  });
  master.addEventListener('ended', () => {
    pauseAll();
    status.textContent = 'End of camera path. Press Play all to replay.';
  });
  progress.addEventListener('input', () => {
    loadSources();
    const seconds = Number(progress.value);
    videos.forEach(video => {
      if (video.readyState >= 1) video.currentTime = seconds;
      else video.addEventListener('loadedmetadata', () => { video.currentTime = seconds; }, { once: true });
    });
    updateTimeline(seconds);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseAll(); });
  updateTimeline(0);
})();
