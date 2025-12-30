const socket = io();
let running = false;
let rawChart, freqChart;
let rawDataQueue = [];
let freqData = [];
let powerData = [];
let maxContinuous = 0;
let totalFreqCount = 0;
let dangerFreqCount = 0;
let dangerPowerCount = 0;

function createCharts(){
  const rawCtx = document.getElementById('rawChart').getContext('2d');
  rawChart = new Chart(rawCtx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {label: 'IMU X', data: [], borderColor: 'red', fill:false},
        {label: 'IMU Y', data: [], borderColor: 'green', fill:false},
        {label: 'IMU Z', data: [], borderColor: 'blue', fill:false},
      ]
    },
    options: { animation: false, responsive: true, maintainAspectRatio:false }
  });

  const freqCtx = document.getElementById('freqChart').getContext('2d');
  // plugin to draw horizontal red band between 3.5 and 6 Hz
  const yBandPlugin = {
    id: 'yBandPlugin',
    beforeDraw: (chart) => {
      const {ctx, chartArea: area, scales} = chart;
      if (!scales.y) return;
      const y = scales.y;
      const top = y.getPixelForValue(6);
      const bottom = y.getPixelForValue(3.5);
      ctx.save();
      ctx.fillStyle = 'rgba(255, 0, 0, 0.08)';
      ctx.fillRect(area.left, top, area.right - area.left, bottom - top);
      ctx.restore();
    }
  };

  freqChart = new Chart(freqCtx, {
    type: 'line',
    data: { labels: [], datasets: [{ label: '主频 (Hz)', data: [], borderColor: 'purple', fill:false, pointRadius:4, pointBackgroundColor: [] }] },
    options: { animation: false, responsive:true, maintainAspectRatio:false, scales: { y: { suggestedMin:0, suggestedMax:20 } } , plugins: { yBandPlugin: {} } },
    plugins: [yBandPlugin]
  });
}

function appendRaw(segment){
  // segment is array of samples [ [x,y,z], ... ]
  const maxLen = 500;
  for(let i=0;i<segment.length;i++){
    const s = segment[i];
    const t = Date.now();
    rawChart.data.labels.push('');
    for(let ch=0;ch<3;ch++){
      const val = (s[ch] !== undefined) ? s[ch] : null;
      rawChart.data.datasets[ch].data.push(val);
      if(rawChart.data.datasets[ch].data.length>maxLen) rawChart.data.datasets[ch].data.shift();
    }
    if(rawChart.data.labels.length>maxLen) rawChart.data.labels.shift();
  }
  rawChart.update();
}

socket.on('stream', (data) => {
  document.getElementById('idx').innerText = data.index;
  document.getElementById('freq').innerText = data.dominant_frequency === null ? '-' : data.dominant_frequency.toFixed(2);
  document.getElementById('power').innerText = data.dominant_power === null ? '-' : data.dominant_power.toFixed(6);
  document.getElementById('cont').innerText = data.continuous_time.toFixed(2);
  // heart/HRV placeholders
  document.getElementById('hr').innerText = data.heart_rate === null ? '-' : data.heart_rate;
  document.getElementById('hrv').innerText = data.hrv === null ? '-' : data.hrv;

  if(Array.isArray(data.raw_segment) && data.raw_segment.length>0){
    appendRaw(data.raw_segment);
  }

  // update freq chart with power-based coloring
  const maxLen = 200;
  const fval = (data.dominant_frequency === null) ? null : data.dominant_frequency;
  const pval = (data.dominant_power === null) ? null : data.dominant_power;
  freqData.push(fval);
  powerData.push(pval);
  freqChart.data.labels.push('');
  freqChart.data.datasets[0].data.push(fval);

  // compute colors for each point based on power thresholds
  const colors = powerData.map(p => {
    if (p === null || p === undefined) return 'gray';
    // thresholds: <=500 white, 500-1000 gray, 1000-5000 red, 5000-10000 brown, >10000 black
    if (p <= 500) return 'white';
    if (p <= 1000) return 'gray';
    if (p <= 5000) return 'yellow';
    if (p <= 10000) return 'red';
    return 'black';
  });
  freqChart.data.datasets[0].pointBackgroundColor = colors;

  if(freqChart.data.datasets[0].data.length>maxLen){ freqChart.data.datasets[0].data.shift(); freqChart.data.labels.shift(); freqData.shift(); powerData.shift(); }
  freqChart.update();

  // update parkinson probability display
  const pp = data.parkinson_prob === null || data.parkinson_prob === undefined ? 'None' : (typeof data.parkinson_prob === 'number' ? data.parkinson_prob.toFixed(3) : data.parkinson_prob);
  document.getElementById('parkinson').innerText = pp;

  // update report statistics
  if (data.continuous_time && data.continuous_time > maxContinuous) {
    maxContinuous = data.continuous_time;
    document.getElementById('report_max_cont').innerText = maxContinuous.toFixed(2);
  }

  // update frequency counters (only when dominant_frequency not null)
  const f = data.dominant_frequency;
  const p = data.dominant_power;
  if (f !== null && f !== undefined) {
    totalFreqCount += 1;
    if (f >= 3.5 && f <= 6.0) {
      dangerFreqCount += 1;
      if (p !== null && p !== undefined && p > 500) {
        dangerPowerCount += 1;
      }
    }

    // update ratios display
    const dangerRatio = totalFreqCount > 0 ? (dangerFreqCount / totalFreqCount) : 0;
    const dangerPowerRatio = totalFreqCount > 0 ? (dangerPowerCount / totalFreqCount) : 0;
    document.getElementById('report_danger_ratio').innerText = (dangerRatio * 100).toFixed(1) + '%';
    document.getElementById('report_danger_power_ratio').innerText = (dangerPowerRatio * 100).toFixed(1) + '%';
  }
});

socket.on('error', (d)=>{ alert(d.msg || '服务器错误'); });

document.getElementById('startBtn').addEventListener('click', ()=>{
  if(running) return;
  const filename = document.getElementById('fileSelect').value;
  const eps = parseFloat(document.getElementById('eps').value) || 0.1;
  fetch('/');
  socket.emit('start_stream', { filename: filename, eps: eps });
  running = true;
});

document.getElementById('stopBtn').addEventListener('click', ()=>{
  // simple reload to stop; more elegant stop can be added
  location.reload();
});

window.onload = ()=>{
  createCharts();
};

// grading config management
document.getElementById('save_config').addEventListener('click', ()=>{
  const txt = document.getElementById('grading_config').value.trim();
  try{
    const obj = JSON.parse(txt);
    localStorage.setItem('ring_grading_config', JSON.stringify(obj));
    alert('规则已保存到本地 (localStorage)。');
  }catch(e){
    alert('JSON 解析错误: ' + e.message);
  }
});

document.getElementById('clear_config').addEventListener('click', ()=>{
  localStorage.removeItem('ring_grading_config');
  document.getElementById('grading_config').value = '';
  document.getElementById('report_rating').innerText = '未配置评分规则';
  alert('已清除本地规则');
});

document.getElementById('apply_config').addEventListener('click', ()=>{
  const raw = localStorage.getItem('ring_grading_config');
  if(!raw){ alert('尚未保存评分规则，请先填写并保存。'); return; }
  let cfg;
  try{ cfg = JSON.parse(raw); }catch(e){ alert('本地规则解析失败'); return; }
  // expected schema example: {"duration":[5,10],"danger_ratio":[0.2,0.5],"danger_power_ratio":[0.1,0.3],"labels":["低","中","高"]}
  const labels = (cfg.labels && Array.isArray(cfg.labels) && cfg.labels.length>=3) ? cfg.labels : null;
  if(!labels){ alert('规则需要包含 labels 数组（至少 3 个等级）'); return; }

  // compute simple score: for each metric, 0 if < lower, 1 if between, 2 if > upper
  function scoreMetric(value, range){
    if(value === null || value === undefined) return 0;
    const low = range[0]; const high = range[1];
    if(value <= low) return 0;
    if(value > low && value <= high) return 1;
    return 2;
  }

  const dur = maxContinuous || 0;
  const dangerRatio = totalFreqCount>0 ? (dangerFreqCount/totalFreqCount) : 0;
  const dangerPowerRatio = totalFreqCount>0 ? (dangerPowerCount/totalFreqCount) : 0;

  const s1 = cfg.duration ? scoreMetric(dur, cfg.duration) : 0;
  const s2 = cfg.danger_ratio ? scoreMetric(dangerRatio, cfg.danger_ratio) : 0;
  const s3 = cfg.danger_power_ratio ? scoreMetric(dangerPowerRatio, cfg.danger_power_ratio) : 0;
  const totalScore = s1 + s2 + s3; // 0..6

  // map totalScore to labels: 0-1 -> labels[0], 2-4 -> labels[1], 5-6 -> labels[2]
  let rating = labels[1];
  if(totalScore <= 1) rating = labels[0];
  else if(totalScore >=5) rating = labels[2];

  document.getElementById('report_rating').innerText = rating + ` (score=${totalScore})`;
  alert('已应用评分规则，评级已更新');
});

// load saved config into textarea on start
window.addEventListener('load', ()=>{
  const raw = localStorage.getItem('ring_grading_config');
  if(raw) document.getElementById('grading_config').value = raw;
});
