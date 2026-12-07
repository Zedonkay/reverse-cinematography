const picker = Object.fromEntries(
  ['shot', 'lightingInput', 'directionTask', 'direction', 'hdr', 'scene', 'exposure']
    .map(id => [id, document.getElementById(id)])
);
const byId = id => document.getElementById(id);
const directionTasks = {
  'training-full/direct': 'Expanded · measured single lamp',
  'training-full/mixed': 'Expanded · mixed lighting',
  'training-v1/direct': 'First cohort · measured single lamp',
  'training-v1/mixed': 'First cohort · mixed lighting',
  'training-hdr/direction': 'Matched · brightest direction'
};
const regimes = {frozen: 'Frozen DINOv3 + head', scratch: 'Standalone DeiT-Tiny'};
const comparisonArms = {portrait: 'Portrait only', eyes: 'Reconstructed eyes only', combined: 'Portrait + eyes'};

function setOptions(element, entries, defaultValue) {
  const before = element.value;
  element.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
  if (entries.some(([value]) => value === before)) element.value = before;
  else if (entries.some(([value]) => value === defaultValue)) element.value = defaultValue;
  element.disabled = entries.length === 0;
  if (entries.length === 0) element.add(new Option('Unavailable', ''));
}

function addDownload(element, words, path, label) {
  const a = document.createElement('a');
  a.href = path;
  a.textContent = label;
  a.download = '';
  element.replaceChildren(document.createTextNode(words), a);
}

function lightingOptions(predictions) {
  const labels = {portrait: 'Portrait only', eyes: 'Eyes only', combined: 'Portrait + eyes'};
  const selectedInput = picker.lightingInput.value;
  return Object.keys(predictions).flatMap(key => {
    const arm = key.split('/').at(-1);
    const input = arm.split('-').at(-1);
    if (selectedInput !== 'all' && selectedInput !== input) return [];
    return [[key, labels[input] ? `${labels[input]} · ${key}` : key]];
  });
}

function drawComparison(still) {
  const rows = Object.entries(regimes).map(([regime, label]) => {
    const row = document.createElement('tr');
    const regimeHeading = document.createElement('th');
    regimeHeading.scope = 'row';
    regimeHeading.textContent = label;
    row.append(regimeHeading);
    for (const [arm, inputLabel] of Object.entries(comparisonArms)) {
      const cell = document.createElement('td');
      const model = `${regime}/${arm}`;
      const direction = still.directions[`${picker.directionTask.value}/${model}`]?.degrees;
      const angles = document.createElement('p');
      angles.className = 'comparison-angle';
      angles.textContent = direction
        ? `Az ${direction[0].toFixed(1)}° · El ${direction[1].toFixed(1)}°`
        : 'Direction unavailable';
      cell.append(angles);
      const folder = still.hdr[model];
      if (folder) {
        const image = document.createElement('img');
        image.alt = `${label}, ${inputLabel}: matched HDR prediction`;
        image.src = `${folder}/ev${picker.exposure.value}.png`;
        cell.append(image);
      } else {
        const unavailable = document.createElement('p');
        unavailable.textContent = 'HDR unavailable';
        cell.append(unavailable);
      }
      row.append(cell);
    }
    return row;
  });
  byId('comparisonRows').replaceChildren(...rows);
}

function draw() {
  const still = archive.stills[picker.shot.value];
  drawComparison(still);
  const activeDirection = still.directions[picker.direction.value];
  const point = activeDirection?.degrees ?? still.earlier_directions[picker.direction.value];
  byId('dot').hidden = !point;
  if (point) {
    byId('dot').setAttribute('cx', 140 + point[0] * 130 / 180);
    byId('dot').setAttribute('cy', 55 - point[1] * 45 / 90);
  }
  byId('angle').textContent = point
    ? `Azimuth ${point[0].toFixed(1)}° · Elevation ${point[1].toFixed(1)}°`
    : 'Direction unavailable at this input.';

  const hdr = still.hdr[picker.hdr.value];
  const hdrImage = byId('hdrImage');
  picker.exposure.disabled = !hdr && Object.keys(still.hdr).length === 0;
  hdrImage.hidden = !hdr;
  if (hdr) {
    hdrImage.src = `${hdr}/ev${picker.exposure.value}.png`;
    addDownload(byId('hdrInfo'), 'Relative radiance with footprint alpha. ', `${hdr}/radiance.json.gz`, 'Download data');
  } else {
    byId('hdrInfo').textContent = 'HDR unavailable for this still.';
  }

  const geometry = still.scene[picker.scene.value];
  const depthImage = byId('depthImage');
  depthImage.hidden = !geometry;
  if (geometry) {
    depthImage.src = `${geometry.folder}/depth.png`;
    const coverage = Math.round(100 * geometry.coverage);
    addDownload(byId('depthInfo'), `${coverage}% displayed support. `, `${geometry.folder}/depth.json.gz`, 'Download depth and mask');
  } else {
    byId('depthInfo').textContent = 'Scene estimates require both recovered views.';
  }
}

function changeStill() {
  const still = archive.stills[picker.shot.value];
  const credit = document.createElement('a');
  credit.href = still.source_credit;
  credit.textContent = 'Credited still source';
  const samples = still.native_samples
    ? ` · Native eye samples ${still.native_samples.map(n => n.toLocaleString()).join(' / ')}`
    : ' · Two-eye inputs unavailable';
  byId('credit').replaceChildren(credit, document.createTextNode(samples));
  const modern = lightingOptions(still.directions);
  const earlier = picker.lightingInput.value === 'all'
    ? Object.keys(still.earlier_directions).map(k => [k, `Archived · ${k}`])
    : [];
  setOptions(picker.direction, [...modern, ...earlier], 'training-full/direct/frozen/combined');
  setOptions(picker.hdr, lightingOptions(still.hdr), 'frozen/combined');
  setOptions(picker.scene, Object.keys(still.scene).map(k => [k, k]), 'all');
  draw();
}

const shots = Object.entries(archive.stills).sort((a,b) =>
  Number(b[1].role === 'New selection') - Number(a[1].role === 'New selection')
);
setOptions(picker.shot, shots.map(([k, v]) => [k, `${v.title} (${v.year}) · ${v.role}`]));
setOptions(picker.directionTask, Object.entries(directionTasks), 'training-full/direct');
picker.shot.addEventListener('change', changeStill);
picker.lightingInput.addEventListener('change', changeStill);
for (const key of ['directionTask', 'direction', 'hdr', 'scene', 'exposure']) picker[key].addEventListener('change', draw);
changeStill();
