'use strict';

const emptyVertices = new Float32Array();
const xyzNames = ['X', 'Y', 'Z'];
const sliceNames = {
    temperature: '温度', velocity: '速度', density: '密度', pressure: '压强',
    oxygen: '氧气浓度', soot: 'SOOT 浓度', co: 'CO 浓度'
};
const fuelNames = ['PROPANE', 'METHANE', 'N-HEPTANE', 'PROPYLENE', 'ETHANOL', 'METHANOL', 'HYDROGEN', 'ETHYLENE'];

function benchOptions(select, pairs, current = '') {
    select.replaceChildren(...pairs.map(([value, title]) => new Option(title, value)));
    if (pairs.some(([value]) => String(value) === String(current))) select.value = String(current);
}

function benchButton(label, action, selected) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.onclick = action;
    if (selected !== undefined) button.setAttribute('aria-pressed', String(selected));
    return button;
}

function showCanvasNote(message) {
    const label = get('canvasNote');
    label.hidden = !message;
    label.textContent = message;
}

function benchNumber(id, label) {
    const input = get(id);
    const number = input.valueAsNumber;
    if (!Number.isFinite(number)) throw Error(formatAppText`请填写${label}。`);
    return number;
}

function coloredEdges(items, color) {
    return geometry(items, true, color);
}

function combineVertices(...arrays) {
    const flat = new Float32Array(arrays.reduce((total, array) => total + array.length, 0));
    let offset = 0;
    for (const array of arrays) { flat.set(array, offset); offset += array.length; }
    return flat;
}

function uploadPoints(points = {}) {
    const xyz = points.xyz || [], rgb = points.rgb || [];
    const result = new Float32Array(6 * xyz.length);
    for (let i = 0; i < xyz.length; i++) {
        result.set(xyz[i].slice(0, 3), 6 * i);
        result.set((rgb[i] || [205, 226, 230]).map(n => Math.max(.15, Math.min(1, n / 255))), 6 * i + 3);
    }
    return result;
}

function initializeScenePhotos(photos) {
    if (!photos.length) return;
    const toggle = get('benchPhotoToggle'), panel = get('benchPhotos');
    const image = get('benchPhotoImage'), error = get('benchPhotoError');
    const previous = get('benchPhotoPrev'), next = get('benchPhotoNext'), full = get('benchPhotoOpen');
    const map = get('benchPhotoMap'), evidence = get('benchPhotoEvidence');
    const locate = get('benchPhotoLocate'), reset = get('benchPhotoReset');
    const candidateList = get('benchPhotoCandidates'), details = get('benchPhotoStatus');
    const hasEvidence = photos.some(photo => Array.isArray(photo.detections));
    const labels = {extinguisher:'灭火器', 'fire extinguisher':'灭火器', 'fire door':'防火门候选', 'yellow door':'黄色门',
        door:'门', 'electrical cabinet':'配电柜候选', cabinet:'柜体', chair:'椅子',
        table:'桌子', monitor:'显示器', pipe:'管线', 'fire alarm':'火灾报警器'};
    let index = Math.max(0, photos.findIndex(photo => photo.detections?.some(row => row.xyz.length)));
    let current = null;
    let previousView = null;

    function labelOf(row) {
        const key = row.label.toLowerCase();
        return Object.hasOwn(labels, key) ? labels[key] : row.label;
    }

    function restoreView() {
        if (!previousView) return;
        ({center, zoom} = previousView);
        previousView = null;
        reset.hidden = true;
        filter();
    }

    function shape(type, attributes) {
        const element = document.createElementNS('http://www.w3.org/2000/svg', type);
        for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
        return element;
    }

    function paintPhoto() {
        const w = image.naturalWidth, h = image.naturalHeight;
        const hidden = !current || !w || !h || image.hidden;
        map.toggleAttribute('hidden', hidden);
        map.replaceChildren();
        if (hidden) return;
        map.setAttribute('viewBox', `0 0 ${w} ${h}`);
        const [x0, y0, x1, y1] = current.box;
        map.append(...current.mask.map(polygon => shape('polygon', {
            points:polygon.map(([u,v]) => `${u*w},${v*h}`).join(' '),
            fill:'#ffca5b', 'fill-opacity':.22, stroke:'#ffc759', 'stroke-width':1, 'vector-effect':'non-scaling-stroke'
        })));
        map.append(shape('rect', {x:x0*w,y:y0*h,width:(x1-x0)*w,height:(y1-y0)*h,
            fill:'none',stroke:'#ffc759','stroke-width':2,'stroke-dasharray':current.mask.length ? '6 4' : 'none',
            'vector-effect':'non-scaling-stroke'}));
        map.append(...current.uv.map(([u,v]) =>
            shape('circle', {cx:u*w,cy:v*h,r:Math.max(3,w/320),fill:'#ffd36d'})));
    }

    function selectCandidate(row) {
        current = row;
        const xyz = row?.xyz || [];
        review.bench.photoPreview = xyz.length ? {
            label:labelOf(row), pointCount:row.point_count,
            vertices:uploadPoints({xyz,rgb:xyz.map(() => [255,199,89])})
        } : null;
        const rows = photos[index].detections || [];
        const names = rows.map(labelOf);
        const buttons = rows.map((candidate, i) => {
            const name = names[i];
            const repeated = names.filter(item => item === name).length > 1;
            const number = repeated ? names.slice(0, i + 1).filter(item => item === name).length : null;
            return benchButton(number ? `${name} ${number}` : name,
                () => { restoreView(); selectCandidate(candidate); }, candidate === row);
        });
        candidateList.replaceChildren(...buttons);
        locate.hidden = !xyz.length;
        const origin = row?.origin === 'photo_annotation' ? '照片人工标注' :
            Number.isFinite(row?.cabinet_score) ? `配电柜分类分数 ${row.cabinet_score.toFixed(2)}` :
            row ? `AI 图像分数 ${row.score.toFixed(2)}` : '';
        const support = row?.measured_depth ? ' · 实测深度核对' :
            row?.views ? ` · ${row.views} 个视角支持` : '';
        details.textContent = row ?
            `${origin} · ${xyz.length ?
                `${row.point_count} 个关联点${support}${row.depth_joint_count ? ` · ${row.depth_joint_count} 点深度均吻合` : ''}` :
                '三维点证据不足'}` :
            formatAppText('这张照片没有可显示的识别候选。');
        paintPhoto();
        filter();
    }

    function showPhoto() {
        const photo = photos[index];
        restoreView();
        image.hidden = false;
        error.hidden = true;
        image.alt = `现场照片 ${photo.name}`;
        image.src = photo.url;
        full.href = photo.url;
        get('benchPhotoName').textContent = `${index + 1} / ${photos.length} · ${photo.name}`;
        const candidates = photo.detections || [];
        selectCandidate(candidates.find(row => row.xyz.length) || candidates[0] || null);
    }
    function setOpen(open) {
        panel.hidden = !open;
        panel.closest('.stage').classList.toggle('with-photos', open);
        review.bench.photosOpen = open;
        toggle.setAttribute('aria-expanded', String(open));
        toggle.textContent = open ? '收起现场照片' : formatAppText`现场照片（${photos.length}）`;
        if (!open) restoreView();
        filter();
    }
    image.onload = paintPhoto;
    image.onerror = () => {
        image.hidden = true;
        error.hidden = false;
        paintPhoto();
    };
    locate.onclick = () => {
        const xyz = current?.xyz || [];
        if (!xyz.length) return;
        previousView ||= {center:center.slice(), zoom};
        const limits = [0,1,2].map(axis => {
            const coordinate = xyz.map(point => point[axis]);
            return [Math.min(...coordinate), Math.max(...coordinate)];
        });
        center = limits.map(([a,b]) => (a+b)/2);
        const extent = Math.max(...limits.map(([a,b]) => b-a));
        zoom = Math.max(.45, Math.min(10, radius / Math.max(.60, .95*extent)));
        reset.hidden = false;
        get('benchViewModes').children[2].click();
    };
    reset.onclick = restoreView;
    evidence.hidden = !hasEvidence;
    previous.disabled = next.disabled = photos.length === 1;
    previous.onclick = () => { index = (index + photos.length - 1) % photos.length; showPhoto(); };
    next.onclick = () => { index = (index + 1) % photos.length; showPhoto(); };
    toggle.hidden = false;
    toggle.onclick = () => setOpen(panel.hidden);
    showPhoto();
    setOpen(true);
}

function initializeBenchReview(data) {
    const initial = review.initial || {};
    const updates = Array.isArray(data.initial_openings) ? data.initial_openings : (initial.openings || []);
    const excluded = data.initial_excluded_walls || initial.excluded_walls || [];
    const openBoundaries = data.initial_open_boundaries || initial.open_boundaries || [];
    const blocks = data.initial_block_edits || initial.block_edits || [];
    review.bench = {
        data, mode: data.photos?.length ? 'overlay' : 'model', pointVertices: uploadPoints(data.points),
        updates: new Map(updates.map(row => [row.id, {...row}])),
        excluded: new Set(excluded), openBoundaries: new Set(openBoundaries), selected: null,
        blocks: new Map(blocks.map(row => [row.id, {...row}])), selectedBlock: null,
        shapeSuggestions: data.shape_suggestions || [],
        reasonSuggestions: data.reason_suggestions || [], reasonAttempts: new Map(), reasonMessages: new Map(),
        resolvedIssues: new Set(), reasonTrial: null,
        seatCandidates: new Map((data.seat_candidates || []).map(row => [row.id, row])),
        selectedSeatCandidate: null, seatCandidatePreview: null, beforeSeatCandidate: null,
        seatTraining: data.seat_training, obstSuggestions: data.obst_suggestions || [], obstTrial: null,
        count: 1,
        initial: {openings: structuredClone(updates), excluded_walls: [...excluded],
                  open_boundaries: [...openBoundaries], block_edits:structuredClone(blocks)}
    };
    document.querySelector('main').classList.add('bench');
    const panel = get('benchReview');
    panel.hidden = false;
    const unknown = get('benchUnknownReview');
    unknown.hidden = false;
    unknown.innerHTML = `
<div id="obstCandidatePanel" class="learned-seat" hidden>
  <p>疑似漏检的物品，需人工复核。</p>
  <div id="obstCandidateList" class="bench-list"></div>
  <div id="obstCandidateReview" class="bench-input-panel" hidden>
    <p id="obstCandidateInfo" class="muted"></p>
    <div class="actions"><button id="obstCandidateApply" type="button">采用修正</button><button id="obstCandidateCancel" type="button">取消核对</button></div>
  </div>
</div>
<details id="seatCandidatePanel" hidden><summary>复核训练打分 <span id="seatCandidateCount" class="muted"></span></summary>
  <div class="bench-group">
    <p id="seatCandidateHelp" class="muted"></p>
    <p id="seatTrainingStats" class="muted" role="status" hidden></p>
    <div id="seatCandidateList" class="bench-list" aria-label="待核对的椅凳候选"></div>
    <div id="seatCandidateReview" class="bench-input-panel" hidden>
      <p id="seatCandidateEvidence" class="muted" aria-live="polite"></p>
      <div id="seatCandidateDecisions" class="actions"></div>
      <button id="seatCandidateBack" type="button">返回全景</button>
    </div>
  </div>
</details>`;
    formatAppMarkup(unknown);
    panel.innerHTML = `
<details id="benchOpenings"><summary>门窗与开口 <span id="benchOpeningCount" class="muted"></span></summary>
  <div class="bench-group">
    <p class="muted">蓝线表示开口，浅灰线表示实体。</p>
    <div id="benchOpeningList" class="bench-list" aria-label="开口与玻璃实体"></div>
    <div class="actions"><button id="benchNewOpening" type="button">在墙上加洞口</button></div>
    <div id="benchOpeningFields" class="bench-input-panel" hidden>
      <div class="bench-fields">
        <label>所在墙面<select id="openingWall"></select></label>
        <label>类型<select id="openingType"><option value="door">门洞</option><option value="window">窗洞</option></select></label>
        <label id="openingLoLabel"><span>水平起点（m）</span><input id="openingLo" type="number" step="any"></label>
        <label id="openingHiLabel"><span>水平终点（m）</span><input id="openingHi" type="number" step="any"></label>
        <label>底标高 Z（m）<input id="openingBottom" type="number" step="any"></label>
        <label>顶标高 Z（m）<input id="openingTop" type="number" step="any"></label>
      </div>
      <div class="bench-checks"><label><input id="openingOn" type="checkbox"> 设为气流开口</label></div>
      <div class="bench-checks"><label><input id="openingForce" type="checkbox"> 按工况假设为开口，即使原扫描有实体</label></div>
      <p id="openingEvidence" class="muted"></p>
      <div class="actions"><button id="benchKeepWall" type="button" hidden>确认此处是实墙</button><button id="benchSaveOpening" type="button">应用洞口设置</button><button id="benchUndoOpening" type="button">撤销该项修改</button></div>
    </div>
    <details id="benchConfirmedWalls" hidden>
      <summary>已确认的实墙区域 <span id="benchConfirmedWallCount" class="muted"></span></summary>
      <div id="benchConfirmedWallList" class="bench-list"></div>
    </details>
    <div class="bench-fields"><label>多余墙面<select id="extraWall"></select></label><div><button id="wallExclude" type="button">从模型中移除</button></div></div>
    <p id="boundaryWallEvidence" class="muted" hidden></p>
    <div class="actions"><button id="wallConfirmOpen" type="button">确认实际开敞并移除整面</button></div>
    <div id="excludedWalls" class="bench-list" aria-label="已移除墙面"></div>
  </div>
</details>`;
    formatAppMarkup(panel);
    const objectTools = get('benchObjectTools');
    objectTools.hidden = false;
    objectTools.innerHTML = `
<details id="furnitureTools" hidden><summary>整件家具修正</summary><div class="bench-group">
  <div class="bench-fields" id="furnitureFields"></div>
  <label>相对当前方向旋转<select id="furnitureYaw"><option value="0">0°</option><option value="90">90°</option><option value="180">180°</option><option value="270">270°</option></select></label>
  <div class="actions"><button type="button" id="furnitureApply">预览尺寸、位置和朝向</button><button type="button" id="furnitureUndo">撤销整件几何修改</button></div>
  <div class="actions"><button type="button" id="furnitureFalse">误识别 · 移除</button><button type="button" id="furnitureDuplicate">重复识别 · 移除</button></div>
  <div id="furnitureSuggestions" class="bench-list"></div>
</div></details>
<details id="benchBlockPanel" hidden><summary>校正所选物品的 OBST</summary><div class="bench-group">
  <label>部件<select id="blockSelect"></select></label>
  <div id="blockEditor" class="bench-input-panel" hidden>
    <label>类别<select id="blockKind"></select></label>
    <div class="bench-fields" id="blockBounds"></div>
    <label>拖动哪一侧<select id="blockFace"></select></label>
    <p class="muted">按住 Shift 在左侧视图拖动。拖动只改变所选一侧，松开后可用坐标微调。</p>
    <div class="actions"><button id="blockApply" type="button">应用尺寸</button><button id="blockRemove" type="button">删除该块</button><button id="blockUndo" type="button">撤销该项修改</button></div>
  </div>
</div></details>`;
    formatAppMarkup(objectTools);
    const modes = get('benchViewModes');
    modes.hidden = false;
    for (const [id, name] of [['cloud','原始点云'], ['model','模型'], ['overlay','点云＋模型'], ['fill','点云＋补全位置']]) {
        const button = benchButton(name, () => {
            review.bench.mode = id;
            for (const btn of modes.children) btn.setAttribute('aria-pressed', String(btn === button));
            filter();
        }, id === review.bench.mode);
        modes.append(button);
    }
    const wallPairs = (data.wall_ids || []).map(w => [w.id, w.name || w.id]);
    benchOptions(get('openingWall'), wallPairs);
    benchOptions(get('extraWall'), wallPairs);
    get('benchNewOpening').disabled = !wallPairs.length;
    get('wallExclude').disabled = !wallPairs.length;
    get('wallConfirmOpen').disabled = !wallPairs.length;
    get('benchNewOpening').onclick = () => focusOpening(newOpening());
    get('openingWall').onchange = () => {
        const original = review.bench.selected;
        const id = get('openingWall').value;
        if (original && id) focusOpening({...newOpening(id), id: original.id, kind: get('openingType').value});
    };
    get('benchSaveOpening').onclick = saveOpening;
    get('benchKeepWall').onclick = confirmOpeningWall;
    get('openingOn').onchange = updateOpeningControls;
    get('openingForce').onchange = updateOpeningControls;
    get('benchUndoOpening').onclick = () => {
        if (!active || busy) return;
        const key = review.bench.selected?.id;
        if (!key) return;
        if (review.bench.updates.has(key)) rememberReviewEdit('撤销洞口修改');
        review.bench.updates.delete(key);
        review.bench.selected = null;
        get('benchOpeningFields').hidden = true;
        drawOpeningList(); filter();
    };
    get('extraWall').onchange = () => {
        const id = get('extraWall').value;
        if (review.groups.has(id)) selectReviewGroup(id);
        drawBoundaryEvidence();
    };
    get('wallExclude').onclick = () => excludeBoundaryWall(false);
    get('wallConfirmOpen').onclick = () => excludeBoundaryWall(true);
    renderSeatCandidatePanel();
    drawOpeningList();
    initializeBlocks();
    initializeFurnitureTools();
    initializeObstTraining(data.obst_training);
    get('obstCandidateApply').onclick = acceptObstReview;
    get('obstCandidateCancel').onclick = () => { if (!busy) closeObstReview(true); };
    renderObstReview();
    get('seatCandidateBack').onclick = () => { if (!busy) { clearSeatCandidateFocus(); filter(); } };
    renderReviewList();
    initializeScenePhotos(data.photos || []);
}

function renderObstReview() {
    const bench = review.bench;
    const rows = bench.obstSuggestions.filter(row => Array.isArray(row.xb) && row.xb.length === 6 &&
        row.xb.every(Number.isFinite) && row.key);
    const trial = bench.obstTrial;
    get('obstCandidatePanel').hidden = !rows.length && !trial;
    get('obstCandidateList').replaceChildren(...rows.map(row => {
        const coordinates = [0,2,4].map(i => ((row.xb[i]+row.xb[i+1])/2).toFixed(2)).join(', ');
        const kind = row.name || review.classes[row.kind] || row.kind || '物品';
        return benchButton(formatAppText`核对${kind}（${coordinates} m）`, () => openObstReview(row), row.key === trial?.row.key);
    }));
    get('obstCandidateReview').hidden = !trial;
    if (trial) {
        const sources = trial.row.matched_sources;
        get('obstCandidateInfo').textContent = formatAppText('请对照黄框与原始点云。') +
            (Number.isInteger(sources) && sources > 0 ? formatAppText`本建议匹配了 ${sources} 份已确认的训练点云。` : '');
    }
    get('obstCandidateApply').disabled = get('obstCandidateCancel').disabled = busy;
}

function openObstReview(row) {
    if (!active || busy) return;
    const bench = review.bench;
    if (review.missTrial || bench.reasonTrial || seatChangesPending()) {
        showReviewStatus(formatAppText('请先完成当前复核。'));
        return;
    }
    if (bench.selectedSeatCandidate) clearSeatCandidateFocus();
    selectReviewGroup(null);
    const modes = ['cloud','model','overlay','fill'];
    const before = bench.obstTrial?.before || {center:center.slice(), zoom, mode:modes.indexOf(bench.mode)};
    bench.obstTrial = {row, before};
    center = [0,2,4].map(i => (row.xb[i]+row.xb[i+1])/2);
    const extent = Math.max(...[0,2,4].map(i => row.xb[i+1]-row.xb[i]));
    zoom = Math.max(.45,Math.min(10,radius/Math.max(.70,1.15*extent)));
    get('benchViewModes').children[2].click();
    renderObstReview();
    updateReviewUndo();
}

function closeObstReview(restore) {
    const bench = review.bench;
    const before = bench.obstTrial?.before;
    bench.obstTrial = null;
    if (restore && before) {
        center = before.center;
        zoom = before.zoom;
        get('benchViewModes').children[before.mode]?.click();
    }
    renderObstReview();
    updateReviewUndo();
    filter();
}

async function acceptObstReview() {
    const bench = review.bench;
    const trial = bench.obstTrial;
    if (!active || busy || !trial) return;
    busy = true;
    renderObstReview();
    try {
        const edits = collectReviewEdits();
        const result = await post('accept-obst-suggestion', {key:trial.row.key, edits});
        await acceptReviewCommit(result, edits);
        recordCommittedUndo(result);
        closeObstReview(true);
        renderReviewList();
        renderReviewDetails();
        showReviewStatus(result.message || formatAppText('已采用修正。'), true);
    } catch (error) {
        showReviewStatus(error.message);
    } finally {
        busy = false;
        renderObstReview();
        updateReviewUndo();
    }
}

function initializeObstTraining(config) {
    if (!config?.enabled) return;
    get('obstTraining').hidden = false;
    get('obstTrainingSource').textContent = config.source || '当前工作台载入的点云';
    const input = get('obstTrainingFile');
    const frame = get('obstTrainingFrame');
    const start = get('obstTrainingStart');
    const note = get('obstTrainingStatus');
    input.onchange = () => {
        start.disabled = !input.files.length;
        note.textContent = '';
    };
    start.onclick = async () => {
        if (!active || busy) return;
        const file = input.files[0];
        if (!file) return;
        if (!/\.fds$/i.test(file.name) || file.size < 1 || file.size > 4 * 1024 ** 2) {
            note.textContent = formatAppText('请选择 4 MiB 以内的非空 FDS 文件。');
            return;
        }
        busy = true;
        start.disabled = input.disabled = frame.disabled = true;
        note.textContent = formatAppText('正在对齐点云和 OBST，检查训练样本。');
        try {
            const result = await post('train-obst-pair', {name:file.name, fds:await file.text(), frame:frame.value});
            const counts = ['accepted','skipped','total_samples'].every(key => Number.isInteger(result[key]))
                ? formatAppText`本次收录 ${result.accepted} 项，跳过 ${result.skipped} 项。模型现有 ${result.total_samples} 项样本。`
                : '';
            note.textContent = (result.message || counts || formatAppText('已完成检查。')) +
                formatAppText(' 在其他场景中，只有点云支持时才采用学习结果。');
        } catch (error) {
            note.textContent = error.message;
        } finally {
            busy = false;
            input.disabled = frame.disabled = !active;
            start.disabled = !active || !input.files.length;
        }
    };
}

const seatCandidateLabels = [
    ['chair','确有椅子'], ['stool','确有凳子'], ['false_positive','没有椅凳'], ['uncertain','暂不确定']
];

function seatCandidateGeometry(row) {
    return row.existing_geometry || ['baseline','existing','existing_geometry','recognized'].includes(row.provenance) ?
        '已识别的椅凳' : '疑似漏检的椅凳';
}

function seatCandidatePosition(row) {
    const pose = row.placement;
    return pose && Number.isFinite(pose.x) && Number.isFinite(pose.y) ?
        formatAppText`（${pose.x.toFixed(2)}, ${pose.y.toFixed(2)} m）` : '';
}

function renderSeatCandidatePanel() {
    const bench = review.bench;
    const panel = get('seatCandidatePanel');
    if (!review.training) {
        panel.hidden = true;
        return;
    }
    const candidates = [...bench.seatCandidates.values()];
    const stats = get('seatTrainingStats');
    const counts = bench.seatTraining?.counts;
    const summary = counts
        ? formatAppText`已有 ${counts.samples} 个标注，来自 ${counts.rooms} 份点云。有效座具 ${counts.positives} 个，误检 ${counts.negatives} 个。`
        : '';
    stats.textContent = bench.seatTraining?.message || summary;
    stats.hidden = !stats.textContent;
    panel.hidden = !candidates.length && stats.hidden;
    get('seatCandidateHelp').textContent = formatAppText('查看原始点云，标注这里是椅子、凳子或误检。确认的标注用于评估和改进座具识别。');
    const activeRow = bench.seatCandidates.get(bench.selectedSeatCandidate);
    const preview = bench.seatCandidatePreview;
    const labelTitle = key => seatCandidateLabels.find(([value]) => value === key)?.[1];
    const pending = candidates.filter(row => !row.label || row.label === 'uncertain').length;
    get('seatCandidateCount').textContent = `· ${pending} 项待核对`;
    const list = get('seatCandidateList');
    list.replaceChildren(...candidates.map(row => benchButton(
        `${seatCandidateGeometry(row)}${seatCandidatePosition(row)} · ${labelTitle(row.label) || '待标注'}`,
        () => focusSeatCandidate(row.id), row === activeRow)));
    get('seatCandidateReview').hidden = !activeRow;
    get('seatCandidateBack').disabled = busy;
    if (!activeRow) return;
    const evidence = preview?.pointCount ? formatAppText`证据含 ${preview.vertexCount} 个原始点，图中高亮 ${preview.pointCount} 个。 ` : '';
    get('seatCandidateEvidence').textContent = (formatAppText`${seatCandidateGeometry(activeRow)}。 ${evidence}${preview?.message || ''}`).trim();
    get('seatCandidateDecisions').replaceChildren(...seatCandidateLabels.map(([key,label]) => {
        const button = benchButton(label, () => submitSeatCandidate(key), activeRow.label === key);
        button.dataset.label = key;
        button.disabled = busy || (!preview?.pointCount && key !== 'uncertain');
        return button;
    }));
}

function candidatePlacementBounds(pose) {
    if (!pose || ![pose.x,pose.y,pose.z,pose.width_m,pose.depth_m,pose.total_height_m].every(Number.isFinite)) return null;
    const [width,depth] = pose.yaw_deg % 180 ? [pose.depth_m,pose.width_m] : [pose.width_m,pose.depth_m];
    return [pose.x-width/2,pose.x+width/2,pose.y-depth/2,pose.y+depth/2,pose.z,pose.z+pose.total_height_m];
}

function clearSeatCandidateFocus() {
    const bench = review.bench;
    const previous = bench.beforeSeatCandidate;
    bench.beforeSeatCandidate = null;
    bench.selectedSeatCandidate = null;
    bench.seatCandidatePreview = null;
    if (previous) {
        center = previous.center;
        zoom = previous.zoom;
        const mode = get('benchViewModes').children[previous.mode];
        if (mode) mode.click();
    }
    renderSeatCandidatePanel();
}

async function focusSeatCandidate(id) {
    if (!active || busy || !review.training) return;
    const bench = review.bench, row = bench.seatCandidates.get(id);
    if (!row) return;
    if (bench.reasonTrial || bench.obstTrial || review.missTrial) { status.textContent = formatAppText('请先完成当前复核。'); return; }
    if (seatChangesPending()) { status.textContent = formatAppText('椅凳表单有未应用的尺寸或坐标。'); return; }
    selectReviewGroup(null);
    bench.beforeSeatCandidate ||= {center:center.slice(), zoom, mode:['cloud','model','overlay','fill'].indexOf(bench.mode)};
    bench.selectedSeatCandidate = id;
    bench.seatCandidatePreview = null;
    busy = true;
    renderSeatCandidatePanel();
    try {
        const result = await post('seat-candidate-preview', {id,edits:collectReviewEdits()});
        const evidence = result.evidence || result;
        const xyz = (evidence.xyz || []).filter(point => point.length === 3 && point.every(Number.isFinite));
        const xb = result.xb || candidatePlacementBounds(result.candidate?.placement || row.placement);
        bench.seatCandidatePreview = {xb, pointCount:xyz.length,
            vertexCount:Number.isInteger(evidence.vertex_count) ? evidence.vertex_count : xyz.length, message:result.message,
            vertices:uploadPoints({xyz,rgb:xyz.map(() => [255,222,93])})};
        if (Array.isArray(xb) && xb.length === 6 && xb.every(Number.isFinite)) {
            center = [0,2,4].map(axis => (xb[axis] + xb[axis+1]) / 2);
            const extent = Math.max(...[0,2,4].map(axis => xb[axis+1]-xb[axis]));
            zoom = Math.max(.45, Math.min(10, radius / Math.max(.70, .90*extent)));
        }
        get('benchViewModes').children[2].click();
        status.textContent = formatAppText('请核对框内黄色原始点。');
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
        renderSeatCandidatePanel();
        filter();
    }
}

async function submitSeatCandidate(label) {
    if (!active || busy || !review.training) return;
    const bench = review.bench, id = bench.selectedSeatCandidate;
    const row = bench.seatCandidates.get(id);
    if (!row || (!bench.seatCandidatePreview?.pointCount && label !== 'uncertain')) return;
    busy = true;
    renderSeatCandidatePanel();
    try {
        const result = await post('seat-candidate-label', {id,label});
        row.label = result.label || label;
        if (result.training) bench.seatTraining = result.training;
        recordCommittedUndo(result, true);
        status.textContent = result.message || (label === 'uncertain' ?
            formatAppText('已标为暂不确定。训练会跳过这条样本。') : formatAppText('标注已保存。'));
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
        renderSeatCandidatePanel();
    }
}

function openingRows(includeExcluded = false) {
    const b = review.bench;
    const rows = new Map((b.data.openings || []).map(row => [row.id, row]));
    for (const row of b.updates.values()) rows.set(row.id, {...rows.get(row.id), ...row});
    return [...rows.values()].filter(row => {
        if (includeExcluded) return true;
        if (row.confirmed_wall === true || b.excluded.has(row.wall_id)) return false;
        const parts = review.groups.get(row.wall_id)?.parts || [];
        return !parts.length || !parts.every(part => b.blocks.get(part)?.delete === true);
    });
}

function solidGlazing(row) {
    return row?.solid_glazing === true || row?.status === 'glazing';
}

function openingDisplayName(row, number) {
    if (solidGlazing(row)) return `玻璃窗面 ${number}`;
    const window = row.kind === 'window';
    if (row.status === 'existing' || row.enabled) return `${window ? '窗洞' : '门洞'} ${number}`;
    const label = row.evidence?.requires_override ? (window ? '窗面候选' : '门扇候选') : (window ? '疑似窗洞' : '疑似门洞');
    return `${label} ${number}`;
}

function originalWallCandidate(id) {
    const row = (review.bench.data.openings || []).find(item => item.id === id);
    return row?.wall_id && !solidGlazing(row) ? row : null;
}

function confirmOpeningWall() {
    if (!active || busy) return;
    const bench = review.bench;
    const row = originalWallCandidate(bench.selected?.id);
    if (!row) return;
    rememberReviewEdit('确认实墙');
    bench.updates.set(row.id, {id:row.id,wall_id:row.wall_id,kind:row.kind,xb:row.xb.slice(),
                               enabled:false,force:false,confirmed_wall:true});
    focusOpening(null);
    drawOpeningList();
    filter();
    showReviewStatus(formatAppText('已标记实墙。请提交修改以保存这条确认。'));
}

function drawBoundaryEvidence() {
    const wall = wallForOpening(get('extraWall').value);
    const evidence = wall?.evidence;
    let text = wall?.open_boundary_hint || '';
    if (!text && evidence) {
        const percent = Math.round(100 * evidence.plane_occupied_fraction);
        text = formatAppText`墙面范围 ${evidence.width_m} × ${evidence.height_m} m，平面点云覆盖 ${percent}%。`;
        if (evidence.has_glass_or_door) text += formatAppText(' 该墙段有门扇或玻璃，请先核对。');
        else if (evidence.nearby_solid_surface) text += formatAppText(' 在附近检测到平行实体面，请先核对。');
    }
    const detail = get('boundaryWallEvidence');
    detail.textContent = text;
    detail.hidden = !text;
}

function excludeBoundaryWall(confirmedOpen) {
    if (!active || busy) return;
    const id = get('extraWall').value;
    if (!id) return;
    const bench = review.bench;
    if (bench.excluded.has(id) && bench.openBoundaries.has(id) === confirmedOpen) return;
    rememberReviewEdit('移除墙面');
    bench.excluded.add(id);
    if (bench.selected?.wall_id === id) {
        bench.selected = null;
        get('benchOpeningFields').hidden = true;
    }
    if (confirmedOpen) {
        bench.openBoundaries.add(id);
        for (const part of review.groups.get(id)?.parts || []) {
            if (bench.blocks.get(part)?.delete === true) bench.blocks.delete(part);
        }
    }
    else bench.openBoundaries.delete(id);
    drawOpeningList();
    filter();
    showReviewStatus(confirmedOpen && review.training
        ? formatAppText('已标记实际开敞侧。提交重生成后，程序将核对点云并记录训练反馈。')
        : formatAppText('整面墙已加入待移除列表。提交重生成后检查。'));
}

function drawOpeningList() {
    const b = review.bench;
    const rows = openingRows();
    get('benchOpeningCount').textContent = rows.length ? `· ${rows.length} 项` : '';
    const label = row => row.enabled === false && b.updates.has(row.id) ? '保留实体' :
        (b.updates.has(row.id) ? '已修改' : row.status === 'existing' ? '已有开口' :
            row.evidence?.requires_override ? '有实体回波' : '待核对');
    get('benchOpeningList').replaceChildren(...(rows.length ? rows.map((row, i) => {
        const title = solidGlazing(row) ? (row.enabled && row.force ? '玻璃窗面 · 工况假设开口' : '玻璃窗面 · 实体') :
            `${openingDisplayName(row, i + 1)} · ${label(row)}`;
        return benchButton(title, () => selectReviewOpening(row), b.selected?.id === row.id);
    }) :
        [document.createTextNode(formatAppText('当前没有洞口，仍可选墙面新增。'))]));
    const confirmations = [...b.updates.values()].filter(row => row.confirmed_wall === true);
    get('benchConfirmedWalls').hidden = !confirmations.length;
    get('benchConfirmedWallCount').textContent = `${confirmations.length} 处`;
    get('benchConfirmedWallList').replaceChildren(...confirmations.map((row, index) =>
        benchButton(formatAppText`撤销实墙确认 · 区域 ${index + 1}（${wallForOpening(row.wall_id)?.name || row.wall_id}）`, () => {
            if (!active || busy) return;
            rememberReviewEdit('撤销实墙确认');
            b.updates.delete(row.id);
            drawOpeningList();
            filter();
            showReviewStatus(formatAppText('已撤销这处实墙确认。请提交修改以保存。'));
        })));
    get('excludedWalls').replaceChildren(...[...b.excluded].map(id => {
        const wall = (b.data.wall_ids || []).find(w => w.id === id);
        const annotation = b.openBoundaries.has(id) ? formatAppText('（已确认开敞）') : '';
        return benchButton(`恢复${wall?.name || id}${annotation}`, () => {
            if (!active || busy) return;
            rememberReviewEdit('恢复墙面');
            b.excluded.delete(id);
            b.openBoundaries.delete(id);
            drawOpeningList();
            filter();
        });
    }));
    drawBoundaryEvidence();
    renderReviewList();
}

function wallForOpening(id) {
    return (review.bench.data.wall_ids || []).find(w => w.id === id);
}

function newOpening(wallId = get('extraWall').value) {
    const bench = review.bench;
    const wall = wallForOpening(wallId) || (bench.data.wall_ids || [])[0];
    if (!wall) return null;
    let id;
    do { id = `new_${bench.count++}`; } while (openingRows(true).some(row => row.id === id));
    const xb = wall.xb.slice(), tangent = wall.axis === 0 ? 1 : 0;
    const offset = tangent * 2;
    const middle = (xb[offset] + xb[offset + 1]) / 2;
    xb[offset] = Math.max(xb[offset], middle - .45);
    xb[offset + 1] = Math.min(xb[offset + 1], middle + .45);
    xb[5] = Math.min(xb[5], xb[4] + 2);
    return {id, wall_id: wall.id, kind: 'door', xb, axis: wall.axis, enabled: true};
}

function updateOpeningControls() {
    const glass = solidGlazing(review.bench.selected);
    const locked = glass && !get('openingForce').checked;
    if (locked) get('openingOn').checked = false;
    for (const id of ['openingOn', 'openingType', 'openingWall', 'openingLo', 'openingHi', 'openingBottom', 'openingTop']) {
        get(id).disabled = locked;
    }
    get('benchSaveOpening').textContent = glass && !get('openingOn').checked ? '保留玻璃实体' : '应用洞口设置';
}

function focusOpening(row) {
    review.bench.selected = row;
    get('benchOpeningFields').hidden = !row;
    if (!row) return;
    get('benchKeepWall').hidden = !originalWallCandidate(row.id);
    const walls = review.bench.data.wall_ids || [];
    const wall = wallForOpening(row.wall_id);
    benchOptions(get('openingWall'), [...(!wall ? [['','先选择所在墙面']] : []), ...walls.map(item => [item.id,item.name || item.id])], wall?.id || '');
    if (wall && review.groups.has(wall.group_id || wall.id)) review.hidden.delete(wall.group_id || wall.id);
    get('openingType').value = row.kind === 'window' ? 'window' : 'door';
    const tangent = (wall?.axis ?? row.axis) === 0 ? 1 : 0;
    get('openingLoLabel').firstElementChild.textContent = formatAppText`${xyzNames[tangent]} 起点（m）`;
    get('openingHiLabel').firstElementChild.textContent = formatAppText`${xyzNames[tangent]} 终点（m）`;
    [get('openingLo').value, get('openingHi').value, get('openingBottom').value, get('openingTop').value] =
        [row.xb[2 * tangent], row.xb[2*tangent + 1], row.xb[4], row.xb[5]].map(value => Number(value.toFixed(6)));
    get('openingOn').checked = row.enabled !== false;
    get('openingForce').checked = row.force === true;
    get('openingEvidence').textContent = row.detail || '';
    updateOpeningControls();
    drawOpeningList(); filter();
}

function saveOpening() {
    if (!active || busy) return;
    const b = review.bench;
    const row = b.selected;
    if (!row) return;
    try {
        const wall = wallForOpening(get('openingWall').value);
        if (!wall) throw Error(formatAppText('请选择这处洞口所在的墙面。'));
        const tangent = wall.axis === 0 ? 1 : 0, xb = wall.xb.slice();
        xb[2*tangent] = benchNumber('openingLo', '水平起点');
        xb[2*tangent+1] = benchNumber('openingHi', '水平终点');
        xb[4] = benchNumber('openingBottom', '洞口底标高'); xb[5] = benchNumber('openingTop', '洞口顶标高');
        if (xb[2*tangent] >= xb[2*tangent+1] || xb[4] >= xb[5]) throw Error(formatAppText('洞口的终点和顶标高必须分别大于起点和底标高。'));
        const output = {id: row.id, wall_id: wall.id, kind: get('openingType').value, xb, enabled: get('openingOn').checked};
        output.force = output.enabled && get('openingForce').checked;
        if (solidGlazing(row) && output.enabled && !output.force) throw Error(formatAppText('开口会切掉玻璃实体，请先明确工况假设。'));
        if (JSON.stringify(b.updates.get(row.id)) === JSON.stringify(output)) return;
        rememberReviewEdit('修改洞口');
        b.updates.set(row.id, output);
        focusOpening({...row, ...output, status: 'edited', axis: wall.axis});
        status.textContent = solidGlazing(row) && !output.enabled ? formatAppText('将保留玻璃实体，提交后保存复核结论。') :
            formatAppText('洞口修改已加入本轮，提交重生成后检查实际切口。');
    } catch (error) { status.textContent = error.message; }
}

function benchGeometry(skip = false) {
    const b = review.bench;
    if (!b) return {};
    return {openings: skip ? b.initial.openings : [...b.updates.values()],
        excluded_walls: skip ? b.initial.excluded_walls : [...b.excluded],
        open_boundaries: skip ? b.initial.open_boundaries : [...b.openBoundaries],
        block_edits: skip ? b.initial.block_edits : [...b.blocks.values()]};
}

function acceptBenchResult(result, edits) {
    if (!review.bench) return;
    review.bench.initial = structuredClone({openings: edits.openings, excluded_walls: edits.excluded_walls,
                                           open_boundaries: edits.open_boundaries || [], block_edits:edits.block_edits});
    const metadata = {...result?.rebuild?.workbench, ...result?.workbench};
    if (Array.isArray(metadata.shape_suggestions)) review.bench.shapeSuggestions = metadata.shape_suggestions;
    if (Array.isArray(metadata.reason_suggestions)) review.bench.reasonSuggestions = metadata.reason_suggestions;
    if (Array.isArray(metadata.obst_suggestions)) {
        review.bench.obstSuggestions = metadata.obst_suggestions;
        renderObstReview();
    }
    if (metadata.seat_training) {
        review.bench.seatTraining = metadata.seat_training;
        renderSeatCandidatePanel();
    }
}

const furnitureShell = new Set(['floor','wall','ceiling','door','window','column','beam']);

function furnitureParts(id, includeDeleted = false) {
    return allBlocks().filter(row => (row.group_id || row.id) === id && (includeDeleted || !row.delete));
}

function furnitureBounds(rows) {
    return [0,1,2,3,4,5].map(i => (i % 2 ? Math.max : Math.min)(...rows.map(row => row.xb[i])));
}

function initializeFurnitureTools() {
    const form = get('furnitureFields');
    for (const title of ['中心 X','中心 Y','底高 Z','宽 X','深 Y','总高 Z']) {
        const label = document.createElement('label');
        const field = document.createElement('input');
        field.type = 'number';
        field.step = 'any';
        field.id = 'furnitureValue' + form.children.length;
        label.append(title + formatAppText('（m）'), field);
        form.append(label);
    }
    get('furnitureApply').onclick = transformFurniture;
    get('furnitureUndo').onclick = restoreFurniture;
    get('furnitureFalse').onclick = () => removeFurniture('incorrect_detection');
    get('furnitureDuplicate').onclick = () => removeFurniture('duplicate');
}

function renderFurnitureTools() {
    if (!review.bench) return;
    const id = review.selectedId;
    const group = review.groups.get(id) || benchAddedGroups().find(row => row.id === id);
    const panel = get('furnitureTools');
    const rows = furnitureParts(id);
    const base = (review.bench.data.blocks || []).some(row => (row.group_id || row.id) === id);
    panel.hidden = !group || furnitureShell.has(group.kind) || (!rows.length && !base) ||
        Boolean(seatPlacementFor(id));
    if (panel.hidden) return;
    const values = get('furnitureFields');
    values.hidden = !rows.length;
    get('furnitureYaw').parentNode.hidden = !rows.length;
    for (const key of ['furnitureApply','furnitureFalse','furnitureDuplicate']) get(key).disabled = !rows.length;
    get('furnitureYaw').value = '0';
    if (rows.length) {
        const [a,b,c,d,e,f] = furnitureBounds(rows);
        [(a+b)/2,(c+d)/2,e,b-a,d-c,f-e].forEach((value,i) => {
            get('furnitureValue'+i).value = Number(value.toFixed(5));
        });
    }
    const candidates = review.bench.shapeSuggestions.filter(row => row.id === id);
    get('furnitureSuggestions').replaceChildren(...candidates.map(row => {
        const alreadyFit = row.block_edits.every(edit => review.bench.blocks.get(edit.id)?.auto_fit === true);
        const label = alreadyFit ? '确认当前 L 形桌面为训练样本' : row.summary ? `试用 ${row.summary}` : '预览修正建议';
        const button = benchButton(label, () => {
            const previous = [...review.bench.blocks.values()];
            const records = previous.filter(r => !furnitureParts(id, true).some(part => part.id === r.id));
            const copy = row.block_edits.map(edit => ({...edit}));
            if (copy.some(edit => records.some(existing => existing.id === edit.id))) {
                status.textContent = formatAppText('建议和其他待提交物块重叠，请先提交其他修改。');
                return;
            }
            const reason = copy.every(edit => edit.delete) ? 'incorrect_detection' : 'size';
            stageFurniture([...records,...copy], id, reason);
        });
        return button;
    }));
}

async function stageFurniture(records, id, reason = null, fitIds = null) {
    if (busy || !active) return;
    const edits = collectReviewEdits();
    edits.block_edits = records;
    if (reason === 'restore') {
        delete edits.issues[id];
    } else if (reason && review.groups.has(id)) {
        edits.issues[id] = {reasons:[reason], note:review.issues.get(id)?.note || ''};
    }
    busy = true;
    try {
        const result = await post('preview-blocks', {edits, fit_ids:fitIds});
        rememberReviewEdit('修改整件家具');
        if (reason === 'restore') review.issues.delete(id);
        else if (reason && review.groups.has(id)) review.issues.set(id, edits.issues[id]);
        review.bench.blocks = new Map(result.block_edits.map(row => [row.id,row]));
        review.regeneratedBoxes = regeneratedPreview(result);
        review.regeneratedKey = geometryKey();
        focusBlock(null);
        renderReviewList(); renderReviewDetails(); filter();
        status.textContent = review.training ? formatAppText('已通过几何检查。提交后将检验点云证据，合格修改进入本地训练。') :
            formatAppText('已通过几何检查。点击「提交修改并重生成预览」保存。');
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
    }
}

function transformFurniture() {
    try {
        const id = review.selectedId;
        const rows = furnitureParts(id);
        if (!rows.length) return;
        const current = furnitureBounds(rows);
        const requested = [0,1,2,3,4,5].map(i => benchNumber('furnitureValue'+i, '家具位置或尺寸'));
        const orientation = {
            '0':[[0,1],[1,1]], '90':[[1,-1],[0,1]],
            '180':[[0,-1],[1,-1]], '270':[[1,1],[0,-1]]
        }[get('furnitureYaw').value];
        const size = requested.slice(3);
        if (size.some(n => n <= 0)) throw Error(formatAppText('家具的宽、深和高必须大于零。'));
        const starts = [(current[0]+current[1])/2,(current[2]+current[3])/2,current[4]];
        const dims = [0,2,4].map(i => current[i+1] - current[i]);
        const changed = new Map(review.bench.blocks);
        for (const row of rows) {
            const coordinates = Array.from({length:6}, (_,i) => (
                (row.xb[i] - starts[Math.floor(i/2)]) / dims[Math.floor(i/2)] * size[Math.floor(i/2)]
            ));
            const xy = orientation.flatMap(([axis, sign],i) => {
                const pair = coordinates.slice(2*axis, 2*axis+2).map(v => requested[i]+sign*v);
                return sign > 0 ? pair : pair.reverse();
            });
            const xb = [...xy, requested[2]+coordinates[4], requested[2]+coordinates[5]];
            const edit = {...row, xb, delete:false, kind:review.labels.get(id) || row.kind};
            if (row.xb.some((value,i) => Math.abs(value - xb[i]) > 1e-7)) delete edit.auto_fit;
            changed.set(row.id, edit);
        }
        const moved = requested.slice(0,3).some((v,i) => Math.abs(v-starts[i]) > .001);
        const reason = get('furnitureYaw').value !== '0' ? 'angle' : moved ? 'position' : 'size';
        stageFurniture([...changed.values()], id, reason, rows.map(row => row.id));
    } catch (error) {
        status.textContent = error.message;
    }
}

function removeFurniture(reason) {
    const id = review.selectedId;
    const changed = new Map(review.bench.blocks);
    for (const row of furnitureParts(id)) {
        if (row.id.startsWith('user_obst_')) changed.delete(row.id);
        else changed.set(row.id, {id:row.id, delete:true});
    }
    stageFurniture([...changed.values()], id, reason);
}

function restoreFurniture() {
    const id = review.selectedId;
    const base = review.bench.data.blocks || [];
    const owned = new Set(base.filter(row => (row.group_id || row.id) === id).map(row => row.id));
    const records = [...review.bench.blocks.values()].filter(row => !owned.has(row.id) && (row.group_id || row.id) !== id);
    stageFurniture(records, id, 'restore');
}

function fillTriangles(fills, mesh) {
    const vertices = [];
    if (mesh?.triangles) {
        for (const triangle of mesh.triangles) {
            for (const index of triangle) vertices.push(...mesh.xyz[index],1,.47,.10);
        }
        return new Float32Array(vertices);
    }
    for (const {xb:[a,b,c,d,,z]} of fills) {
        for (const [x,y] of [[a,c],[b,c],[b,d],[a,c],[b,d],[a,d]]) vertices.push(x,y,z,1,.47,.10);
    }
    return new Float32Array(vertices);
}

function paintBenchReview(highlight, painted, repairing) {
    const b = review.bench;
    const present = b.mode === 'overlay' || b.mode === 'cloud' || b.mode === 'fill';
    const model = b.mode === 'model';
    paintScene(model ? painted : [], model ? visible : [], b.mode === 'overlay' ? visible : []);
    const seatCandidate = b.seatCandidatePreview;
    const seatFrame = seatCandidate?.xb ? coloredEdges([{xb:seatCandidate.xb}], [1,.85,.25]) : emptyVertices;
    const trial = review.missTrial;
    const trialEdges = coloredEdges(trial?.placed.boxes || [], [1,.90,.36]);
    const obstFrame = b.obstTrial ? coloredEdges([b.obstTrial.row], [1,.85,.25]) : emptyVertices;
    renderer.upload(3, b.mode !== 'fill' ? combineVertices(coloredEdges(highlight, [1,.77,.25]), seatFrame, trialEdges, obstFrame) : emptyVertices);
    const samplePoints = seatCandidate?.vertices;
    const photo = b.photosOpen && b.mode !== 'fill' ? b.photoPreview : null;
    const extraPoints = [samplePoints, trial?.points, photo?.vertices].filter(points => points?.length);
    renderer.upload(4, present ? (extraPoints.length ? combineVertices(b.pointVertices, ...extraPoints) : b.pointVertices) : emptyVertices);
    const rows = openingRows().filter(row => !review.hiddenOpenings.has(row.id));
    const original = rows.filter(row => row.enabled !== false && row.status === 'existing');
    const glass = rows.filter(row => solidGlazing(row) && !(row.enabled && row.force));
    const suspected = rows.filter(row => row.status !== 'existing' && !glass.includes(row) &&
        (row.enabled !== false || !b.updates.has(row.id)));
    const glassParts = visible.filter(box => box.kind === 'window');
    const selectedGlazing = glass.some(row => row.id === b.selected?.id);
    const selected = selectedGlazing ? glassParts.filter(box => [0, 2, 4].every(k =>
        Math.min(box.xb[k + 1], b.selected.xb[k + 1]) > Math.max(box.xb[k], b.selected.xb[k]))) :
        b.selected && !review.hiddenOpenings.has(b.selected.id) ? [b.selected] : [];
    const fill = b.mode === 'fill' ? (b.data.fills || []) : [];
    const modelEdges = b.mode === 'overlay' ? coloredEdges(visible.filter(box => !wallCeilingKinds.has(box.kind)), [.24,.88,.79]) : emptyVertices;
    const marks = b.mode === 'fill' || b.mode === 'cloud' ? emptyVertices :
        combineVertices(coloredEdges(original, [.34,.71,1]), coloredEdges(suspected, [1,.64,.15]),
            coloredEdges(glassParts, [.76,.86,.94]), coloredEdges(selected, selectedGlazing ? [.90,.96,1] : [1,.92,.25]));
    const showBlocks = !repairing && (b.mode === 'model' || b.mode === 'overlay');
    const pendingBlocks = showBlocks && review.regeneratedKey !== geometryKey() ? [...b.blocks.values()].filter(row => !row.delete && !review.hidden.has(row.group_id || row.id)) : [];
    const activeBlock = b.selectedBlock && !b.selectedBlock.delete && showBlocks ? [b.stretchedBlock || b.selectedBlock] : [];
    renderer.upload(5, combineVertices(modelEdges, marks, coloredEdges(pendingBlocks, [.89,.53,1]), coloredEdges(activeBlock, [1,.85,1])));
    renderer.upload(6, fillTriangles(fill, b.mode === 'fill' ? b.data.fill_mesh : null), .55);
    const trialNote = trial && (b.mode === 'overlay' || b.mode === 'cloud') ?
        formatAppText('黄线为试放椅凳，等待确认') + (trial.points ? ' · 黄点为原始证据' : '') : '';
    const candidateNote = seatCandidate && (b.mode === 'overlay' || b.mode === 'cloud') ?
        formatAppText`黄框标出候选范围，黄色为原始证据点${b.mode === 'overlay' ? formatAppText('，青线为当前模型') : ''}。` : '';
    const photoNote = photo && present ? `橙色实测点 · ${photo.label} · ${photo.pointCount} 个关联点` : '';
    showCanvasNote(trialNote || candidateNote || (b.obstTrial && '黄框为待复核的 OBST') || photoNote || ({cloud:b.pointVertices.length ? `原点云 · ${(b.pointVertices.length / 6).toLocaleString()} 个预览采样点` : '本次没有可显示的已对齐点云', overlay:'原点云＋模型 · 浅灰线表示实体', model:'蓝线表示开口 · 浅灰线表示实体',
        fill:`原点云＋橙色标记 · ${b.data.fill_regions?.length ?? fill.length} 片 · ${b.data.fill_mode === 'completed_slabs' ? '本次补全的地面与顶棚' : '缺少实测点的推定地面'}`})[b.mode]);
}

function benchAddedGroups() {
    const result = new Map();
    for (const edit of review.bench.blocks.values()) {
        if (edit.delete || !edit.id.startsWith('user_obst_')) continue;
        const id = edit.group_id || edit.id;
        if (review.groups.has(id) || result.has(id)) continue;
        const kind = edit.group_kind || edit.kind;
        result.set(id, {id, kind, name:`新增${review.classes[kind] || kind} · ${id.split('_').at(-1)}`});
    }
    return [...result.values()];
}

function benchDraftBoxes(current, regenerated) {
    const edits = review.bench.blocks;
    if (regenerated || !edits.size) return current.map(box => box.reviewBlockId && !box.groupId ? {...box, groupId:box.reviewBlockId} : box);
    const colors = new Map(boxes.map(box => [box.kind,box.rgb]));
    const edited = current.flatMap(box => {
        const row = edits.get(box.id);
        if (!row) return [box];
        if (row.delete) return [];
        return [{...box, xb:row.xb, kind:row.kind, rgb:colors.get(row.kind) || box.rgb,
            groupId:('group_id' in row) ? row.group_id : box.groupId}];
    });
    for (const row of edits.values()) {
        if (!row.delete && row.id.startsWith('user_obst_')) edited.push({...row, groupId:row.group_id || row.id,
            rgb:colors.get(row.kind) || [148,128,103]});
    }
    return edited;
}

function clearStaleBlockSelection(id) {
    const b = review.bench;
    if (b.selectedBlock && id !== (b.selectedBlock.group_id || b.selectedBlock.id)) focusBlock(null);
}

function allBlocks() {
    const b = review.bench;
    const rows = new Map((b.data.blocks || []).map(row => [row.id, row]));
    for (const block of b.blocks.values()) rows.set(block.id,{...rows.get(block.id),...block});
    return [...rows.values()];
}

function selectedObjectBlocks() {
    return allBlocks().filter(row => (row.group_id || row.id) === review.selectedId);
}

function initializeBlocks() {
    const clean = ['X 下界', 'X 上界', 'Y 下界', 'Y 上界', 'Z 下界', 'Z 上界'];
    benchOptions(get('blockFace'), clean.map((title, index) => [index,title]), 5);
    get('blockBounds').replaceChildren(...clean.map((title,i) => {
        const label = document.createElement('label');
        const input = document.createElement('input'); input.type = 'number'; input.step = 'any'; input.id = `blockXB${i}`;
        label.append(formatAppText`${title}（m）`,input); return label;
    }));
    get('blockSelect').onchange = () => focusBlock(selectedObjectBlocks().find(row => row.id === get('blockSelect').value));
    get('blockApply').onclick = () => updateBlock(false);
    get('blockRemove').onclick = () => updateBlock(true);
    get('blockUndo').onclick = () => {
        const b = review.bench;
        if (!b.selectedBlock) return;
        discardPendingBlock(b.selectedBlock.id);
    };
    refreshBlocks();
}

function refreshBlocks() {
    const b = review.bench;
    const found = selectedObjectBlocks();
    get('benchBlockPanel').hidden = !found.length;
    benchOptions(get('blockSelect'), [['','请选择'], ...found.map(row => [row.id,
        `${row.id} · ${review.classes[row.kind] || row.kind}${row.delete ? ' · 拟删除' : b.blocks.has(row.id) ? ' · 待更新' : ''}`])],
        b.selectedBlock?.id || '');
}

function focusBlock(row) {
    const b = review.bench;
    b.selectedBlock = row || null;
    get('blockEditor').hidden = !row;
    if (row) {
        if (row.group_id) review.hidden.delete(row.group_id);
        benchOptions(get('blockKind'), Object.entries(review.classes), row.kind);
        if (!get('blockKind').value || !(row.kind in review.classes)) get('blockKind').add(new Option(row.kind, row.kind, true, true));
        for (const [i,value] of row.xb.entries()) get(`blockXB${i}`).value = Number(value.toFixed(5));
        get('blockRemove').disabled = Boolean(row.delete);
    }
    refreshBlocks(); filter();
}

function discardPendingBlock(id) {
    if (!active || busy) return;
    const b = review.bench;
    if (b.blocks.has(id)) rememberReviewEdit('恢复或移除暂存物块');
    b.blocks.delete(id);
    const original = allBlocks().find(row => row.id === id);
    if (!original && !review.groups.has(review.selectedId) && !review.chairs.has(review.selectedId) &&
        !benchAddedGroups().some(group => group.id === review.selectedId)) review.selectedId = null;
    focusBlock(original);
    renderReviewList(); renderReviewDetails();
}

function beginBlockStretch() {
    const b = review.bench;
    if (!active || busy || get('benchBlockPanel').hidden || !get('benchBlockPanel').open ||
        !b.selectedBlock || b.selectedBlock.delete ||
        (b.mode !== 'model' && b.mode !== 'overlay')) return null;
    const face = Number(get('blockFace').value);
    const xb = Array.from({length:6}, (_,i) => get(`blockXB${i}`).valueAsNumber);
    return xb.every(Number.isFinite) ? {face, xb} : null;
}

function stretchBlock(handle, delta) {
    const {face, xb} = handle;
    const next = xb.slice();
    next[face] = face % 2 ? Math.max(xb[face-1] + .005, xb[face] + delta) : Math.min(xb[face+1] - .005, xb[face] + delta);
    get(`blockXB${face}`).value = Number(next[face].toFixed(5));
    review.bench.stretchedBlock = {...review.bench.selectedBlock, xb:next};
    filter();
}

function endBlockStretch(handle, commit) {
    const b = review.bench;
    if (!b.stretchedBlock) return;
    b.stretchedBlock = null;
    if (commit) updateBlock(false);
    else {get(`blockXB${handle.face}`).value = handle.xb[handle.face]; filter();}
}

function updateBlock(remove) {
    if (!active || busy) return;
    const b = review.bench;
    const original = b.selectedBlock;
    if (!original) return;
    try {
        if (remove && !b.data.blocks?.some(row => row.id === original.id)) {
            discardPendingBlock(original.id); return;
        }
        const xb = remove ? original.xb : Array.from({length:6}, (_,i) => benchNumber(`blockXB${i}`, '块坐标'));
        if ([0,2,4].some(i => xb[i] >= xb[i+1])) throw Error(formatAppText('每个方向的上界须大于下界。'));
        const row = {id:original.id,kind:get('blockKind').value,xb};
        if ('group_id' in original) row.group_id = original.group_id;
        if (original.group_kind) row.group_kind = original.group_kind;
        if (remove) row.delete = true;
        if (JSON.stringify(b.blocks.get(row.id)) === JSON.stringify(row)) return;
        rememberReviewEdit(remove ? '移除物块' : '修改物块');
        b.blocks.set(row.id,row);
        focusBlock(row);
        renderReviewList(); renderReviewDetails();
        status.textContent = formatAppText('几何块修改已加入本轮，提交后检查网格化的结果。');
    } catch (error) { status.textContent = error.message; }
}

const caseBoundaryFaces = [
    ['XMIN','X−'], ['XMAX','X+'], ['YMIN','Y−'], ['YMAX','Y+'], ['ZMIN','Z−'], ['ZMAX','Z+']
];
const caseBoundaryModes = [
    ['default','默认壁面'], ['open','OPEN'], ['velocity','法向速度'], ['mass_flow','质量流量']
];
const caseBoundaryUnits = {velocity:'速度（m/s）', mass_flow:'整面流量（kg/s）'};
const caseMeshPalette = [[.98,.73,.30], [.37,.79,.96], [.78,.71,.99], [.4,.94,.69]];

function initializeCaseBoundaries(boundaries) {
    const rows = caseBoundaryFaces.map(([face, name], index) => {
        const settings = boundaries[face] || {};
        const row = document.createElement('div');
        row.className = 'bench-fields case-boundary-row';
        row.innerHTML = `
  <label>${name} 边界<select id="caseBoundary${face}Mode"></select></label>
  <label id="caseBoundary${face}Measurement"><span></span>
    <input id="caseBoundary${face}Value" type="number" step="any">
  </label>
  <button id="caseBoundary${face}Focus" type="button" aria-label="定位 ${name} 边界" aria-pressed="false">定位</button>`;
        formatAppMarkup(row);
        const select = row.querySelector('select');
        const label = row.querySelector('label:nth-child(2)');
        const input = row.querySelector('input');
        benchOptions(select, caseBoundaryModes, settings.mode || 'default');
        input.value = settings.value ?? 1;
        const syncValue = () => {
            const unit = caseBoundaryUnits[select.value];
            label.hidden = !unit;
            label.querySelector('span').textContent = formatAppText(unit || '');
        };
        select.onchange = syncValue;
        syncValue();
        const focus = row.querySelector('button');
        focus.title = `${face} · ${face[0]} = ${Number(scenario.domain[index].toFixed(5))} m`;
        focus.onclick = () => {
            scenario.boundarySelection = scenario.boundarySelection === face ? null : face;
            for (const [key] of caseBoundaryFaces) {
                get(`caseBoundary${key}Focus`).setAttribute('aria-pressed', String(scenario.boundarySelection === key));
            }
            filter();
        };
        return row;
    });
    get('caseBoundaryRows').replaceChildren(...rows);
}

function caseBoundarySettings() {
    return Object.fromEntries(caseBoundaryFaces.map(([face, name]) => {
        const mode = get(`caseBoundary${face}Mode`).value;
        const value = caseBoundaryUnits[mode] ? benchNumber(`caseBoundary${face}Value`, name + ' 边界数值') : null;
        return [face, value === null ? {mode} : {mode, value}];
    }));
}

function windArrowVertices(domain, speed, direction) {
    if (!Array.isArray(domain) || domain.length !== 6 || !domain.every(Number.isFinite)
        || !Number.isFinite(speed) || speed <= 0 || !Number.isFinite(direction)) return new Float32Array();

    const sizes = [0,2,4].map(start => domain[start+1] - domain[start]);
    if (sizes.some(size => size <= 0)) return new Float32Array();
    const angle = (direction % 360) * Math.PI / 180;
    const flow = [-Math.sin(angle), -Math.cos(angle), 0];
    const sideways = [-flow[1], flow[0], 0];
    const extent = Math.max(sizes[0], sizes[1]);
    const length = extent * .08;
    if (!Number.isFinite(length) || length > 1e36) return new Float32Array();
    const color = [1,.38,.30];
    const data = [];
    const triangle = (a, b, c) => data.push(...a, ...color, ...b, ...color, ...c, ...color);
    const offsetPoint = (point, axis, distance) => point.map((value, i) => value + axis[i]*distance);

    for (const axis of [0,1]) {
        if (Math.abs(flow[axis]) < 1e-7) continue;
        const tangent = 1-axis;
        const outward = flow[axis] > 0 ? -1 : 1;
        const wall = domain[2*axis + (outward > 0 ? 1 : 0)];
        // Leave room for the sideways arrowhead even at a grazing angle.
        const rim = extent*.017 + length*.14*Math.abs(sideways[axis]);
        for (const height of [.28,.68]) {
            for (const offset of [.18,.50,.82]) {
                const tip = [0,0,domain[4] + height*sizes[2]];
                tip[axis] = wall + outward*rim;
                tip[tangent] = domain[2*tangent] + offset*sizes[tangent];
                const tail = offsetPoint(tip, flow, -length);
                const neck = offsetPoint(tip, flow, -length*.30);
                const shaftWidth = Math.min(length*.035, extent*.024);
                for (const wing of [sideways,[0,0,1]]) {
                    const left = offsetPoint(tail, wing, -shaftWidth);
                    const right = offsetPoint(tail, wing, shaftWidth);
                    const neckLeft = offsetPoint(neck, wing, -shaftWidth);
                    const neckRight = offsetPoint(neck, wing, shaftWidth);
                    triangle(left, right, neckRight);
                    triangle(left, neckRight, neckLeft);
                    triangle(tip, offsetPoint(neck, wing, -length*.14), offsetPoint(neck, wing, length*.14));
                }
            }
        }
    }
    return new Float32Array(data);
}

function syncCaseWindControls() {
    const enabled = get('caseWindEnabled').checked;
    for (const id of ['caseWindSpeed', 'caseWindDirection', 'caseWindPreview']) get(id).disabled = !enabled;
    get('caseWindWarning').hidden = true;
    paintCaseWind();
    render();
}

function paintCaseWind() {
    const draw = scenario.windEditable && get('caseWindEnabled').checked && get('caseWindPreview').checked;
    const speed = get('caseWindSpeed').valueAsNumber;
    const direction = get('caseWindDirection').valueAsNumber;
    const vertices = draw && direction >= 0 && direction <= 360
        ? windArrowVertices(scenario.domain, speed, direction) : new Float32Array();
    scenario.windRadius = 0;
    for (let i = 0; i < vertices.length; i += 6) {
        const distance = Math.hypot(vertices[i] - center[0], vertices[i+1] - center[1], vertices[i+2] - center[2]);
        scenario.windRadius = Math.max(scenario.windRadius, distance * 1.05);
    }
    renderer.upload(11, vertices);
}

function caseWindSettings() {
    if (!scenario.windEditable) return null;
    const enabled = get('caseWindEnabled').checked;
    const speed = get('caseWindSpeed').valueAsNumber;
    const direction = get('caseWindDirection').valueAsNumber;
    const hasSpeed = Number.isFinite(speed) && speed >= 0;
    const hasDirection = Number.isFinite(direction) && direction >= 0 && direction <= 360;
    if (enabled && !(hasSpeed && speed > 0)) throw Error(formatAppText('背景风速必须大于 0 m/s。'));
    if (enabled && !hasDirection) throw Error(formatAppText('来风方向必须在 0° 到 360° 之间。'));
    return {enabled, speed:hasSpeed ? speed : 0, direction:hasDirection ? direction : 270};
}

function caseMeshSettings() {
    return {mesh_count:benchNumber('caseMeshCount','网格块数'), direction:get('caseDirection').value,
            refinement:benchNumber('caseRefine','网格细化倍数')};
}

function markCaseMeshDirty() {
    scenario.meshDirty = true;
    get('caseMeshSave').disabled = true;
    get('caseMeshSummary').textContent = formatAppText('网格参数已变更。刷新预览后可保存当前网格。');
    if (scenario.burnerPreview) invalidateCaseBurners();
}

function updateCaseMeshPreview(result, settings) {
    const meshes = result.meshes || [];
    scenario.meshPreview = meshes;
    if (scenario.meshSelection >= meshes.length) scenario.meshSelection = -1;
    const meshFields = ['mesh_count','direction','refinement'];
    let current;
    try { current = caseMeshSettings(); } catch (_) { current = {}; }
    scenario.meshDirty = meshFields.some(key => current[key] !== settings[key]) ||
        (settings.pyrolysis !== undefined && settings.pyrolysis !== casePyrolysisEnabled());
    const parallel = result.mpi_processes ? ` · ${result.mpi_processes} 进程 × ${result.omp_threads_per_process} 线程` : '';
    get('caseMeshSummary').textContent = scenario.meshDirty ? formatAppText('网格参数已变更，请重新刷新。') :
        `${meshes.length} 个网格块 · ${Number(result.total_cells || 0).toLocaleString()} 个计算单元${parallel}`;
    get('caseMeshSave').disabled = scenario.meshDirty || !meshes.length;
    const list = get('caseMeshList');
    list.replaceChildren(...meshes.map((mesh, i) => {
        const row = benchButton(`网格 ${i+1} · IJK ${mesh.ijk.join(' × ')} · MPI ${mesh.mpi_process ?? i}`, () => {
            scenario.meshSelection = scenario.meshSelection === i ? -1 : i;
            for (const [j, button] of [...list.children].entries()) {
                button.setAttribute('aria-pressed', String(j === scenario.meshSelection));
            }
            filter();
        }, scenario.meshSelection === i);
        row.title = `XB = ${mesh.xb.map(x => Number(x.toFixed(5))).join(', ')} m`;
        return row;
    }));
}

async function refreshCaseMesh() {
    if (busy || !active) return;
    busy = true;
    get('caseMeshRefresh').disabled = true;
    get('caseMeshSave').disabled = true;
    get('confirm').disabled = true;
    get('caseNewVariant').disabled = true;
    try {
        const mesh = caseMeshSettings();
        const settings = {...mesh,t_begin:0,t_end:1,slices:[],burner:null,burners:[],
            wall_mode:get('caseWall').value,pyrolysis:casePyrolysisEnabled(),
            thermal_category_overrides:structuredClone(scenario.thermalCategoryOverrides),
            thermal_overrides:structuredClone(scenario.thermalOverrides)};
        updateCaseMeshPreview(await post('case-preview', settings), settings);
        status.textContent = formatAppText('网格预览已更新。');
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
        get('caseMeshRefresh').disabled = false;
        get('caseMeshSave').disabled = scenario.meshDirty || !scenario.meshPreview?.length;
        get('confirm').disabled = false;
        get('caseNewVariant').disabled = false;
        filter();
    }
}

function saveCaseMesh() {
    if (scenario.meshDirty || !scenario.meshPreview?.length || busy) return;
    const toggle = get('showCaseMeshes');
    const wasVisible = toggle.checked;
    toggle.checked = true;
    filter();
    canvas.toBlob(blob => {
        if (!blob) {
            status.textContent = formatAppText('无法保存网格图。');
            return;
        }
        const link = document.createElement('a');
        const url = URL.createObjectURL(blob);
        link.href = url;
        link.download = `网格预览-${scenario.meshPreview.length}块.png`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
    toggle.checked = wasVisible;
    if (!wasVisible) filter();
}

function caseMeshEdges() {
    const meshes = scenario.meshPreview || [];
    const selected = scenario.meshSelection;
    const visible = get('showCaseMeshes').checked ? meshes.map((mesh, i) =>
        coloredEdges([mesh], selected < 0 ? caseMeshPalette[i % caseMeshPalette.length] :
            i === selected ? [1,.86,.23] : [.35,.48,.53])) : [];
    if (scenario.boundarySelection) {
        const faceIndex = caseBoundaryFaces.findIndex(([key]) => key === scenario.boundarySelection);
        const xb = scenario.domain.slice();
        xb[faceIndex ^ 1] = xb[faceIndex];
        visible.push(coloredEdges([{xb}], [.49,.93,1]));
    }
    return combineVertices(...visible);
}

const caseThermalNumber = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 6});
const casePyrolysisMaterials = new Set(['PINE', 'PU_FOAM']);
const thermalModeForModel = {ht3d:'solid', surface1d:'thin', unmodeled:'unknown'};
const thermalModeNames = {
    solid: formatAppText('三维实体导热（HT3D）'),
    thin: formatAppText('一维材料层导热（1D）'),
    unknown: '关闭固体导热'
};
const caseLegacyShell = new Set(['wall', 'floor', 'ceiling', 'door', 'window', 'column', 'beam', 'panel']);
const caseWallConditionNames = {default:'FDS 默认', temperature:'固定温度', heat_flux:'固定净热流', adiabatic:'绝热'};
const caseDefaultWallCondition = category => get('caseWall').value === 'adiabatic' && caseLegacyShell.has(category)
    ? 'adiabatic' : 'default';
const caseMaterialFields = [
    ['density', 'caseMaterialDensity', '密度', 'kg/m³', 'DENSITY'],
    ['specific_heat', 'caseMaterialHeat', '比热容', 'kJ/(kg·K)', 'SPECIFIC_HEAT'],
    ['conductivity', 'caseMaterialConductivity', '热导率', 'W/(m·K)', 'CONDUCTIVITY'],
    ['emissivity', 'caseMaterialEmissivity', '表面发射率', '', 'EMISSIVITY']
];
const casePyroParameterFields = [
    ['A', '频率因子', '', 'arrhenius', 0],
    ['E', '活化能', 'J/mol', 'arrhenius', 0],
    ['N_S', '反应级数', '', 'arrhenius', 0],
    ['REFERENCE_TEMPERATURE', '失重速率峰值温度', '°C', 'reference_temperature', -273.15],
    ['HEATING_RATE', '试验升温速率', 'K/min', 'reference_temperature', 0],
    ['PYROLYSIS_RANGE', '热解温度范围', 'K', 'reference_temperature', 0],
    ['HEAT_OF_REACTION', '反应热', 'kJ/kg', null, -Infinity],
    ['HEAT_OF_COMBUSTION', '燃料燃烧热', 'kJ/kg', null, 0]
];
const thermalCategoryNames = {floor:'地面',wall:'墙面',ceiling:'天花板',column:'柱',beam:'梁',door:'门',window:'窗',
    chair:'椅子座面与靠背',chair_leg:'椅腿',table:'桌面',table_support:'桌腿与支架',cabinet:'柜体',
    electrical_cabinet:'配电柜',sofa:'沙发',computer:'电脑',other:'其他物块'};

function caseThermalValue(value) {
    return Number.isFinite(value) ? caseThermalNumber.format(value) : '—';
}

function casePyrolysisEnabled() {
    const rows = caseThermalRows();
    if (rows.length) return rows.some(row => caseEffectiveThermalSetting(row)?.pyrolysis === true);
    return [...Object.values(scenario.thermalCategoryOverrides), ...Object.values(scenario.thermalOverrides)]
        .some(setting => setting.pyrolysis === true);
}

function caseThermalRows() {
    return scenario.thermalPlan?.assignments || [];
}

function caseThermalCategory(row) {
    return row.category_id || row.kind || 'other';
}

function caseThermalCategories() {
    if (Array.isArray(scenario.thermalPlan?.categories)) return scenario.thermalPlan.categories;
    const categories = new Map();
    for (const row of caseThermalRows()) {
        const id = caseThermalCategory(row);
        if (!categories.has(id)) categories.set(id, {id, label:row.category_label || thermalCategoryNames[id] || id, obst_ids:[]});
        categories.get(id).obst_ids.push(row.id);
    }
    return [...categories.values()];
}

function caseEffectiveThermalSetting(row) {
    return scenario.thermalOverrides[row.id] || scenario.thermalCategoryOverrides[caseThermalCategory(row)];
}

function caseThermalTarget() {
    const group = caseThermalCategories().find(category => category.id === get('caseThermalCategory').value);
    const each = get('caseThermalScope').value === 'individual';
    const byId = new Map(caseThermalRows().map(row => [row.id, row]));
    const members = (group?.obst_ids || []).map(id => byId.get(id)).filter(Boolean);
    const selected = each ? members.find(row => row.id === get('caseThermalObject').value) : null;
    const labels = new Map(members.map((row, i) => [row.id, `${group.label} ${i + 1}`]));
    const map = each ? scenario.thermalOverrides : scenario.thermalCategoryOverrides;
    const id = each ? selected?.id : group?.id;
    return {group, each, id, map, selected, members, labels, override:map[id],
            affected: each ? (selected ? [selected] : []) : members.filter(row => !scenario.thermalOverrides[row.id]),
            title: each ? labels.get(id) : group?.label};
}

function casePyrolysisSelected() {
    return get('caseObjectPyrolysis').value === 'yes';
}

function caseBurnAwayBlocker(checkThickness = true) {
    const {affected} = caseThermalTarget();
    if (!affected.length) return formatAppText('请选择要设置的物块。');
    if (get('caseConstruction').value !== 'thin') return formatAppText('FDS 的 HT3D 不支持 BURN_AWAY，请选一维导热。');
    if (!casePyrolysisSelected()) return formatAppText('请先开启热解。');
    if (!casePyrolysisReference(get('caseThermalMaterial').value)) return formatAppText('请选择有热解预设的材料。');
    if (affected.some(row => !(row.geometry_volume_m3 > 0))) {
        return formatAppText('所选范围含无体积薄片，请改用单件选中有体积的物块。');
    }
    if (checkThickness && !(get('caseThermalThickness').valueAsNumber > 0)) return formatAppText('请填写大于 0 的材料层厚度。');
    return '';
}

function commonThermalValue(rows, project) {
    const items = new Set(rows.map(project));
    return items.size === 1 ? items.values().next().value : undefined;
}

function setCaseMaterialChoices(selected) {
    const choices = scenario.thermalPlan?.material_choices || [];
    const allowed = casePyrolysisSelected()
        ? choices.filter(choice => casePyrolysisMaterials.has(choice.pyrolysis_reference || choice.id)) : choices;
    benchOptions(get('caseThermalMaterial'), [['', '请选择材质'], ...allowed.map(choice => [choice.id, choice.name])], selected);
}

function caseMaterialChoice(material) {
    return scenario.thermalPlan?.material_choices?.find(choice => choice.id === material);
}

function selectedCaseMaterial() {
    return caseMaterialChoice(get('caseThermalMaterial').value);
}

function casePyrolysisReference(id) {
    if (casePyrolysisMaterials.has(id)) return id;
    return caseMaterialChoice(id)?.pyrolysis_reference;
}

function setCaseMaterialProperties(values = {}) {
    for (const [key, id] of caseMaterialFields) {
        get(id).value = Number.isFinite(values[key]) ? values[key] : '';
    }
}

function seedCaseMaterialProperties() {
    const choice = selectedCaseMaterial();
    setCaseMaterialProperties(casePyrolysisSelected() ? choice?.kinetic_properties || choice?.properties : choice?.properties);
}

function casePyroParameterId(key) {
    return `casePyro_${key}`;
}

function casePyrolysisDraftFields() {
    return ['casePyroSource', ...casePyroParameterFields.map(([key]) => casePyroParameterId(key))];
}

function seedCasePyroEditor(overrides) {
    const values = {...selectedCaseMaterial()?.pyrolysis_parameters, ...overrides};
    get('casePyroSource').value = overrides && Object.keys(overrides).length ? 'manual' : 'preset';
    for (const [key] of casePyroParameterFields) {
        get(casePyroParameterId(key)).value = Number.isFinite(values[key]) ? values[key] : '';
    }
}

function casePyroEditorMarkup() {
    const fields = casePyroParameterFields.map(([key,label,unit,, minimum]) =>
        caseThermalFieldMarkup([key, casePyroParameterId(key), label, unit, key, minimum])).join('');
    return `<details id="casePyroEditor" class="bench-input-panel" hidden>
      <summary>热解设置</summary>
      <p id="casePyroMethod" class="muted"></p>
      <div class="bench-fields">
        <label class="wide">热解参数来源<select id="casePyroSource"><option value="preset">预设</option><option value="manual">手动设置</option></select></label>
        ${fields}
      </div>
      <p id="casePyroProducts" class="muted"></p>
      <a id="casePyroReference" target="_blank" rel="noopener noreferrer" hidden>查看参考资料</a>
      <div class="actions"><button id="caseResetPyroParameters" type="button">恢复热解预设</button></div>
      <small class="muted">修改后，点击本节下方的「应用」保存到所选范围。</small>
    </details>`;
}

function syncCasePyroEditor(conductive, editable) {
    const material = selectedCaseMaterial();
    const method = material?.pyrolysis_method;
    const visible = conductive && casePyrolysisSelected() && Boolean(method);
    get('casePyroEditor').hidden = !visible;
    get('casePyroSource').disabled = !visible || !editable;
    const manual = get('casePyroSource').value === 'manual';
    get('caseResetPyroParameters').disabled = !editable || !manual;
    for (const [key,,, fieldMethod] of casePyroParameterFields) {
        const field = get(casePyroParameterId(key));
        const applicable = !fieldMethod || method === fieldMethod;
        field.closest('label').hidden = !applicable;
        field.readOnly = !manual;
        field.disabled = !visible || !editable || !applicable;
    }
    if (!visible) return;
    get('casePyroMethod').textContent = method === 'arrhenius'
        ? formatAppText('动力学模型采用阿伦尼乌斯方程，频率因子的单位随反应式和级数而变。')
        : formatAppText('FDS 用试验数据推算动力学参数，反应级数固定为 1。峰值温度指失重最快时的温度，与点火温度是不同的量。');
    const products = material.pyrolysis_products;
    get('casePyroProducts').textContent = products
        ? formatAppText`单步热解产物按质量计，等效燃料 ${products.fuel} ${caseThermalValue(100 * products.gas_yield)}%，固体残留 ${caseThermalValue(100 * products.residue_yield)}%。`
        : '';
    const reference = get('casePyroReference');
    const url = material.pyrolysis_source_urls?.find(source => typeof source === 'string' && /^https:\/\//i.test(source));
    reference.hidden = !url;
    if (url) reference.href = url;
}

function caseManualPyrolysisParameters() {
    const method = selectedCaseMaterial()?.pyrolysis_method;
    const values = {};
    for (const [key,label,,fieldMethod,min] of casePyroParameterFields) {
        if (fieldMethod && method !== fieldMethod) continue;
        const value = benchNumber(casePyroParameterId(key), label);
        if (value <= min) throw Error(formatAppText`${label}须大于 ${min}。`);
        values[key] = value;
    }
    return values;
}

function caseManualMaterialProperties(allowKineticCurves = true) {
    const values = {};
    for (const [key, id, label] of caseMaterialFields) {
        const field = get(id);
        if (allowKineticCurves && !field.value && selectedCaseMaterial()?.kinetic_curves?.[key] && casePyrolysisSelected() && !field.validity.badInput) continue;
        const value = benchNumber(id, label);
        if (key === 'emissivity' && (value <= 0 || value > 1)) throw Error(formatAppText('表面发射率须大于 0 且不大于 1。'));
        if (value <= 0) throw Error(formatAppText`${label}须大于 0。`);
        values[key] = value;
    }
    return values;
}

function showCaseMaterialForm(visible) {
    get('caseMaterialForm').hidden = !visible;
    get('caseAddMaterial').setAttribute('aria-expanded', String(visible));
    const name = get('caseMaterialName');
    if (visible) name.focus();
    else name.value = '';
}

async function saveCaseMaterial() {
    if (busy || !active) return;
    const target = caseThermalTarget().id;
    const save = get('caseSaveMaterial');
    workbenchBusy(true);
    save.disabled = true;
    try {
        const name = get('caseMaterialName').value.trim();
        if (!name) throw Error(formatAppText('请填写新材料名称。'));
        const body = {name, properties:caseManualMaterialProperties(false),
            default_thickness_m:selectedCaseMaterial()?.default_thickness_m ?? null};
        const thickness = get('caseThermalThickness');
        if (get('caseConstruction').value === 'thin') {
            if (thickness.validity.badInput || (thickness.value && !(thickness.valueAsNumber > 0))) {
                throw Error(formatAppText('材料层厚度须大于 0，可留空。'));
            }
            body.default_thickness_m = thickness.value ? thickness.valueAsNumber / 1000 : null;
        }
        if (casePyrolysisSelected()) {
            const reference = casePyrolysisReference(get('caseThermalMaterial').value);
            if (!reference) throw Error(formatAppText('请为新材料选择一个热解预设。'));
            body.pyrolysis_reference = reference;
            body.pyrolysis_parameters = caseManualPyrolysisParameters();
        }
        const {material} = await post('case-material-save', body);
        const choices = scenario.thermalPlan.material_choices.filter(choice => choice.id !== material.id);
        scenario.thermalPlan.material_choices = [...choices, material];
        if (caseThermalTarget().id === target) {
            setCaseMaterialChoices(material.id);
            get('caseMaterialSource').value = 'preset';
            seedCaseMaterialProperties();
            seedCasePyroEditor();
            showCaseMaterialForm(false);
            updateCaseThermalDraft();
        } else setCaseMaterialChoices(get('caseThermalMaterial').value);
        status.textContent = formatAppText`已保存材料「${material.name}」。可在材料列表中选用，点击「应用」后用于模型。`;
    } catch (error) { status.textContent = error.message; }
    finally { workbenchBusy(false); save.disabled = false; }
}

function caseThermalFieldMarkup([, id, label, unit, keyword, minimum = 0]) {
    const caption = unit ? label + '（' + unit + '）' : label;
    return `<label>${caption}<small class="muted">${keyword}</small>
      <input id="${id}" type="number" step="any" ${Number.isFinite(minimum) ? `min="${minimum}"` : ''} readonly class="case-material-value"></label>`;
}

function renderCaseMaterialTable(rows) {
    const names = new Map((scenario.thermalPlan?.material_choices || []).map(choice => [choice.id, choice.name]));
    const groups = new Map();
    for (const row of rows) {
        const properties = row.thermal_properties || {};
        const material = row.material_name || names.get(row.reference_material_id || row.material) || row.material || '—';
        const mode = thermalModeNames[thermalModeForModel[row.heat_model]] || thermalModeNames.unknown;
        const fields = caseMaterialFields.map(([key,,, unit]) =>
            Number.isFinite(properties[key]) ? [caseThermalValue(properties[key]), unit].filter(Boolean).join(' ') :
                row.kinetic_curves?.[key] ? '随温度变化' : '—');
        const thickness = Number.isFinite(row.thermal_thickness_m) ? caseThermalValue(row.thermal_thickness_m * 1000) : '—';
        const line = [material, mode, thickness, ...fields];
        const identity = JSON.stringify(line);
        const existing = groups.get(identity);
        if (existing) existing.count++;
        else groups.set(identity, {line,count:1});
    }
    get('caseMaterialPreviewRows').replaceChildren(...[...groups.values()].map(({line,count}) => {
        const [material, mode, thickness, ...fields] = line;
        const row = document.createElement('tr');
        const size = document.createElement('td');
        size.textContent = String(count);
        const setup = document.createElement('td');
        setup.append(mode);
        if (thickness !== '—') setup.append(document.createElement('br'), `材料层厚度 ${thickness} mm`);
        const physical = document.createElement('td');
        if (material !== '—') physical.append(material);
        for (const [index, [,, label]] of caseMaterialFields.entries()) {
            if (fields[index] === '—') continue;
            const field = document.createElement('div');
            field.textContent = `${label} ${fields[index]}`;
            physical.append(field);
        }
        if (!physical.hasChildNodes()) physical.textContent = '—';
        row.append(size, setup, physical);
        return row;
    }));
}

function showCaseThermalEditor(keepDraft = false) {
    const {id, override, each, affected, members, title, group} = caseThermalTarget();
    if (!keepDraft) {
        showCaseMaterialForm(false);
        const effective = override || (each && scenario.thermalCategoryOverrides[group?.id]);
        const rows = !effective && get('caseWall').value === scenario.thermalPresetWallMode
            ? affected.map(member => scenario.thermalPresetRows.get(member.id) || member) : affected;
        const mode = effective?.construction || commonThermalValue(rows, member => thermalModeForModel[member.heat_model]);
        get('caseConstruction').value = mode || '';
        get('caseWallCondition').value = effective?.wall_boundary?.mode || caseDefaultWallCondition(group?.id);
        get('caseWallConditionValue').value = effective?.wall_boundary?.value ?? '';
        get('caseObjectPyrolysis').value = effective?.pyrolysis ? 'yes' : 'no';
        get('caseObjectBurnAway').value = effective?.burn_away ? 'yes' : 'no';
        setCaseMaterialChoices(effective?.material ||
            commonThermalValue(rows, member => member.reference_material_id || member.material) || '');
        const thickness = effective?.thickness_m ?? commonThermalValue(rows, member => member.thermal_thickness_m);
        get('caseThermalThickness').value = mode === 'thin' && Number.isFinite(thickness) ? thickness * 1000 : '';
        get('caseConfirmSolid').checked = mode === 'solid' && (effective?.confirmed_solid === true ||
            (!effective && rows.length > 0 && rows.every(member => member.heat_model === 'ht3d')));
        get('caseMaterialSource').value = effective?.thermal_properties ? 'manual' : 'preset';
        seedCaseMaterialProperties();
        if (effective?.thermal_properties) {
            const reference = casePyrolysisSelected() ? selectedCaseMaterial()?.kinetic_properties : selectedCaseMaterial()?.properties;
            setCaseMaterialProperties({...reference, ...effective.thermal_properties});
        } else if (!effective) {
            const properties = {};
            for (const [key] of caseMaterialFields) {
                properties[key] = commonThermalValue(rows, member => member.thermal_properties?.[key]);
            }
            if (Object.values(properties).some(Number.isFinite)) setCaseMaterialProperties(properties);
        }
        seedCasePyroEditor(effective?.pyrolysis_parameters);
        scenario.thermalDraftDirty = false;
    }
    const selected = get('caseThermalSelected');
    selected.hidden = !id;
    if (each) {
        selected.textContent = `${title} · ${override ? '单件设置' :
            scenario.thermalCategoryOverrides[group?.id] ? '沿用类别设置' : '项目默认值'}`;
        selected.title = id;
    } else if (group) {
        const count = members.length - affected.length;
        selected.textContent = `${title} · ${members.length} 个物块${count ? ` · 保留 ${count} 个单件设置` : ''}`;
        selected.removeAttribute('title');
    }
    syncCaseThermalEditor();
    renderCaseMaterialTable(each ? affected : members);
    renderCaseThermalRows();
}

function syncCaseThermalEditor() {
    const construction = get('caseConstruction').value;
    const {id, each, affected} = caseThermalTarget();
    const available = Boolean(id);
    const editable = available && affected.length > 0;
    const conductive = construction === 'thin' || construction === 'solid';
    const manual = get('caseMaterialSource').value === 'manual';
    const wallCondition = get('caseWallCondition').value;
    const wallValue = {
        temperature:[formatAppText('壁面温度（°C）'), formatAppText('温度必须高于 −273.15 °C。')],
        heat_flux:[formatAppText('净热流密度（W/m²）'), formatAppText('正值加热周围气体，负值冷却。导出时换算成 kW/m²。')],
    }[wallCondition];
    get('caseWallConditionFields').hidden = construction !== 'unknown';
    get('caseWallCondition').disabled = !editable || construction !== 'unknown';
    get('caseWallConditionValueField').hidden = !wallValue;
    get('caseWallConditionValue').disabled = !editable || construction !== 'unknown' || !wallValue;
    get('caseWallConditionValueLabel').textContent = wallValue?.[0] || '';
    get('caseWallConditionHelp').textContent = wallValue?.[1] || (wallCondition === 'adiabatic'
        ? formatAppText('对流与辐射的净换热为零。') : formatAppText('FDS 表面温度取环境温度，仍可与气体换热。'));
    get('caseThermalObjectField').hidden = !each;
    get('caseConstruction').disabled = !editable;
    get('caseThermalMaterial').disabled = !editable || !conductive;
    get('caseMaterialEditor').hidden = !conductive;
    get('caseRadiationProperties').hidden = !conductive;
    get('caseRadiationPlacement').textContent = construction === 'solid'
        ? formatAppText('HT3D 表面的发射率写入 SURF。')
        : formatAppText('发射率写入 MATL，由 FDS 计算材料层表面的有效发射率。');
    get('caseConductionModel').hidden = !conductive;
    get('caseMaterialSource').disabled = !editable || !conductive;
    get('caseAddMaterial').disabled = !editable || !conductive;
    get('caseMaterialPreview').hidden = manual || !available;
    const selectedMaterial = selectedCaseMaterial();
    const curves = casePyrolysisSelected() && selectedMaterial?.kinetic_curves;
    const canEditProperties = editable && (selectedMaterial || !get('caseMaterialForm').hidden);
    for (const [key, fieldId] of caseMaterialFields) {
        const field = get(fieldId);
        field.readOnly = !manual;
        field.disabled = !canEditProperties;
        field.placeholder = curves?.[key] ? '随温度变化' : '—';
    }
    get('caseManualKineticHelp').hidden = !manual || !curves || !Object.keys(curves).length;
    get('caseThermalThicknessField').hidden = construction !== 'thin';
    get('caseThermalThickness').disabled = !editable || construction !== 'thin';
    get('caseConfirmSolidField').hidden = construction !== 'solid';
    get('caseConfirmSolid').disabled = !editable || construction !== 'solid';
    get('casePyrolysisFields').hidden = !conductive;
    get('caseObjectPyrolysis').disabled = !editable || !conductive;
    const burnAwayBlocker = caseBurnAwayBlocker();
    get('caseObjectBurnAway').disabled = !editable || Boolean(burnAwayBlocker);
    get('caseBurnAwayHelp').textContent = burnAwayBlocker ||
        (selectedCaseMaterial()?.pyrolysis_products?.residue_yield > 0
            ? formatAppText('固体单元耗尽后才会移除。当前热解预设会留下炭，几何可能保留。')
            : formatAppText('固体单元耗尽后移除。'));
    syncCasePyroEditor(conductive, editable);
    get('caseConfirmSolidText').textContent = each ? '确认所选材料填满该实心物块' : '确认本类适用物块均为实心且由所选材料填满';
    const apply = get('caseThermalApply');
    apply.textContent = each ? '应用到当前物块' : '应用到所选类别';
    apply.disabled = !editable || !construction || !scenario.thermalDraftDirty;
    const reset = get('caseResetThermalTarget');
    reset.hidden = !available;
    reset.textContent = each ? '恢复单件预设' : '恢复本类预设';
    const help = get('caseThermalEditHelp');
    help.textContent = !editable && available ? formatAppText('此类别的物块都已有单件设置，可切换到「单件」修改。') : '';
    help.hidden = !help.textContent;
    get('caseLegacyThermal').hidden = get('caseWall').value !== 'adiabatic';
}

function markCaseThermalDirty() {
    scenario.thermalDirty = true;
    get('caseThermalStatus').textContent = formatAppText('热学设置已修改。请刷新清单，核对后再确认导出。');
}

function updateCaseThermalDraft() {
    const burnAway = get('caseObjectBurnAway');
    if (caseBurnAwayBlocker(false)) burnAway.value = 'no';
    scenario.thermalDraftDirty = true;
    syncCaseThermalEditor();
}

function restoreCaseThermalTarget() {
    if (busy || !active) return;
    const {id, map, override, title, each, group} = caseThermalTarget();
    if (!id) return;
    const wasReactive = casePyrolysisEnabled();
    delete map[id];
    if (wasReactive !== casePyrolysisEnabled()) { syncPyrolysisFuel(); markCaseMeshDirty(); }
    showCaseThermalEditor();
    const source = each && scenario.thermalCategoryOverrides[group?.id] ? '类别设置' : '项目预设';
    const message = formatAppText`「${title}」已恢复${source}。`;
    if (override) markCaseThermalDirty();
    if (scenario.thermalDirty) refreshCase(message);
    else status.textContent = message;
}

function recordCaseThermalOverride() {
    if (busy || !active) return;
    const {id, map, title} = caseThermalTarget();
    if (!id) return;
    const wasReactive = casePyrolysisEnabled();
    const construction = get('caseConstruction').value;
    if (construction === 'unknown') {
        const mode = get('caseWallCondition').value;
        const wall_boundary = {mode};
        if (mode === 'temperature' || mode === 'heat_flux') {
            wall_boundary.value = get('caseWallConditionValue').valueAsNumber;
        }
        const setting = {construction, wall_boundary};
        try { validateCaseThermalSetting(title, setting); }
        catch (error) { status.textContent = error.message; return; }
        if (mode === 'default' && get('caseWall').value !== 'adiabatic') delete setting.wall_boundary;
        map[id] = setting;
    } else if (construction === 'thin' || construction === 'solid') {
        const material = get('caseThermalMaterial').value;
        const setting = construction === 'thin'
            ? {construction, material, thickness_m: get('caseThermalThickness').valueAsNumber / 1000}
            : {construction, material, confirmed_solid: get('caseConfirmSolid').checked};
        if (casePyrolysisSelected()) setting.pyrolysis = true;
        if (get('caseObjectBurnAway').value === 'yes') setting.burn_away = true;
        try {
            validateCaseThermalSetting(title, setting);
            if (get('caseMaterialSource').value === 'manual') setting.thermal_properties = caseManualMaterialProperties();
            if (setting.pyrolysis && get('casePyroSource').value === 'manual') setting.pyrolysis_parameters = caseManualPyrolysisParameters();
        }
        catch (error) { status.textContent = error.message; return; }
        const mode = get('caseWall');
        if (mode.value === 'basic') {
            for (const category of caseThermalCategories()) {
                scenario.thermalCategoryOverrides[category.id] ||= {construction:'unknown'};
            }
            mode.value = 'ht3d';
        } else if (mode.value === 'default' && construction === 'solid') {
            mode.value = 'ht3d';
        }
        map[id] = setting;
    } else return;
    if (wasReactive !== casePyrolysisEnabled()) { syncPyrolysisFuel(); markCaseMeshDirty(); }
    showCaseThermalEditor();
    markCaseThermalDirty();
    refreshCase(formatAppText`已更新「${title}」的热学设置。`);
}

function renderCaseThermal(plan) {
    const draftTarget = scenario.thermalDraftDirty ? caseThermalTarget().id : undefined;
    scenario.thermalPlan = plan || null;
    scenario.thermalDirty = false;
    const selector = get('caseThermalCategory');
    benchOptions(selector, caseThermalCategories().map(group => [group.id, formatAppText`${group.label}（${group.obst_ids.length}）`]), selector.value);
    selectCaseThermalCategory(draftTarget);
    const contact = plan?.contact_check;
    const panel = get('caseHT3DContact');
    panel.hidden = !contact;
    if (contact) {
        get('caseHT3DContactTitle').textContent = contact.blocking ? 'HT3D 接触检查未通过' : 'HT3D 接触检查提示';
        get('caseHT3DContactMessages').replaceChildren(...contact.messages.map(message => {
            const item = document.createElement('li');
            item.textContent = message;
            return item;
        }));
        get('caseHT3DContactHelp').textContent = contact.help || '';
        get('caseHT3DContactHelp').hidden = !contact.help;
    }
}

function selectCaseThermalCategory(draftTarget) {
    const selector = get('caseThermalObject');
    const {members, labels} = caseThermalTarget();
    benchOptions(selector, members.map(row => [row.id, labels.get(row.id)]), selector.value);
    showCaseThermalEditor(draftTarget !== undefined && caseThermalTarget().id === draftTarget);
}

function renderCaseThermalRows() {
    const table = get('caseThermalRows');
    const {members:rows, labels} = caseThermalTarget();
    const plan = scenario.thermalPlan;
    const fmt = caseThermalValue;
    const modes = {solid:0, thin:0, unknown:0};
    for (const row of rows) modes[thermalModeForModel[row.heat_model] || 'unknown'] += 1;
    const reactive = rows.filter(row => row.kinetic_material_id).length;
    const removable = rows.filter(row => row.burn_away).length;
    const summary = Object.entries(modes).filter(([, count]) => count).map(([mode, count]) => `${thermalModeNames[mode]} ${count} 个`);
    if (reactive) summary.push(`${reactive} 个启用热解`);
    if (removable) summary.push(`${removable} 个启用 BURN_AWAY`);
    get('caseThermalStatus').textContent = summary.join(' · ');
    const names = new Map((plan?.material_choices || []).map(choice => [choice.id, choice.name]));
    table.replaceChildren(...rows.map(row => {
        const mode = thermalModeForModel[row.heat_model] || 'unknown';
        const model = thermalModeNames[mode];
        const volume = Number.isFinite(row.thermal_volume_m3) ? fmt(row.thermal_volume_m3) + ' m³' : '—';
        const basis = mode === 'solid' ? ' · 实体体积 ' + volume
            : mode === 'thin' ? ' · 层厚 ' + fmt(row.thermal_thickness_m * 1000) + ' mm · 单面等效层体积 ' + volume : '';
        const behavior = row.burn_away
            ? ' · BURN_AWAY' + (row.pyrolysis_products?.residue_yield > 0 ? formatAppText('（有炭残余）') : '')
            : row.kinetic_material_id ? ' · 热解' : '';
        const wallBoundary = row.wall_boundary || {mode:caseDefaultWallCondition(row.category_id)};
        const wall = mode === 'unknown' ? ` · ${caseWallConditionNames[wallBoundary.mode]}` +
            (wallBoundary.mode === 'temperature' ? ` ${fmt(wallBoundary.value)} °C`
                : wallBoundary.mode === 'heat_flux' ? ` ${fmt(wallBoundary.value)} W/m²` : '') : '';
        const tr = document.createElement('tr');
        if (row.reason) tr.title = row.reason;
        for (const [i, value] of [labels.get(row.id), row.material_name || names.get(row.reference_material_id || row.material) || row.material || '—',
                                  fmt(row.geometry_volume_m3), model + basis + behavior + wall, fmt(row.estimated_mass_kg)].entries()) {
            const cell = document.createElement(i ? 'td' : 'th');
            if (!i) cell.scope = 'row';
            cell.style.cssText = 'text-align:left;overflow-wrap:anywhere;padding:4px;border-bottom:1px solid #dde7e8;';
            cell.textContent = value;
            tr.append(cell);
        }
        return tr;
    }));
    const warnings = get('caseThermalWarnings');
    const messages = [];
    if (rows.some(row => row.heat_model === 'unmodeled' &&
            (row.wall_boundary?.mode || caseDefaultWallCondition(row.category_id)) === 'default')) {
        messages.push('关闭固体导热并沿用 FDS 默认壁面时，表面温度取环境温度。');
    }
    if (rows.some(row => row.heat_model === 'surface1d')) messages.push('1D 质量按最大单面和层厚估算，未扣除开洞和覆盖。');
    if (rows.some(row => row.heat_model === 'ht3d')) messages.push('HT3D 质量按所选参考密度乘实体体积估算。');
    if (Number.isFinite(plan?.solid_cell_m)) {
        messages.push(`HT3D 固体网格间距（CELL_SIZE）为 ${fmt(plan.solid_cell_m)} m。`);
    }
    warnings.replaceChildren(...messages.map(message => {
        const row = document.createElement('li');
        row.textContent = formatAppText(message);
        return row;
    }));
    warnings.hidden = !warnings.childElementCount;
}

const boundaryOutputNames = {
    'WALL TEMPERATURE': '表面温度（°C）',
    'TOTAL HEAT FLUX': '净热通量（kW/m²）',
    'CONVECTIVE HEAT FLUX': '对流热通量（kW/m²）',
    'RADIATIVE HEAT FLUX': '净辐射热通量（kW/m²）',
    'INCIDENT HEAT FLUX': '入射辐射热通量（kW/m²）',
    'ADIABATIC SURFACE TEMPERATURE': '绝热表面温度 AST（°C）',
    'HEAT TRANSFER COEFFICIENT': '对流换热系数（W/(m²·K)）',
    'BURNING RATE': '表面燃料质量通量（kg/(m²·s)）'
};

function initializeBoundaryOutputs(defaults) {
    const selected = new Set(defaults.boundary_quantities || []);
    const choices = defaults.boundary_quantity_choices || [];
    get('caseBoundaryQuantities').replaceChildren(...choices.map(quantity => {
        const label = document.createElement('label');
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = quantity;
        checkbox.checked = selected.has(quantity);
        label.title = quantity;
        label.append(checkbox, formatAppText(boundaryOutputNames[quantity] || quantity));
        return label;
    }));
    const interval = get('caseBNDFInterval');
    const savedInterval = defaults.frequencies?.bndf;
    interval.value = interval.defaultValue = savedInterval > 0 ? savedInterval : '';
}

function caseBoundaryOutputs(frequencies) {
    const interval = get('caseBNDFInterval');
    if (interval.validity.badInput || (interval.value && interval.valueAsNumber <= 0)) {
        throw Error(formatAppText('BNDF 输出间隔必须大于 0 秒。'));
    }
    if (interval.value) {
        frequencies.bndf = benchNumber('caseBNDFInterval', 'BNDF 输出间隔');
    }
    return Array.from(get('caseBoundaryQuantities').querySelectorAll('input:checked'), output => output.value);
}

function describeCasePreset(preset) {
    const parts = [];
    if (Number.isFinite(preset.t_begin) && Number.isFinite(preset.t_end)) {
        parts.push(`${preset.t_begin}–${preset.t_end} s`);
    }
    if (Number.isInteger(preset.mesh_count)) parts.push(`${preset.mesh_count} 个网格块`);
    if (Number.isFinite(preset.ambient)) parts.push(`环境温度 ${preset.ambient} °C`);
    if (Array.isArray(preset.gravity)) parts.push(formatAppText`重力（${preset.gravity.join(formatAppText('， '))}）m/s²`);
    if (typeof preset.radiation === 'boolean') parts.push(preset.radiation ? '辐射开启' : '辐射关闭');
    if (preset.wind === null) parts.push('沿用原 FDS 的背景风');
    else parts.push(preset.wind?.enabled ? `背景风 ${preset.wind.speed} m/s · 来风 ${preset.wind.direction}°` : '背景风关闭');
    get('casePresetSummary').textContent = parts.join(' · ');
}

function bindCaseResets(preset, data) {
    const set = fields => {
        for (const [id, value] of Object.entries(fields)) get(id).value = value;
    };
    const bind = (id, message, restore) => {
        get(id).onclick = () => {
            if (busy || !active) return;
            restore();
            status.textContent = message;
        };
    };
    bind('caseResetFlow', '已恢复流场与时间预设。', () => {
        const [gx, gy, gz] = preset.gravity || [0, 0, -9.81];
        set({caseStart:preset.t_begin ?? 0, caseEnd:preset.t_end ?? 120, caseAmbient:preset.ambient ?? 20,
            caseGX:gx, caseGY:gy, caseGZ:gz, caseWindSpeed:preset.wind?.speed ?? 0,
            caseWindDirection:preset.wind?.direction ?? 270});
        get('caseRadiation').checked = preset.radiation !== false;
        get('caseWindEnabled').checked = preset.wind?.enabled === true;
        syncCaseWindControls();
    });
    bind('caseResetMeshes', '已恢复网格预设，正在更新预览。', () => {
        set({caseMeshCount:preset.mesh_count ?? 4, caseDirection:preset.direction || 'XY',
            caseRefine:preset.refinement ?? 1});
        markCaseMeshDirty();
        refreshCaseMesh();
    });
    bind('caseResetBoundaries', '已恢复计算域边界预设。', () => {
        scenario.boundarySelection = null;
        initializeCaseBoundaries(preset.boundaries || {});
        syncCaseWindControls();
    });
    bind('caseResetOutputs', '已恢复输出频率和边界输出预设。', () => {
        const freq = preset.frequencies || {};
        set({caseDEVC:freq.devc ?? 1, caseHRR:freq.hrr ?? 1, caseSMOKE3D:freq.smoke3d ?? 1, caseSLCF:freq.slcf ?? 1});
        initializeBoundaryOutputs(preset);
    });
    bind('caseResetSlices', '已恢复切片预设。', () => {
        scenario.slices = structuredClone(preset.slices || []);
        scenario.hiddenSlices = new WeakSet();
        selectCaseSlice(scenario.slices.length ? 0 : -1);
    });
    bind('caseResetBurners', '已恢复火源预设。', () => {
        initCaseBurners({...preset, fuels:data.defaults?.fuels}, data);
        syncPyrolysisFuel();
        invalidateCaseBurners();
    });
}

function initializeCase(data) {
    const baseline = data.defaults || {};
    scenario = {domain: data.domain, slices: structuredClone(baseline.slices || []), selectedSlice: -1,
                hiddenSlices:new WeakSet(),
                windEditable:baseline.wind !== null,
                meshPreview: null, meshDirty: true, meshSelection: -1, boundarySelection: null,
                pickBurner: false, last: null, referenceYields:baseline.reference_yields || {}, referenceCases:baseline.reference_cases,
                thermalPlan: null, thermalDirty: false, thermalDraftDirty: false,
                thermalPresetRows: new Map((baseline.thermal_preset_rows || []).map(row => [row.id, row])),
                thermalPresetWallMode: baseline.case_preset?.wall_mode || 'ht3d',
                thermalCategoryOverrides:structuredClone(baseline.thermal_category_overrides || {}),
                thermalOverrides:structuredClone(baseline.thermal_overrides || {})};
    document.title = 'FDS 工况设置 · ScanToFDS';
    document.querySelector('main').classList.add('review', 'bench');
    get('firePanel').hidden = true;
    const panel = get('casePanel');
    panel.hidden = false;
    panel.innerHTML = `
<h1>FDS 工况确认</h1>
<section class="bench-input-panel" aria-label="默认工况">
  <strong>默认工况</strong>
  <p id="casePresetSummary"></p>
  <p>外边界沿用几何生成结果。火源和热解默认关闭，由你选择后开启。</p>
  <p>已配置参考材料的构件默认使用 1D 导热，其他构件保留 FDS 默认表面。3D 导热需确认构件是实心的。</p>
</section>
<input type="hidden" id="caseWall">
<details><summary>算例、流场与时间</summary><div class="bench-fields bench-group">
  <label class="wide">Job ID（CHID）
    <input id="caseChid" type="text" maxlength="50" autocomplete="off" spellcheck="false" aria-describedby="caseChidHelp" required>
  </label>
  <small id="caseChidHelp" class="wide muted">最多 50 个字符，可用英文字母、数字、_ 和 -。导出文件名为 Job ID 加 .fds。</small>
  <label>开始时间 T_BEGIN（s）<input id="caseStart" type="number" step="any"></label>
  <label>结束时间 T_END（s）<input id="caseEnd" type="number" step="any"></label>
  <label>环境温度（°C）<input id="caseAmbient" type="number" step="any"></label>
  <label>启用辐射<input id="caseRadiation" type="checkbox"></label>
  <label>重力 X（m/s²）<input id="caseGX" type="number" step="any"></label>
  <label>重力 Y（m/s²）<input id="caseGY" type="number" step="any"></label>
  <label>重力 Z（m/s²）<input id="caseGZ" type="number" step="any"></label>
  <div id="caseWindControls" class="wide bench-fields">
    <label class="wide">启用背景风（WIND）<input id="caseWindEnabled" type="checkbox" aria-describedby="caseWindHelp"></label>
    <label>风速（m/s）<input id="caseWindSpeed" type="number" min="0" step="any"></label>
    <label>来风方向（°）<input id="caseWindDirection" type="number" min="0" max="360" step="any" aria-describedby="caseWindHelp"></label>
    <small id="caseWindHelp" class="wide muted">填风吹来的方向。0° 吹向 −Y，90° 吹向 −X，180° 吹向 +Y，270° 吹向 +X。持续进风需来风侧有外边界 OPEN。</small>
    <label class="wide"><input id="caseWindPreview" type="checkbox" checked> 显示域外风矢量（固定长度）</label>
    <p id="caseWindWarning" class="wide muted" role="status" hidden></p>
  </div>
  <p id="caseWindPreserved" class="wide muted" hidden>沿用原 FDS 文件中的高级 WIND 参数。需修改时请编辑原文件。</p>
  <div class="actions wide"><button id="caseResetFlow" type="button">恢复流场与时间预设</button></div>
</div></details>
<details id="caseMeshSection"><summary>结构化网格</summary><div class="bench-group">
  <div class="bench-fields">
    <label>目标网格块数<input id="caseMeshCount" type="number" min="1" max="128" step="1"></label>
    <label>切分方向<select id="caseDirection"></select></label>
    <label>网格细化倍数<input id="caseRefine" type="number" min="1" max="4" step="1"></label>
    <label>显示网格轮廓<input id="showCaseMeshes" type="checkbox" checked></label>
  </div>
  <div class="actions"><button id="caseMeshRefresh" type="button">刷新网格预览</button>
  <button id="caseMeshSave" type="button" disabled>保存网格预览 PNG</button>
  <button id="caseResetMeshes" type="button">恢复网格预设</button></div>
  <p id="caseMeshSummary" class="muted" aria-live="polite"></p>
  <div id="caseMeshList" class="bench-list"></div>
</div></details>
<details><summary>计算域边界 VENT</summary><div class="bench-group">
  <p class="muted">六个外边界分别设置。速度和质量流量的正值进流，负值出流。</p>
  <div id="caseBoundaryRows"></div>
  <div class="actions"><button id="caseResetBoundaries" type="button">恢复边界预设</button></div>
</div></details>
<details id="caseOutputSection"><summary>输出设置</summary><div class="bench-group">
  <div class="bench-fields">
    <label>DEVC 间隔（s）<input id="caseDEVC" type="number" min="0" step="any"></label>
    <label>HRR 间隔（s）<input id="caseHRR" type="number" min="0" step="any"></label>
    <label>SMOKE3D 间隔（s）<input id="caseSMOKE3D" type="number" min="0" step="any"></label>
    <label>SLCF 间隔（s）<input id="caseSLCF" type="number" min="0" step="any"></label>
  </div>
  <fieldset class="bench-input-panel">
    <legend>边界输出（BNDF）</legend>
    <div id="caseBoundaryQuantities" class="bench-checks"></div>
    <label>输出间隔（s）<input id="caseBNDFInterval" type="number" min="0" step="any" placeholder="沿用原设置"></label>
    <p class="muted">用于在 Smokeview 查看物体表面和固体边界。留空沿用已有间隔或 FDS 默认值。</p>
  </fieldset>
  <div class="actions"><button id="caseResetOutputs" type="button">恢复输出频率与 BNDF 预设</button></div>
  <div class="actions" id="caseAddSlices"></div>
  <div class="bench-list" id="caseSlices" aria-label="切面"></div>
  <div class="actions"><button id="caseResetSlices" type="button">恢复切片预设</button></div>
  <div id="casePlaneEdit" class="bench-input-panel" hidden>
    <div class="bench-fields"><label>法向<select id="casePlaneAxis"></select></label>
      <label>坐标（m）<input id="casePlaneValue" type="number" step="any"></label>
      <label class="wide">拖动平面位置<input id="casePlaneSlider" type="range"></label></div>
    <p class="muted">也可按住 Shift 在左侧视图拖动选中的平面。</p>
    <div id="caseQuantities" class="bench-checks"></div>
    <label><input id="caseVector" type="checkbox"> VECTOR 速度矢量</label>
    <button id="caseDeletePlane" type="button">移除此切面</button>
  </div>
</div></details>
${caseBurnerPanel()}
<details id="caseThermalSection"><summary>几何与热学</summary><div class="bench-group">
  <div class="bench-fields">
    <label>范围<select id="caseThermalScope"><option value="category">按类别</option><option value="individual">单件</option></select></label>
    <label>类别<select id="caseThermalCategory"></select></label>
    <label id="caseThermalObjectField" class="wide" hidden>该类中的物块<select id="caseThermalObject"></select></label>
    <label class="wide">固体导热模型<select id="caseConstruction"><option value="" disabled hidden>请选择统一导热模型</option><option value="solid">${thermalModeNames.solid}</option><option value="thin">${thermalModeNames.thin}</option><option value="unknown">${thermalModeNames.unknown}</option></select></label>
  </div>
  <div id="caseWallConditionFields" class="bench-fields" hidden>
    <label>壁面条件<select id="caseWallCondition" aria-describedby="caseWallConditionHelp"><option value="default">默认</option><option value="temperature">固定温度</option><option value="heat_flux">固定净热流</option><option value="adiabatic">绝热</option></select></label>
    <label id="caseWallConditionValueField" hidden><span id="caseWallConditionValueLabel"></span><input id="caseWallConditionValue" type="number" step="any" aria-describedby="caseWallConditionHelp"></label>
    <small id="caseWallConditionHelp" class="wide muted"></small>
  </div>
  <div id="casePyrolysisFields" class="bench-fields" hidden>
    <label>是否开启热解<select id="caseObjectPyrolysis" aria-describedby="caseObjectPyrolysisHelp"><option value="no">否</option><option value="yes">是</option></select></label>
    <label>是否开启 BURN_AWAY<select id="caseObjectBurnAway" aria-describedby="caseBurnAwayHelp"><option value="no">否</option><option value="yes">是</option></select></label>
    <small id="caseObjectPyrolysisHelp" class="wide muted">松木和聚氨酯泡沫均支持 1D 和 HT3D 热解。1D 需填材料层厚度，HT3D 需确认物块为实心。</small>
    <small id="caseBurnAwayHelp" class="wide muted"></small>
  </div>
  <fieldset id="caseConductionModel" class="bench-input-panel" hidden>
    <legend>导热模型设置</legend>
    <div id="caseThermalThicknessField" class="bench-fields" hidden>
      <label>材料层厚度（mm）<small class="muted">SURF · THICKNESS</small>
        <input id="caseThermalThickness" type="number" min="0" step="any"></label>
      <small class="wide muted">沿表面法向计算。请填写实际材料层厚度，气流几何由 OBST 单独定义。</small>
    </div>
    <div id="caseConfirmSolidField" class="bench-fields" hidden>
      <label class="wide" style="display:flex;align-items:center;gap:7px"><input id="caseConfirmSolid" type="checkbox"><span id="caseConfirmSolidText"></span></label>
      <small class="wide muted">按 OBST 几何范围计算实体传热。SURF 启用 HT3D，OBST 引用实体材质。</small>
    </div>
  </fieldset>
  <fieldset id="caseMaterialEditor" class="bench-input-panel" hidden>
    <legend>材料热物性（MATL）</legend>
    <div class="bench-fields">
      <label>参数来源<select id="caseMaterialSource"><option value="preset">预设</option><option value="manual">手动</option></select></label>
      <label>材料<select id="caseThermalMaterial"></select></label>
      ${caseMaterialFields.slice(0, 3).map(caseThermalFieldMarkup).join('')}
      <div class="wide actions"><button id="caseAddMaterial" type="button" aria-controls="caseMaterialForm" aria-expanded="false">＋ 新增材料</button></div>
      <div id="caseMaterialForm" class="wide bench-input-panel" hidden>
        <label>新材料名称<input id="caseMaterialName" maxlength="80" autocomplete="off"></label>
        <small class="muted">填写热物性和层厚，或沿用所选材料的参数。开启热解时也会保存动力学参数。</small>
        <div class="actions"><button id="caseSaveMaterial" type="button">保存到材料库</button><button id="caseCancelMaterial" type="button">取消</button></div>
      </div>
    </div>
    <small class="muted">同一种材料的热物性可用于一维或三维导热。预设数值为参考值。</small>
    <small id="caseManualKineticHelp" class="muted" hidden>标有「随温度变化」的参数留空时使用预设曲线，填入数值时使用所填常数。</small>
  </fieldset>
  ${casePyroEditorMarkup()}
  <fieldset id="caseRadiationProperties" class="bench-input-panel" hidden>
    <legend>表面辐射</legend>
    <div class="bench-fields">
      ${caseThermalFieldMarkup(caseMaterialFields[3])}
      <small id="caseRadiationPlacement" class="wide muted"></small>
    </div>
  </fieldset>
  <small id="caseThermalEditHelp" class="muted"></small>
  <div class="actions"><button id="caseThermalApply" type="button">应用到所选类别</button>
    <button id="caseResetThermalTarget" type="button" hidden>恢复本类预设</button></div>
  <div id="caseHT3DContact" class="bench-input-panel" role="status" hidden>
    <strong id="caseHT3DContactTitle"></strong>
    <ul id="caseHT3DContactMessages"></ul>
    <p id="caseHT3DContactHelp" class="muted" hidden></p>
  </div>
  <div id="caseLegacyThermal" hidden>
    <small class="muted">此旧工况使用绝热围护结构。可恢复项目默认导热后，逐类设置墙、地面及天花板。</small>
    <button id="caseUseProjectThermal" type="button">恢复围护结构默认导热</button>
  </div>
  <p id="caseThermalSelected" class="bench-input-panel" hidden></p>
  <p class="muted" id="caseThermalStatus" aria-live="polite"></p>
  <details id="caseMaterialPreview"><summary>当前范围内已应用的热学设置</summary>
    <table class="case-material-preview-table" aria-label="当前范围内已应用的热学设置">
      <thead><tr><th scope="col">数量</th><th scope="col">导热模型与构造</th><th scope="col">材料物性与表面发射率</th></tr></thead>
      <tbody id="caseMaterialPreviewRows"></tbody>
    </table>
  </details>
  <details><summary>查看本类物块明细</summary>
  <div style="max-height:220px;overflow:auto">
    <table style="width:100%;font-size:12px;table-layout:fixed;border-collapse:collapse" aria-label="导出前物块热学清单">
      <thead><tr style="text-align:left"><th>物块</th><th>材质</th><th>OBST 几何体积 m³</th><th>导热模型与估算依据</th><th>估算质量 kg</th></tr></thead>
      <tbody id="caseThermalRows"></tbody>
    </table>
  </div>
  <ul id="caseThermalWarnings" class="muted" hidden></ul>
  </details>
</div></details>
<button id="caseRefresh" type="button">检查并刷新全部工况预览</button>`;
    formatAppMarkup(panel);
    describeCasePreset(baseline.case_preset || baseline);
    panel.insertBefore(get('caseThermalSection'), get('caseOutputSection'));
    initializeCaseBoundaries(baseline.boundaries || {});
    const freq = baseline.frequencies || {};
    const [gx, gy, gz] = baseline.gravity || [0, 0, -9.81];
    const wind = baseline.wind || {};
    const inputs = {caseChid:baseline.chid ?? '', caseStart:baseline.t_begin ?? 0, caseEnd:baseline.t_end ?? 120, caseMeshCount:baseline.mesh_count ?? 4,
        caseRefine:baseline.refinement ?? 1, caseDEVC:freq.devc ?? 1, caseHRR:freq.hrr ?? 1,
        caseSMOKE3D:freq.smoke3d ?? 1, caseSLCF:freq.slcf ?? 1, caseAmbient:baseline.ambient ?? 20,
        caseGX:gx, caseGY:gy, caseGZ:gz, caseWindSpeed:wind.speed ?? 0, caseWindDirection:wind.direction ?? 270};
    for (const [id, value] of Object.entries(inputs)) get(id).value = value;
    initializeBoundaryOutputs(baseline);
    benchOptions(get('caseDirection'), ['X','Y','Z','XY','XZ','YZ','XYZ'].map(key => [key,key]), baseline.direction || 'XY');
    benchOptions(get('casePlaneAxis'), xyzNames.map(axis => [axis,axis]), 'X');
    get('caseRadiation').checked = baseline.radiation !== false;
    get('caseWindControls').hidden = !scenario.windEditable;
    get('caseWindPreserved').hidden = scenario.windEditable;
    get('caseWindEnabled').checked = wind.enabled === true;
    get('caseWindEnabled').onchange = syncCaseWindControls;
    get('caseWindSpeed').oninput = syncCaseWindControls;
    get('caseWindDirection').oninput = syncCaseWindControls;
    get('caseWindPreview').onchange = () => { paintCaseWind(); render(); };
    get('caseBoundaryRows').addEventListener('change', syncCaseWindControls);
    syncCaseWindControls();
    get('caseWall').value = baseline.wall_mode || 'ht3d';
    initCaseBurners(baseline, data);
    renderCaseThermal(baseline.thermal_plan);
    const changeThermalTarget = action => () => {
        const pending = scenario.thermalDraftDirty;
        action();
        if (pending) status.textContent = formatAppText('已切换对象，上一个选择的未应用改动已清除。');
    };
    get('caseThermalScope').onchange = changeThermalTarget(showCaseThermalEditor);
    get('caseThermalCategory').onchange = changeThermalTarget(selectCaseThermalCategory);
    get('caseThermalObject').onchange = changeThermalTarget(showCaseThermalEditor);
    get('caseConstruction').onchange = () => {
        get('caseConfirmSolid').checked = false;
        if (get('caseConstruction').value === 'thin' && !get('caseThermalThickness').value) {
            const thickness = selectedCaseMaterial()?.default_thickness_m;
            if (Number.isFinite(thickness)) get('caseThermalThickness').value = thickness * 1000;
        }
        updateCaseThermalDraft();
    };
    get('caseWallCondition').onchange = () => {
        get('caseWallConditionValue').value = '';
        updateCaseThermalDraft();
    };
    get('caseWallConditionValue').oninput = updateCaseThermalDraft;
    get('caseThermalMaterial').onchange = () => {
        get('caseConfirmSolid').checked = false;
        seedCaseMaterialProperties();
        seedCasePyroEditor();
        const thickness = selectedCaseMaterial()?.default_thickness_m;
        if (get('caseConstruction').value === 'thin') {
            get('caseThermalThickness').value = Number.isFinite(thickness) ? thickness * 1000 : '';
        }
        updateCaseThermalDraft();
    };
    get('caseObjectPyrolysis').onchange = () => {
        const material = get('caseThermalMaterial').value;
        setCaseMaterialChoices(material);
        if (get('caseMaterialSource').value === 'preset' || !selectedCaseMaterial()) seedCaseMaterialProperties();
        if (get('caseThermalMaterial').value !== material) seedCasePyroEditor();
        updateCaseThermalDraft();
    };
    get('caseMaterialSource').onchange = () => {
        if (get('caseMaterialSource').value === 'preset') seedCaseMaterialProperties();
        updateCaseThermalDraft();
    };
    get('caseAddMaterial').onclick = () => {
        const open = get('caseMaterialForm').hidden;
        showCaseMaterialForm(open);
        if (open && !selectedCaseMaterial()) get('caseMaterialSource').value = 'manual';
        syncCaseThermalEditor();
    };
    get('caseCancelMaterial').onclick = () => {
        showCaseMaterialForm(false);
        syncCaseThermalEditor();
    };
    get('caseSaveMaterial').onclick = saveCaseMaterial;
    get('casePyroSource').onchange = () => {
        if (get('casePyroSource').value === 'preset') seedCasePyroEditor();
        updateCaseThermalDraft();
    };
    get('caseResetPyroParameters').onclick = () => {
        seedCasePyroEditor();
        updateCaseThermalDraft();
        status.textContent = formatAppText('已恢复热解预设。请点击「应用」保存到所选范围。');
    };
    const reactiveInputs = casePyroParameterFields.map(([key]) => casePyroParameterId(key));
    for (const id of ['caseThermalThickness', 'caseConfirmSolid', 'caseObjectBurnAway',
        ...caseMaterialFields.map(([,id]) => id), ...reactiveInputs]) {
        get(id).oninput = updateCaseThermalDraft;
    }
    get('caseThermalApply').onclick = () => recordCaseThermalOverride();
    get('caseResetThermalTarget').onclick = restoreCaseThermalTarget;
    get('caseUseProjectThermal').onclick = () => {
        if (busy || !active) return;
        get('caseWall').value = 'ht3d';
        showCaseThermalEditor();
        markCaseThermalDirty();
        refreshCase('已恢复围护结构默认导热。');
    };
    syncPyrolysisFuel();
    get('caseAddSlices').replaceChildren(...xyzNames.map(axis => benchButton(`加 ${axis} 切面`, () => {
        const j = xyzNames.indexOf(axis) * 2;
        scenario.slices.push({axis, position:Number(((scenario.domain[j]+scenario.domain[j+1])/2).toFixed(5)),
                              quantities:['temperature'], vector:false});
        selectCaseSlice(scenario.slices.length - 1);
    })));
    get('casePlaneAxis').onchange = e => {
        const slice = activeSlice();
        if (!slice) return;
        slice.axis = e.target.value;
        const j = xyzNames.indexOf(slice.axis) * 2;
        slice.position = (scenario.domain[j]+scenario.domain[j+1])/2;
        selectCaseSlice(scenario.selectedSlice);
    };
    get('casePlaneValue').onchange = e => { if (Number.isFinite(e.target.valueAsNumber)) shiftCaseSlice(e.target.valueAsNumber, false, false); };
    get('casePlaneSlider').oninput = e => shiftCaseSlice(e.target.valueAsNumber);
    get('caseVector').onchange = e => { if (activeSlice()) { activeSlice().vector = e.target.checked; renderCaseSlices(); } };
    get('caseDeletePlane').onclick = () => { scenario.slices.splice(scenario.selectedSlice, 1); selectCaseSlice(-1); };
    get('caseSliceView').hidden = false;
    get('showCaseSlices').onchange = filter;
    get('showCaseMeshes').onchange = filter;
    get('caseRefresh').onclick = refreshCase;
    get('caseMeshRefresh').onclick = refreshCaseMesh;
    get('caseMeshSave').onclick = saveCaseMesh;
    bindCaseResets(baseline.case_preset || baseline, data);
    get('caseMeshSection').addEventListener('input', event => {
        if (event.target.id !== 'showCaseMeshes') markCaseMeshDirty();
    });
    get('confirm').textContent = '确认工况并生成 FDS';
    get('confirm').disabled = false;
    selectCaseSlice(scenario.slices.length ? 0 : -1);
    if (data.navigation) initializeCaseNavigation(data.navigation);
    refreshCase(baseline.notice || '');
}

function syncPyrolysisFuel() {
    const enabled = casePyrolysisEnabled();
    const fuel = get('caseFuel');
    const changed = enabled && fuel.value !== 'PROPANE';
    if (enabled) fuel.value = 'PROPANE';
    fuel.disabled = enabled;
    syncFuelReference(changed);
}

function syncFuelReference(overwrite) {
    const fuel = get('caseFuel').value;
    const example = scenario.referenceYields[fuel];
    const reference = get('caseFuelReference');
    const hydrogen = fuel === 'HYDROGEN';
    get('caseSoot').disabled = hydrogen;
    get('caseCO').disabled = hydrogen;
    if (overwrite || hydrogen) {
        get('caseSoot').value = example?.soot_yield ?? 0;
        get('caseCO').value = example?.co_yield ?? 0;
    }
    reference.textContent = hydrogen ? formatAppText('氢燃料的烟炱和 CO 产率为 0。') : example ? formatAppText`产率参考算例 ${example.case}。` : formatAppText('此燃料的产率初始值为 0，可按工况填写。');
    if (example && scenario.referenceCases) {
        const link = document.createElement('a');
        link.href = scenario.referenceCases; link.target = '_blank'; link.rel = 'noreferrer';
        link.textContent = '查看 GFDS 算例';
        reference.append(' ',link);
    }
}

function activeSlice() { return scenario?.slices[scenario.selectedSlice]; }

function caseSliceVisible(slice) {
    return slice && get('showCaseSlices').checked && !scenario.hiddenSlices.has(slice);
}

function renderCaseSlices() {
    get('caseSlices').replaceChildren(...scenario.slices.map((slice, i) => {
        const coordinates = `${slice.axis}=${slice.position.toFixed(4)} m`;
        const quantities = slice.quantities.map(key => sliceNames[key]).join('、') || '未选变量';
        const button = benchButton(`${coordinates} · ${quantities}${slice.vector?' · VECTOR':''}`,
            () => selectCaseSlice(i), i === scenario.selectedSlice);
        const visibility = document.createElement('input');
        visibility.type = 'checkbox';
        visibility.checked = !scenario.hiddenSlices.has(slice);
        visibility.setAttribute('aria-label', `预览中显示切片 ${coordinates}`);
        visibility.onchange = () => {
            if (visibility.checked) scenario.hiddenSlices.delete(slice);
            else scenario.hiddenSlices.add(slice);
            filter();
        };
        const label = document.createElement('label');
        label.append(visibility, '显示');
        const row = document.createElement('div');
        row.className = 'case-slice-row';
        row.append(button,label);
        return row;
    }));
}

function selectCaseSlice(index) {
    scenario.selectedSlice = index;
    renderCaseSlices();
    const slice = activeSlice();
    get('casePlaneEdit').hidden = !slice;
    if (!slice) { filter(); return; }
    const j = xyzNames.indexOf(slice.axis) * 2;
    get('casePlaneAxis').value = slice.axis;
    get('casePlaneSlider').min = scenario.domain[j];
    get('casePlaneSlider').max = scenario.domain[j + 1];
    get('casePlaneSlider').step = Math.max(.001, (scenario.domain[j+1]-scenario.domain[j])/500);
    get('casePlaneSlider').value = slice.position;
    get('casePlaneValue').value = Number(slice.position.toFixed(5));
    get('caseVector').checked = slice.vector;
    get('caseQuantities').replaceChildren(...Object.entries(sliceNames).map(([key, title]) => {
        const label = document.createElement('label');
        const checkbox = document.createElement('input'); checkbox.type = 'checkbox';
        checkbox.checked = slice.quantities.includes(key);
        checkbox.onchange = () => {
            slice.quantities = checkbox.checked ? [...slice.quantities, key] : slice.quantities.filter(value => value !== key);
            renderCaseSlices();
        };
        label.append(checkbox, title);
        return label;
    }));
    filter();
}

function shiftCaseSlice(value, updateNumber = true, clamp = true) {
    const slice = activeSlice();
    if (!slice) return;
    const j = xyzNames.indexOf(slice.axis) * 2;
    slice.position = clamp ? Math.max(scenario.domain[j], Math.min(scenario.domain[j+1], value)) : value;
    if (updateNumber) get('casePlaneValue').value = Number(slice.position.toFixed(5));
    get('casePlaneSlider').value = slice.position;
    renderCaseSlices(); filter();
}

function validateCaseThermalSetting(label, setting) {
    const kinetic = casePyrolysisReference(setting.material);
    if (setting.burn_away && (!setting.pyrolysis || setting.construction !== 'thin' || !kinetic)) {
        throw Error(formatAppText`「${label}」需使用一维导热并启用热解，才能使用 BURN_AWAY。`);
    }
    if (setting.pyrolysis && (!kinetic ||
            !['thin', 'solid'].includes(setting.construction))) {
        throw Error(formatAppText`请为「${label}」选择有热解预设的材料，再填写 1D 层厚或确认实心。`);
    }
    if (setting.construction === 'unknown') {
        const boundary = setting.wall_boundary;
        if (boundary?.mode === 'temperature' && !(Number.isFinite(boundary.value) && boundary.value > -273.15)) {
            throw Error(formatAppText`请为「${label}」填写高于 −273.15 °C 的壁面温度。`);
        }
        if (boundary?.mode === 'heat_flux' && !(Number.isFinite(boundary.value) && boundary.value < 1e12)) {
            throw Error(formatAppText`请为「${label}」填写小于 10¹² W/m² 的净热流密度。`);
        }
        return;
    }
    if (!setting.material) throw Error(formatAppText`请选择「${label}」的材料参考。`);
    if (setting.construction === 'solid' && !setting.confirmed_solid) {
        throw Error(formatAppText`请确认「${label}」的材料填满适用物块后再使用 HT3D。`);
    }
    if (setting.construction === 'thin' && !(setting.thickness_m > 0)) {
        throw Error(formatAppText`请给「${label}」填写大于 0 的层厚。`);
    }
}

function caseSettings() {
    const chid = get('caseChid').value.trim();
    if (!chid) throw Error(formatAppText('请填写 Job ID（CHID）。'));
    if (scenario.thermalDraftDirty) throw Error(formatAppText('请先应用当前的热学设置。'));
    const wallMode = get('caseWall').value;
    const categories = new Map(caseThermalCategories().map(category => [category.id, category.label]));
    const settings = [...Object.entries(scenario.thermalCategoryOverrides).map(([id, setting]) => [categories.get(id) || id, setting]),
        ...Object.entries(scenario.thermalOverrides)];
    for (const [label, setting] of settings) validateCaseThermalSetting(label, setting);
    const n = benchNumber;
    if (activeSlice()) {
        const coordinate = n('casePlaneValue', '切面坐标');
        activeSlice().position = coordinate;
    }
    if (scenario.slices.some(slice => !slice.quantities.length)) throw Error(formatAppText('每个切面至少选择一个输出变量。'));
    if (scenario.slices.some(slice => slice.vector && !slice.quantities.includes('velocity'))) throw Error(formatAppText('速度矢量需勾选同一切面的速度。'));
    const frequencies = {devc:n('caseDEVC','DEVC 间隔'),hrr:n('caseHRR','HRR 间隔'),
                         smoke3d:n('caseSMOKE3D','SMOKE3D 间隔'),slcf:n('caseSLCF','SLCF 间隔')};
    const boundaryQuantities = caseBoundaryOutputs(frequencies);
    return {chid, t_begin:n('caseStart','开始时间'),t_end:n('caseEnd','结束时间'),
        ...caseMeshSettings(), boundaries:caseBoundarySettings(), wind:caseWindSettings(),
        frequencies, boundary_quantities:boundaryQuantities,
        slices:structuredClone(scenario.slices),ambient:n('caseAmbient','环境温度'),gravity:[n('caseGX','重力 X'),n('caseGY','重力 Y'),n('caseGZ','重力 Z')],
        radiation:get('caseRadiation').checked,wall_mode:wallMode,pyrolysis:casePyrolysisEnabled(),
        thermal_category_overrides:structuredClone(scenario.thermalCategoryOverrides),
        thermal_overrides:structuredClone(scenario.thermalOverrides),
        burners:caseBurnerSettings()};
}

async function refreshCase(notice = '') {
    if (busy || !active) return;
    busy = true;
    get('caseRefresh').disabled = true;
    get('confirm').disabled = true;
    get('caseNewVariant').disabled = true;
    try {
        const settings = caseSettings();
        scenario.last = await post('case-preview', settings);
        updateCaseMeshPreview(scenario.last, settings);
        syncCaseBurnerSummary(scenario.last);
        const windWarning = get('caseWindWarning');
        windWarning.textContent = scenario.last.wind_warning || '';
        windWarning.hidden = !windWarning.textContent;
        if (scenario.last.thermal_plan && settings.wall_mode === get('caseWall').value) {
            renderCaseThermal(scenario.last.thermal_plan);
        }
        status.textContent = scenario.last.thermal_plan?.contact_check?.blocking
            ? formatAppText('热学检查未通过。请在「几何与热学」查看涉及的类别和物块。')
            : typeof notice === 'string' && notice ? notice : formatAppText('预览已更新。');
    } catch (error) { status.textContent = error.message; }
    finally {
        busy = false;
        get('caseRefresh').disabled = false;
        get('confirm').disabled = false;
        get('caseNewVariant').disabled = false;
        filter();
    }
}

function paintCasePreview() {
    renderer.upload(5, caseMeshEdges());
    const selectedSlice = activeSlice();
    const visibleSlices = scenario.slices.filter(caseSliceVisible);
    const planes = visibleSlices.map(slice => {
        const xb = scenario.domain.slice();
        const axis = xyzNames.indexOf(slice.axis) * 2;
        xb[axis] = xb[axis + 1] = slice.position;
        return {xb, rgb:slice === selectedSlice ? [61,215,255] : [113,164,236]};
    });
    renderer.upload(6, geometry(planes, false));
    const {surfaces,blocks} = caseBurnerShapes();
    renderer.upload(2, caseBurnerTriangles(surfaces), .76);
    renderer.upload(7, combineVertices(coloredEdges(planes, [.30,.71,.92]), caseBurnerEdges([...surfaces,...blocks])));
    paintCaseWind();
    showCanvasNote(caseBurnerNote());
}

function pickCase(event) { pickCaseBurner(event); }

async function submitCase() {
    if (!active || busy) return;
    if (scenario.thermalDraftDirty) {
        get('caseThermalSection').open = true;
        get('caseThermalSection').scrollIntoView({block:'nearest'});
        status.textContent = formatAppText('请先点「应用」保存当前的热学设置。');
        return;
    }
    if (scenario.thermalDirty) {
        get('caseThermalSection').open = true;
        get('caseThermalSection').scrollIntoView({block:'nearest'});
        await refreshCase('热学清单已更新，请核对后再确认导出。');
        return;
    }
    busy = true; get('confirm').disabled = true; get('cancel').disabled = true;
    try { await post('confirm', caseSettings()); finish('工况已确认。终端正在生成 FDS。'); }
    catch (error) { status.textContent = error.message; get('confirm').disabled = false; get('cancel').disabled = false; }
    finally { busy = false; }
}
