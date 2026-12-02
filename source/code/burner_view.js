'use strict';

const burnerDirections = ['−X', '+X', '−Y', '+Y', '−Z', '+Z'];
const burnerPalette = [[255,145,61], [245,195,65], [218,106,247], [95,210,240]];

function caseBurnerPanel() {
    return `<details><summary>点火和燃烧器</summary><div class="bench-group">
  <div class="actions">
    <button id="caseAddBurner" type="button">添加 BURNER</button>
    <button id="caseRandomBurner" type="button" title="每次在可用地面新增一个独立燃烧器。">随机新增着火点</button>
    <button id="caseRemoveBurner" type="button" hidden>移除当前 BURNER</button>
    <button id="caseResetBurners" type="button">恢复火源预设（无燃烧器）</button>
  </div>
  <p id="caseRandomBurnerStatus" class="muted" aria-live="polite" hidden></p>
  <div id="caseBurnerList" class="bench-list" aria-label="燃烧器"></div>
  <div id="caseBurnerFields" class="bench-input-panel" hidden>
    <div class="bench-fields">
      <label>形式<select id="caseBurnerMode"><option value="surface">OBST 表面燃烧</option><option value="block">独立燃烧器</option></select></label>
      <label>峰值 HRR（kW）<input id="casePower" type="number" min="0" step="any"></label>
    </div>
    <label>RAMP 时间与倍率（每行：秒, 倍率）<textarea id="caseRamp" rows="3"></textarea></label>
    <div class="actions"><button id="caseResetBurnerValues" type="button">恢复当前燃烧器的功率和 RAMP</button></div>
    <div class="actions"><button id="casePickBurner" type="button">选择 OBST 面</button></div>
    <div id="caseBurnerFaces" class="bench-list" aria-label="燃烧面"></div>
    <div id="caseBurnerRegion" class="bench-group" hidden>
      <p id="caseBurnerFaceInfo" class="muted"></p>
      <div id="caseBurnerBounds" class="bench-fields"></div>
      <div class="actions">
        <button id="caseBurnerFullFace" type="button">使用整面</button>
        <button id="caseRemoveBurnerFace" type="button">移除此燃烧面</button>
      </div>
    </div>
    <div id="caseBurnerBlock" class="bench-fields" hidden>
      <label>中心 X（m）<input id="caseBurnerX" type="number" step="any"></label>
      <label>中心 Y（m）<input id="caseBurnerY" type="number" step="any"></label>
      <label>支承面 Z（m）<input id="caseBurnerZ" type="number" step="any"></label>
      <label>宽 X（m）<input id="caseWidth" type="number" min="0" step="any"></label>
      <label>深 Y（m）<input id="caseDepth" type="number" min="0" step="any"></label>
      <label>高度（m）<input id="caseBurnerHeight" type="number" min="0" step="any"></label>
    </div>
    <p id="caseBurnerSummary" class="muted" aria-live="polite"></p>
  </div>
  <div id="caseBurnerReaction" class="bench-input-panel" hidden>
    <strong>所有 BURNER 共用的气相反应</strong>
    <div class="bench-fields">
      <label>燃料<select id="caseFuel"></select></label>
      <label>SOOT_YIELD<input id="caseSoot" type="number" min="0" max="1" step="any"></label>
      <label>CO_YIELD<input id="caseCO" type="number" min="0" max="1" step="any"></label>
    </div>
    <p id="caseFuelReference" class="muted"></p>
  </div>
</div></details>`;
}

function caseBurnerTitle(burner) {
    return burner.name.replace(/^BURNER_?(\d+)$/, 'BURNER $1');
}

function selectedCaseBurner() {
    return scenario.burnerGroups.find(group => group.name === scenario.burnerName);
}

function matchingBurnerBox(region) {
    const axis = region.face & ~1;
    const inPlane = [0,2,4].filter(i => i !== axis);
    return boxes.find(box => box.id === region.obst_id && Math.abs(box.xb[region.face]-region.xb[axis]) <= 1e-6 &&
        inPlane.every(i => box.xb[i] <= region.xb[i] + 1e-6 && region.xb[i+1] <= box.xb[i+1] + 1e-6));
}

function newCaseBurner(name, data={}) {
    const middle = [0,2,4].map(i => Number(((scenario.domain[i]+scenario.domain[i+1])/2).toFixed(6)));
    const floor = boxes.find(box => box.kind === 'floor' && [0,2].every((i,k) => box.xb[i] <= middle[k] && middle[k] <= box.xb[i+1]));
    const xyz = data.xyz || [middle[0],middle[1],floor?.xb[5] ?? scenario.domain[4]];
    const regions = (data.faces || []).map(region => ({...region, xb:[...region.xb], limits:(matchingBurnerBox(region)?.xb || region.xb).slice()}));
    if (data.mode === 'surface' && data.xyz && !regions.length) {
        const host = boxes.find(box => Math.abs(box.xb[5]-xyz[2]) <= 1e-6 && [0,2].every((i,k) => box.xb[i] <= xyz[k] && xyz[k] <= box.xb[i+1]));
        if (host) {
            const bounds = host.xb.slice();
            for (const [k,length] of [data.width ?? .5,data.depth ?? .5].entries()) {
                const i = k * 2;
                bounds[i] = Math.max(bounds[i], xyz[k] - length/2);
                bounds[i+1] = Math.min(bounds[i+1], xyz[k] + length/2);
            }
            bounds[4] = bounds[5];
            regions.push({obst_id:host.id, face:5, xb:bounds, limits:host.xb.slice()});
        }
    }
    return {name, mode:data.mode || 'surface', power_kw:data.power_kw ?? 100,
        ramp_text:(data.ramp || [[0,0],[5,1]]).map(row => row.join(', ')).join('\n'),
        xyz:[...xyz], width:data.width ?? .5, depth:data.depth ?? .5, height:data.height ?? .2,
        faces:regions, selectedFace:regions.length ? 0 : -1};
}

function initCaseBurners(baseline, data) {
    const seeds = Array.isArray(baseline.burners) && baseline.burners.length ? baseline.burners : (baseline.burner ? [baseline.burner] : []);
    scenario.burnerGroups = seeds.map((group,index) => newCaseBurner(`BURNER${index+1}`,group));
    scenario.burnerName = scenario.burnerGroups[0]?.name;
    scenario.burnerPreview = null;
    scenario.pickBurner = false;
    const model = seeds[0] || {};
    const fuel = model.fuel || 'PROPANE';
    const reference = scenario.referenceYields[fuel] || {};
    const fuels = baseline.fuels || baseline.available_fuels || data.fuels || fuelNames;
    benchOptions(get('caseFuel'), fuels.map(name => [name,name]), fuel);
    get('caseSoot').value = model.soot_yield ?? reference.soot_yield ?? 0;
    get('caseCO').value = model.co_yield ?? reference.co_yield ?? 0;
    get('caseFuel').onchange = () => { syncFuelReference(true); invalidateCaseBurners(); };
    get('caseSoot').oninput = invalidateCaseBurners;
    get('caseCO').oninput = invalidateCaseBurners;
    get('caseAddBurner').onclick = () => {
        const group = newCaseBurner(`BURNER${scenario.burnerGroups.length+1}`);
        scenario.burnerGroups.push(group);
        selectCaseBurner(group.name);
        invalidateCaseBurners();
    };
    get('caseRandomBurner').onclick = randomizeCaseBurner;
    get('caseRemoveBurner').onclick = () => {
        const index = scenario.burnerGroups.findIndex(group => group.name === scenario.burnerName);
        scenario.burnerGroups.splice(index, 1);
        scenario.burnerGroups.forEach((group,i) => { group.name = `BURNER${i+1}`; });
        selectCaseBurner(scenario.burnerGroups[Math.min(index,scenario.burnerGroups.length-1)]?.name);
        invalidateCaseBurners();
    };
    get('caseBurnerMode').onchange = event => {
        selectedCaseBurner().mode = event.target.value;
        scenario.pickBurner = false;
        renderCaseBurners();
        invalidateCaseBurners();
    };
    get('casePower').oninput = event => { selectedCaseBurner().power_kw = event.target.valueAsNumber; invalidateCaseBurners(); };
    get('caseRamp').oninput = event => { selectedCaseBurner().ramp_text = event.target.value; invalidateCaseBurners(); };
    get('caseResetBurnerValues').onclick = () => {
        const burner = selectedCaseBurner();
        if (busy || !active || !burner) return;
        const preset = newCaseBurner(burner.name);
        burner.power_kw = preset.power_kw;
        burner.ramp_text = preset.ramp_text;
        selectCaseBurner(burner.name);
        invalidateCaseBurners();
        status.textContent = formatAppText('已恢复当前燃烧器的功率和 RAMP。');
    };
    for (const [index,id] of ['caseBurnerX','caseBurnerY','caseBurnerZ'].entries()) get(id).oninput = event => {
        selectedCaseBurner().xyz[index] = event.target.valueAsNumber;
        invalidateCaseBurners();
    };
    for (const [id,key] of [['caseWidth','width'],['caseDepth','depth'],['caseBurnerHeight','height']]) get(id).oninput = event => {
        selectedCaseBurner()[key] = event.target.valueAsNumber;
        invalidateCaseBurners();
    };
    get('casePickBurner').onclick = () => {
        scenario.pickBurner = !scenario.pickBurner;
        renderBurnerPickButton();
        filter();
    };
    get('caseBurnerFullFace').onclick = () => {
        const burner = selectedCaseBurner();
        const region = burner.faces[burner.selectedFace];
        region.xb = region.limits.slice();
        region.xb[region.face & ~1] = region.xb[(region.face & ~1)+1] = region.limits[region.face];
        renderCaseBurnerFaces();
        invalidateCaseBurners();
    };
    get('caseRemoveBurnerFace').onclick = () => {
        const burner = selectedCaseBurner();
        burner.faces.splice(burner.selectedFace, 1);
        burner.selectedFace = Math.min(burner.selectedFace, burner.faces.length-1);
        renderCaseBurnerFaces();
        invalidateCaseBurners();
    };
    renderCaseBurners();
}

function selectCaseBurner(name) {
    scenario.burnerName = name;
    scenario.pickBurner = false;
    renderCaseBurners();
    filter();
}

function renderBurnerPickButton() {
    const burner = selectedCaseBurner();
    const button = get('casePickBurner');
    button.textContent = scenario.pickBurner ? '完成点选' : (burner?.mode==='block' ? '选择燃烧器支承面' : '选择 OBST 面');
    button.setAttribute('aria-pressed',String(scenario.pickBurner));
}

function renderCaseBurners() {
    const current = selectedCaseBurner();
    get('caseBurnerFields').hidden = !current;
    get('caseBurnerReaction').hidden = !current;
    get('caseRemoveBurner').hidden = !current;
    get('caseBurnerList').replaceChildren(...scenario.burnerGroups.map(group => benchButton(caseBurnerTitle(group),
        () => selectCaseBurner(group.name), group===current)));
    if (!current) return;
    get('caseBurnerMode').value=current.mode;
    get('casePower').value=Number.isFinite(current.power_kw) ? current.power_kw : '';
    get('caseRamp').value=current.ramp_text;
    for (const [index,id] of ['caseBurnerX','caseBurnerY','caseBurnerZ'].entries())
        get(id).value = Number.isFinite(current.xyz[index]) ? current.xyz[index] : '';
    for (const [id,key] of [['caseWidth','width'],['caseDepth','depth'],['caseBurnerHeight','height']])
        get(id).value = Number.isFinite(current[key]) ? current[key] : '';
    get('caseBurnerBlock').hidden=current.mode!=='block';
    renderBurnerPickButton();
    renderCaseBurnerFaces();
    syncCaseBurnerSummary(scenario.burnerPreview);
}

function renderCaseBurnerFaces() {
    const burner = selectedCaseBurner();
    const region = burner?.mode === 'surface' ? burner.faces[burner.selectedFace] : null;
    get('caseBurnerRegion').hidden = !region;
    get('caseBurnerFaces').hidden = burner?.mode !== 'surface';
    get('caseBurnerFaces').replaceChildren(...(burner?.faces || []).map((row,index) =>
        benchButton(`SURF ${index+1} · ${row.obst_id} · ${burnerDirections[row.face]}`, () => {
            burner.selectedFace=index;
            renderCaseBurnerFaces();
            filter();
        },index===burner.selectedFace)));
    if (!region) return;
    const locked = region.face & ~1;
    const fixed = Number(region.xb[locked].toFixed(6));
    get('caseBurnerFaceInfo').textContent = formatAppText`${region.obst_id} · ${xyzNames[locked/2]} = ${fixed} m。可填写整面以内的四条边。`;
    const fields=[];
    for (const axis of [0,2,4]) {
        if (axis === locked) continue;
        for (const j of [axis,axis+1]) {
            const label=document.createElement('label');
            const input=document.createElement('input');
            input.type='number'; input.step='any'; input.min=region.limits[axis]; input.max=region.limits[axis+1];
            const title=formatAppText`${xyzNames[axis/2]} ${j===axis?'最小':'最大'}（m）`;
            input.value=Number.isFinite(region.xb[j]) ? region.xb[j] : '';
            input.oninput=() => { region.xb[j]=input.valueAsNumber; invalidateCaseBurners(); };
            label.append(title,input); fields.push(label);
        }
    }
    get('caseBurnerBounds').replaceChildren(...fields);
}

function invalidateCaseBurners() {
    scenario.burnerPreview = null;
    syncCaseBurnerSummary(null);
    filter();
}

function clearBurnerDraftBox(burner) {
    if (!burner.xyz.every(Number.isFinite) || ![burner.width,burner.depth,burner.height].every(value => Number.isFinite(value) && value>0)) return null;
    const [x,y,z]=burner.xyz;
    return [x-burner.width/2,x+burner.width/2,y-burner.depth/2,y+burner.depth/2,z,z+burner.height];
}

function validCaseBurnerFace(region) {
    const locked=region.face & ~1;
    if (!region.xb.every(Number.isFinite)) return false;
    return [0,2,4].every(i => i===locked ? region.xb[i]===region.xb[i+1] :
        region.xb[i+1]>region.xb[i] && region.xb[i]>=region.limits[i]-1e-7 && region.xb[i+1]<=region.limits[i+1]+1e-7);
}

function caseBurnerSettings(groups = scenario.burnerGroups) {
    if (!groups.length) return [];
    const reaction={fuel:get('caseFuel').value, soot_yield:benchNumber('caseSoot','SOOT_YIELD'), co_yield:benchNumber('caseCO','CO_YIELD')};
    return groups.map(group => {
        const title=caseBurnerTitle(group);
        const ramp=group.ramp_text.trim().split(/\r?\n/).filter(Boolean).map(line => line.trim().split(/[\s,，]+/).map(Number));
        if (!Number.isFinite(group.power_kw) || group.power_kw<=0) throw Error(formatAppText`${title} 的峰值 HRR 必须大于 0。`);
        if (ramp.length<2 || ramp.some(row => row.length!==2 || !row.every(Number.isFinite)))
            throw Error(formatAppText`${title} 的 RAMP 至少需要两行时间和倍率。`);
        const config={name:group.name,mode:group.mode,power_kw:group.power_kw,ramp,...reaction};
        if (config.mode==='block') {
            if (!clearBurnerDraftBox(group)) throw Error(formatAppText`请填写 ${title} 的位置以及正数宽、深、高。`);
            return {...config,xyz:group.xyz.slice(),width:group.width,depth:group.depth,height:group.height};
        }
        if (!group.faces.length) throw Error(formatAppText`请给 ${title} 选至少一个 OBST 面。`);
        return {...config,faces:group.faces.map((region,index) => {
            if (!validCaseBurnerFace(region)) throw Error(formatAppText`${title} 的 SURF ${index+1} 边界无效。`);
            return {obst_id:region.obst_id,face:region.face,xb:region.xb.slice()};
        })};
    });
}

function* randomFloorBurnerPositions(group, plan) {
    const {domain, ijk, cell_size:spacing} = plan;
    const cells = [group.width, group.depth, group.height].map((value,i) => Math.floor(value / spacing[i] + .5));
    if (!cells.every(value => Number.isFinite(value) && value > 0) || cells[0] * cells[1] < 2) {
        throw Error(formatAppText('火源宽、深、高须为正数，网格化后底面至少覆盖两个单元。请检查尺寸或加密网格。'));
    }
    const indices = xb => xb.map((value,i) => Math.round((value - domain[i & ~1]) / spacing[i >> 1]));
    const geometry = boxes.map(box => ({kind:box.kind, xb:indices(box.xb)}));
    const floors = new Map();
    for (const {kind,xb} of geometry) {
        if (kind === 'floor' && xb[5] + cells[2] < ijk[2]) {
            if (!floors.has(xb[5])) floors.set(xb[5], []);
            floors.get(xb[5]).push(xb);
        }
    }
    const occupied = plan.burners.filter(row => row.block_xb).map(row => {
        const block = indices(row.block_xb);
        block[5] += 1; // Preserve a gas cell above the existing burner as well.
        return block;
    });
    for (const burner of plan.burners) {
        for (const face of burner.faces) {
            const gas = face.ijxb.slice();
            gas[face.face] += face.face % 2 ? 1 : -1;
            occupied.push(gas);
        }
    }
    const overlapsXY = (box, rect) => [0,2].every(i => box[i] === box[i+1] ?
        rect[i] < box[i] && box[i] < rect[i+1] :
        Math.max(rect[i],box[i]) < Math.min(rect[i+1],box[i+1]));
    const zones = [];
    let total = 0;
    for (const [z,slabs] of floors) {
        const [width,depth,height] = cells;
        const x0 = slabs.reduce((min,slab) => Math.min(min,slab[0]), ijk[0]);
        const x1 = slabs.reduce((max,slab) => Math.max(max,slab[1]), 0);
        const y0 = slabs.reduce((min,slab) => Math.min(min,slab[2]), ijk[1]);
        const y1 = slabs.reduce((max,slab) => Math.max(max,slab[3]), 0);
        // Reserve one gas cell between the burner and any horizontal domain edge.
        const x = Math.max(1,x0), y = Math.max(1,y0);
        const nx = Math.min(ijk[0]-1,x1) - width - x + 1;
        const ny = Math.min(ijk[1]-1,y1) - depth - y + 1;
        if (nx <= 0 || ny <= 0) continue;
        const blocked = [...geometry.map(box => box.xb), ...occupied]
            .filter(box => box[4] < z+height+1 && box[5] > z);
        zones.push({z,slabs,x,y,nx,count:nx*ny,start:total,blocked});
        total += nx*ny;
    }
    if (!total) return;
    const start = Math.floor(Math.random() * total);
    const direction = Math.random() < .5 ? 1 : -1;
    for (let offset = 0; offset < total; offset++) {
        const index = (start + direction*offset + total) % total;
        const zone = zones.find(item => index >= item.start && index < item.start+item.count);
        const local = index-zone.start;
        const x = zone.x+local%zone.nx, y = zone.y+Math.floor(local/zone.nx);
        const [width,depth] = cells;
        const rect = [x,x+width,y,y+depth];
        if (zone.blocked.some(box => overlapsXY(box,rect))) continue;
        const supporting = zone.slabs.filter(box => overlapsXY(box,rect));
        // Adjacent floor OBSTs may jointly support the full footprint.
        let covered = true;
        for (let i=x; covered && i<x+width; i++) {
            for (let j=y; covered && j<y+depth; j++) {
                covered = supporting.some(box => box[0]<=i && i<box[1] && box[2]<=j && j<box[3]);
            }
        }
        if (covered) {
            yield [domain[0] + (x+width/2)*spacing[0], domain[2] + (y+depth/2)*spacing[1],
                domain[4] + zone.z*spacing[2]];
        }
    }
}

async function randomizeCaseBurner() {
    if (busy || !active) return;
    const label = get('caseRandomBurnerStatus');
    label.hidden = false;
    const count = scenario.burnerGroups.length;
    if (count >= 20) {
        status.textContent = label.textContent = formatAppText('当前工况已有 20 个燃烧器，已达到数量上限。');
        return;
    }
    const candidate = newCaseBurner(`BURNER${count+1}`, {mode:'block'});
    const button = get('caseRandomBurner'), confirm = get('confirm');
    const wasDisabled = confirm.disabled;
    busy = button.disabled = confirm.disabled = true;
    label.textContent = formatAppText('正在查找尺寸合适、无遮挡的地面位置。');
    try {
        const settings = caseSettings();
        const plan = await post('case-preview',settings);
        const xyz = randomFloorBurnerPositions(candidate,plan).next().value;
        if (!xyz) throw Error(formatAppText('没有找到可容纳默认尺寸燃烧器的地面。可用「添加 BURNER」手动设置尺寸和位置。'));
        candidate.xyz = xyz;
        const groups = [...scenario.burnerGroups, candidate];
        const preview = await post('case-preview',{...settings,burners:caseBurnerSettings(groups)});
        if (!active || JSON.stringify(caseSettings()) !== JSON.stringify(settings)) {
            throw Error(formatAppText('布置期间工况已变化，请再点一次「随机新增着火点」。'));
        }
        scenario.burnerGroups.push(candidate);
        const [x,y,z] = xyz.map(number => Number(number.toFixed(3)));
        scenario.burnerPreview = preview;
        selectCaseBurner(candidate.name);
        label.textContent = formatAppText`${caseBurnerTitle(candidate)} · 已在地面（${x}, ${y}, ${z}）m 新增独立燃烧器。`;
        status.textContent = label.textContent;
    } catch (error) {
        label.textContent = error.message;
        status.textContent = error.message;
    } finally {
        busy = button.disabled = false;
        confirm.disabled = wasDisabled;
    }
}

function syncCaseBurnerSummary(plan) {
    scenario.burnerPreview=plan;
    const group=selectedCaseBurner();
    const burner=plan?.burners?.[scenario.burnerGroups.indexOf(group)];
    const target=get('caseBurnerSummary');
    if (burner?.area_m2 && Number.isFinite(burner.hrrpua_kw_m2))
        target.textContent=`网格化总面积 ${Number(burner.area_m2.toFixed(4))} m² · HRRPUA ${Number(burner.hrrpua_kw_m2.toFixed(2))} kW/m²`;
    else target.textContent = group?.mode === 'surface' ? formatAppText('点击三维视图选面。整面默认选中，可在 SURF 条目下缩小燃烧区域。') : '';
}

function caseBurnerShapes() {
    const surfaces=[];
    const blocks=[];
    for (const [i,group] of scenario.burnerGroups.entries()) {
        const color = burnerPalette[i % burnerPalette.length];
        const selected=group.name===scenario.burnerName;
        const actual=scenario.burnerPreview?.burners?.[i];
        if (group.mode==='surface') {
            for (const [k,region] of group.faces.entries()) if (validCaseBurnerFace(region)) {
                const snapped=actual?.faces?.[k];
                surfaces.push({xb:snapped?.xb || region.xb,face:region.face,rgb:color,selected:selected && k===group.selectedFace});
            }
        } else {
            const xb=actual?.block_xb || clearBurnerDraftBox(group);
            if (!xb) continue;
            const top=actual?.faces?.[0]?.xb || actual?.xb || [xb[0],xb[1],xb[2],xb[3],xb[5],xb[5]];
            blocks.push({xb,rgb:color,selected});
            surfaces.push({xb:top,face:5,rgb:color,selected});
        }
    }
    return {surfaces,blocks};
}

function caseBurnerTriangles(regions) {
    const vertices=[];
    for (const region of regions) {
        const [x0,x1,y0,y1,z0,z1]=region.xb;
        const points=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]];
        const rgb=region.rgb.map(value => region.selected ? (value+80)*.76/255 : value*.76/255);
        for (const index of [0,1,2,0,2,3]) vertices.push(...points[faces[region.face][index]],...rgb);
    }
    return new Float32Array(vertices);
}

function caseBurnerEdges(regions) {
    return combineVertices(...regions.map(zone => coloredEdges([zone],zone.rgb.map(value=>value/255))));
}

function caseBurnerNote() {
    if (!scenario.pickBurner) return '网格轮廓 · 青色切面 · 高亮燃烧面';
    if (selectedCaseBurner()?.mode==='block') return formatAppText('单击可见的水平顶面，放置燃烧器。');
    return formatAppText('单击可见的 OBST 面加入当前 BURNER。可连续选择多个面。');
}

function pickCaseBurner(event) {
    const burner=selectedCaseBurner();
    if (!scenario.pickBurner || !burner) return;
    const {ray,direction}=rayAt(event);
    let nearest=null;
    for (const item of visible) {
        const hit=intersect(ray,direction,item.xb);
        if (hit && (!nearest || hit.distance<nearest.distance-1e-7)) nearest={...hit,item};
    }
    if (!nearest || (burner.mode==='block' && nearest.face!==5)) {
        status.textContent=burner.mode==='block'?formatAppText('请单击可见的水平顶面。'):formatAppText('没有选中可见的 OBST 面。');
        return;
    }
    const {face,item}=nearest;
    if (burner.mode==='block') {
        burner.xyz=ray.map((value,i)=>Number((value+nearest.distance*direction[i]).toFixed(6)));
        burner.xyz[2]=item.xb[5];
        scenario.pickBurner=false;
        status.textContent=formatAppText`已选 ${caseBurnerTitle(burner)} 的支承面。`;
    } else {
        const existing=burner.faces.findIndex(region=>region.obst_id===item.id && region.face===face &&
            region.limits.every((value,i)=>Math.abs(value-item.xb[i])<1e-7));
        if (existing>=0) burner.selectedFace=existing;
        else {
            const xb=item.xb.slice();
            xb[face & ~1]=xb[(face & ~1)+1]=item.xb[face];
            burner.faces.push({obst_id:item.id,face,xb,limits:item.xb.slice()});
            burner.selectedFace=burner.faces.length-1;
        }
        status.textContent=`${caseBurnerTitle(burner)} · SURF ${burner.selectedFace+1} · ${item.id} · ${burnerDirections[face]}`;
    }
    renderCaseBurners();
    invalidateCaseBurners();
}
