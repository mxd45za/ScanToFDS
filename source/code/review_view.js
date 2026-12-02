function reviewUndoSnapshot() {
    const bench = review.bench;
    const state = {
        labels: review.labels, issues: review.issues, chairs: review.chairs,
        cabinetSpecs: review.cabinetSpecs, pendingLearned: review.pendingLearned,
        replacementDraft: review.replacementDraft,
        selectedId: review.selectedId,
        bench: bench ? {
            blocks: bench.blocks, updates: bench.updates, excluded: bench.excluded,
            openBoundaries: bench.openBoundaries, selected: bench.selected,
            selectedBlock: bench.selectedBlock, reasonAttempts: bench.reasonAttempts,
            reasonMessages: bench.reasonMessages, resolvedIssues: bench.resolvedIssues
        } : null
    };
    return {...structuredClone(state), regeneratedBoxes: review.regeneratedBoxes, regeneratedKey: review.regeneratedKey};
}

function updateReviewUndo() {
    const button = get('undoReview');
    if (!button || !review) return;
    const recent = review.undoStack.at(-1);
    button.disabled = !(recent || review.canUndoCommitted || review.bench?.reasonTrial || review.bench?.obstTrial ||
        review.placingId || review.missTrial);
    button.title = recent?.label ? formatAppText`撤销${recent.label}（Ctrl+Z）` :
        review.canUndoCommitted ? formatAppText('撤销上次提交和关联的学习反馈（Ctrl+Z）') : formatAppText('撤销上一步（Ctrl+Z）');
}

function rememberReviewEdit(label, before = reviewUndoSnapshot()) {
    review.undoStack.push({label, before});
    if (review.undoStack.length > 40) review.undoStack.shift();
    updateReviewUndo();
}

function restoreReviewDraft(before) {
    const {bench: stored, ...model} = before;
    Object.assign(review, model, {placingId: null, noteUndoFor: null});
    const bench = review.bench;
    if (bench && stored) {
        Object.assign(bench, stored, {reasonTrial: null, stretchedBlock: null});
        focusOpening(stored.selected);
        focusBlock(stored.selectedBlock);
        drawOpeningList();
    }
    renderReviewList({revealActive: true});
    renderReviewDetails();
    filter();
}

function recordCommittedUndo(result, preserveDraft = false) {
    if (typeof result.can_undo !== 'boolean') return;
    review.canUndoCommitted = result.can_undo;
    if (!preserveDraft) review.undoStack.length = 0;
    else if (!review.canUndoCommitted) review.undoStack = review.undoStack.filter(step => !step.server);
    else if (result.undo_recorded && review.undoStack.length) {
        review.undoStack.push({server: true});
        if (review.undoStack.length > 40) review.undoStack.shift();
    }
    updateReviewUndo();
}

async function undoReviewEdit() {
    if (!review || !active || busy) return;
    clearQueuedReasonRepair();
    if (review.placingId) {
        review.placingId = null;
        updateReviewUndo();
        showReviewStatus(formatAppText('已取消当前摆放。'));
        return;
    }
    if (review.missTrial) {
        closeMissTrial(true);
        showReviewStatus(formatAppText('已取消试放。'));
        return;
    }
    if (review.bench?.obstTrial) {
        closeObstReview(true);
        showReviewStatus(formatAppText('已取消核对。'));
        return;
    }
    const trial = review.bench?.reasonTrial;
    if (trial) {
        review.bench.reasonTrial = null;
        review.bench.reasonAttempts.delete(trial.id);
        review.bench.reasonMessages.delete(trial.id);
        renderReviewList();
        renderReviewDetails();
        filter();
        updateReviewUndo();
        showReviewStatus(formatAppText('已撤销尚未确认的试修预览。'));
        return;
    }
    const recent = review.undoStack.at(-1);
    if (recent && !recent.server) {
        review.undoStack.pop();
        restoreReviewDraft(recent.before);
        updateReviewUndo();
        showReviewStatus(formatAppText`已撤销${recent.label}。`);
        return;
    }
    if (!review.canUndoCommitted) return;
    busy = true;
    get('undoReview').disabled = true;
    const before = recent?.server ? reviewUndoSnapshot() : null;
    try {
        const result = await post('undo-review', {});
        await acceptReviewCommit(result);
        const labels = result.workbench?.seat_candidate_labels;
        if (labels && review.bench) {
            for (const candidate of review.bench.seatCandidates.values()) candidate.label = labels[candidate.id] || null;
        }
        if (before) {
            review.undoStack.pop();
            restoreReviewDraft(before);
        }
        recordCommittedUndo({can_undo: result.can_undo}, Boolean(before));
        if (review.bench) {
            if (!before) {
                review.bench.reasonAttempts.clear();
                review.bench.reasonMessages.clear();
                review.bench.resolvedIssues.clear();
                const shownOpening = openingRows().find(row => row.id === review.bench.selected?.id);
                focusOpening(shownOpening || null);
                const shownBlock = allBlocks().find(row => row.id === review.bench.selectedBlock?.id);
                focusBlock(shownBlock || null);
            }
            drawOpeningList();
            refreshBlocks();
            renderSeatCandidatePanel();
        }
        renderReviewList({revealActive: true});
        renderReviewDetails();
        filter();
        showReviewStatus(result.message || formatAppText('已撤销上次提交。'), true);
    } catch (error) {
        status.textContent = error.message;
    } finally {
        busy = false;
        updateReviewUndo();
    }
}

async function initializeReview(data) {
    const groups = new Map(data.groups.map(group => [group.id, group]));
    const owners = new Map();
    for (const group of groups.values()) {
        for (const part of group.parts) owners.set(typeof part === 'string' ? part : part.id, group.id);
    }
    boxes = boxes.map(box => ({...box, groupId: owners.get(box.id)}));
    const initialLabels = Object.entries(data.initial.labels).filter(([id, kind]) =>
        groups.has(id) && groups.get(id).kind !== kind && kind in data.classes &&
        (groups.get(id).allowed_kinds || Object.keys(data.classes)).includes(kind));
    const initialIssues = Object.entries(data.initial.issues || {}).filter(([id]) => groups.has(id));
    const restoredKinds = new Map(initialLabels);
    const restoredBlocks = data.initial.block_edits || data.workbench?.initial_block_edits || [];
    const initialCabinets = Object.entries(data.initial.cabinet_specs || {}).filter(([id]) =>
        cabinetBase(groups.get(id), restoredKinds.get(id)) || addedCabinetBase(id, restoredBlocks));
    const pendingLearned = new Set([...(data.initial.pending_learned_ids || []), ...data.initial.chairs.filter(chair =>
        chair.origin === 'learned' && groups.get(chair.replaces)?.auto_dimensions_applied).map(chair => chair.id)]);
    const missAdvice = (data.initial.miss_advice || []).filter(chair => chair?.origin === 'learned_miss' &&
        /^chair_new_\d+$/.test(chair.id) && Number.isFinite(chair.x) && Number.isFinite(chair.y));
    review = {...data, groups, hidden: new Set(), labels: restoredKinds, issues: new Map(initialIssues), chairs: new Map(),
              cabinetSpecs: new Map(initialCabinets),
              selectedId: null, placingId: null, placingTemplate: 'chair', nextId: 1, replacementDraft: null,
              regeneratedBoxes: null, regeneratedKey: null, pendingLearned, missAdvice, missTrial: null,
               undoStack: [], canUndoCommitted: Boolean(data.workbench?.can_undo), noteUndoFor: null,
               hiddenOpenings: new Set()};
    for (const pose of missAdvice) review.nextId = Math.max(review.nextId, Number(pose.id.slice(10)) + 1);
    document.title = '人工复核 · ScanToFDS';
    document.querySelector('main').classList.add('review');
    get('firePanel').hidden = true;
    get('reviewPanel').hidden = false;
    get('skipReview').hidden = false;
    get('regenerate').hidden = !data.can_regenerate;
    get('regenerate').onclick = () => submitReview(false, true);
    const undo = document.createElement('button');
    undo.id = 'undoReview';
    undo.type = 'button';
    undo.textContent = '撤销上一步';
    undo.onclick = undoReviewEdit;
    get('regenerate').before(undo);
    updateReviewUndo();
    get('confirm').textContent = data.workbench ? '确认几何并设置工况' : (data.next_fire ? '确认并选择火源' : '确认并生成 FDS');
    get('walls').onchange = () => {
        for (const group of review.groups.values()) {
            if (!shell.has(group.kind)) continue;
            if (get('walls').checked) review.hidden.delete(group.id);
            else review.hidden.add(group.id);
        }
        renderReviewList();
        filter();
    };
    get('addChair').onclick = () => startChairPlacement(`chair_new_${review.nextId}`);
    get('addStool').onclick = () => startChairPlacement(`chair_new_${review.nextId}`, 'stool');
    get('adjustChair').onclick = () => adjustRecognizedChair(review.selectedId);
    get('seatSuggestion').onclick = () => adjustRecognizedChair(review.selectedId, true);
    get('moveChair').onclick = () => startChairPlacement(seatPlacementFor(review.selectedId).chair.id, get('seatTemplate').value);
    get('turnChair').onclick = () => {
        const {chair} = seatPlacementFor(review.selectedId);
        placeChair({...chair, ...readSeatForm(), yaw_deg: (chair.yaw_deg + 90) % 360});
    };
    get('applyXY').onclick = () => {
        const {chair} = seatPlacementFor(review.selectedId);
        placeChair({...chair, ...readSeatForm()});
    };
    get('seatTemplate').onchange = event => {
        const {chair} = seatPlacementFor(review.selectedId);
        const template = event.target.value;
        setSeatFields(chair.template === template ? chair : review.seat_defaults[template]);
        status.textContent = formatAppText('点「应用尺寸和坐标」更新预览。');
    };
    const reasonSelect = get('chairReason');
    reasonSelect.replaceChildren(...Object.entries(data.addition_reasons).map(([key, title]) => new Option(title, key)));
    reasonSelect.onchange = () => {
        const placed = seatPlacementFor(review.selectedId);
        if (busy || !placed) return;
        rememberReviewEdit('座具原因修改');
        placed.chair.reason = reasonSelect.value;
        updateChairReasonHelp(reasonSelect.value);
        if (!eligibleMiss(placed.chair)) delete placed.chair.confirmed_miss;
        renderMissEvidence(placed.chair);
    };
    get('confirmMiss').onchange = event => {
        const chair = seatPlacementFor(review.selectedId)?.chair;
        if (busy || !review.training || !eligibleMiss(chair)) return;
        rememberReviewEdit('漏检确认');
        if (event.target.checked) chair.confirmed_miss = true;
        else delete chair.confirmed_miss;
    };
    get('localSeatEdit').onchange = event => {
        const placed = seatPlacementFor(review.selectedId);
        if (!busy && placed?.chair.replaces) {
            rememberReviewEdit('座具标注');
            placed.chair.reason = event.target.checked ? 'scenario_addition' : 'unsure';
        }
    };
    get('dropChair').onclick = () => {
        if (busy) return;
        const {chair} = seatPlacementFor(review.selectedId);
        const name = seatName(chair);
        rememberReviewEdit('座具移除');
        review.chairs.delete(chair.id);
        if (review.replacementDraft?.chair.id === chair.id) review.replacementDraft = null;
        review.hidden.delete(chair.id);
        selectReviewGroup(chair.replaces || null);
        status.textContent = chair.origin === 'learned_miss' ? formatAppText('已撤回补放建议。') :
            chair.origin === 'learned' ? formatAppText('已撤回尺寸建议，恢复初始几何。') :
            chair.replaces ? formatAppText('已恢复这件物体的初始几何。') : formatAppText`已撤销${name}。`;
    };
    get('classSelect').onchange = e => changeReviewClass(e.target.value);
    for (const [id, choices] of [['cabinetType', data.cabinet_types], ['cabinetMaterial', data.cabinet_materials]]) {
        const select = get(id);
        select.replaceChildren(...Object.entries(choices).map(([value, title]) => new Option(title, value)));
        select.onchange = updateCabinetSpec;
    }
    get('adoptSuggestion').onclick = () => changeReviewClass(review.groups.get(review.selectedId).suggested_kind);
    get('issueMarked').onchange = event => {
        const {selectedId, issues} = review;
        if (busy || review.bench?.reasonTrial || !review.groups.has(selectedId)) {
            event.target.checked = issues.has(selectedId);
            return;
        }
        rememberReviewEdit('问题标记');
        clearQueuedReasonRepair();
        if (review.bench) {
            review.bench.reasonAttempts.delete(selectedId);
            review.bench.reasonMessages.delete(selectedId);
            if (event.target.checked) review.bench.resolvedIssues.delete(selectedId);
        }
        if (event.target.checked) issues.set(selectedId, {reasons: ['unsure'], note: ''});
        else issues.delete(selectedId);
        renderReviewIssues(review.groups.get(selectedId));
        if (review.bench && event.target.checked) status.textContent = formatAppText('选择具体原因后，工作台会自动尝试修正。');
        if (event.target.checked && review.bench?.shapeSuggestions.some(row => row.id === selectedId)) {
            get('furnitureTools').open = true;
        }
        renderReviewList();
    };
    get('issueNote').oninput = event => {
        const issue = review.issues.get(review.selectedId);
        if (!issue || issue.note === event.target.value) return;
        if (review.noteUndoFor !== review.selectedId) {
            rememberReviewEdit('备注修改');
            review.noteUndoFor = review.selectedId;
        }
        issue.note = event.target.value;
    };
    get('issueNote').onblur = () => { review.noteUndoFor = null; };
    get('reasonTry').onclick = () => requestReasonRepair();
    get('reasonCompare').onclick = () => {
        const trial = review.bench?.reasonTrial;
        if (!trial) return;
        trial.showOriginal = !trial.showOriginal;
        renderReasonRepair(review.selectedId);
        filter();
    };
    get('reasonAccept').onclick = () => resolveReasonRepair('accepted');
    get('reasonReject').onclick = () => resolveReasonRepair('rejected');
    busy = true;
    const restored = await Promise.allSettled(data.initial.chairs.map(chair => post('chair-preview', chair)));
    for (const result of restored) {
        if (result.status !== 'fulfilled') continue;
        const placed = result.value;
        review.chairs.set(placed.chair.id, placed);
        review.nextId = Math.max(review.nextId, Number(placed.chair.id.slice(10)) + 1);
    }
    if (restored.some(result => result.status === 'rejected')) status.textContent = formatAppText('部分座具修改无法预览，保留初始几何。');
    const savedChairs = [...review.chairs.values()].map(item => item.chair)
        .filter(chair => !isLearnedSeat(chair) || !review.pendingLearned.has(chair.id));
    review.initial = {labels: Object.fromEntries(initialLabels),
                      issues: structuredClone(Object.fromEntries(initialIssues)),
                      cabinet_specs: structuredClone(Object.fromEntries(initialCabinets)),
                      chairs: savedChairs.map(chair => ({...chair}))};
    if (initialLabels.length || initialIssues.length || initialCabinets.length || savedChairs.length) get('skipReview').textContent = '保留已有修改';
    else if (pendingLearned.size) get('skipReview').textContent = '跳过新建议';
    busy = false;
    get('confirm').disabled = !active;
    renderReviewList();
    if (data.workbench) initializeBenchReview({...data.workbench,
        initial_openings:data.initial.openings ?? data.workbench.initial_openings,
        initial_excluded_walls:data.initial.excluded_walls ?? data.workbench.initial_excluded_walls,
        initial_open_boundaries:data.initial.open_boundaries ?? data.workbench.initial_open_boundaries,
        initial_block_edits:data.initial.block_edits ?? data.workbench.initial_block_edits});
}

const reviewCategoryOrder = ['floor', 'wall', 'ceiling', 'column', 'beam', 'door', 'window',
    'table', 'chair', 'sofa', 'bed', 'cabinet', 'electrical_cabinet', 'bookcase', 'computer',
    'equipment', 'board', 'support', 'clutter', 'object'];

function reviewListRow({id, label, hint = '', selected, shown, select, setShown}) {
    const row = document.createElement('div');
    row.className = 'group-row' + (selected ? ' active' : '');
    row.dataset.reviewId = id;
    const visibility = document.createElement('input');
    visibility.type = 'checkbox';
    visibility.checked = shown;
    visibility.setAttribute('aria-label', `显示 ${label}`);
    visibility.onchange = () => setShown(visibility.checked);
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-pressed', String(selected));
    button.onclick = select;
    const note = document.createElement('span');
    note.className = 'muted';
    note.textContent = hint;
    row.append(visibility, button, note);
    return row;
}

function reviewEntryKind(group) {
    const label = review.labels.get(group.id);
    if (label) return label;
    const blocks = review.bench?.blocks;
    if (!blocks?.size || !group.parts?.length) return group.kind;
    const edits = group.parts.map(part => blocks.get(typeof part === 'string' ? part : part.id));
    const kinds = new Set(edits.filter(edit => !edit?.delete).map(edit => edit?.kind || group.kind));
    return kinds.size === 1 ? kinds.values().next().value : group.kind;
}

function selectReviewOpening(row) {
    if (busy || !active) return;
    if (review.bench.selectedSeatCandidate) clearSeatCandidateFocus();
    selectReviewGroup(null);
    get('reviewItems').open = true;
    review.hiddenOpenings.delete(row.id);
    get('benchOpenings').open = true;
    if (review.bench.mode === 'cloud' || review.bench.mode === 'fill') get('benchViewModes').children[2].click();
    focusOpening(row);
    renderReviewList({revealActive: true});
    get('groupList').querySelector('.active')?.scrollIntoView({block: 'nearest'});
}

function renderReviewList({revealActive = false} = {}) {
    const list = get('groupList');
    const scroll = list.scrollTop;
    const focused = list.contains(document.activeElement) ? document.activeElement : null;
    const focusedRow = focused?.closest('.group-row')?.dataset.reviewId;
    const focusedCategory = focused?.closest('.group-category')?.dataset.kind;
    const expanded = new Set([...list.querySelectorAll('.group-category[open]')].map(section => section.dataset.kind));
    const categories = new Map();
    const addRow = (kind, row) => {
        if (!categories.has(kind)) categories.set(kind, []);
        categories.get(kind).push(row);
    };
    const entries = [...review.groups.values()];
    for (const {chair} of review.chairs.values()) {
        if (chair.replaces) continue;
        const prefix = chair.origin === 'learned_miss' ? '补放建议' : '新增';
        entries.push({id: chair.id, kind: 'chair', name: `${prefix}${seatName(chair)} ${chair.id.slice(10)}`});
    }
    if (review.bench) entries.push(...benchAddedGroups());
    for (const group of entries) {
        const kind = reviewEntryKind(group);
        const changed = kind !== group.kind;
        const label = changed ? formatAppText`${review.classes[kind] || kind}（原 ${group.name}）` : group.name;
        const cabinet = cabinetBaseFor(group.id);
        const cabinetType = cabinet && (review.cabinetSpecs.get(group.id) || cabinet).type;
        const replaced = seatPlacementFor(group.id);
        const hint = isLearnedSeat(replaced?.chair) ?
            (review.pendingLearned.has(replaced.chair.id) ? '建议待确认' : '已采用建议') :
            replaced?.chair.replaces ? (replaced.pending ? '调整中' : '已调几何') :
            review.issues.has(group.id) ?
                (review.bench?.reasonTrial?.id === group.id ? '待确认修正' :
                    review.bench?.reasonQueued?.id === group.id ? '准备试修' :
                    review.bench?.reasonAttempts.get(group.id) === activeIssueReasons(group.id) ? '待人工复核' : '有误') :
            review.bench?.resolvedIssues.has(group.id) ? '已修正' : changed ? '已修改' :
            group.suggested_kind || group.learned_dimensions || review.bench?.shapeSuggestions.some(item => item.id === group.id) ||
            review.bench?.reasonSuggestions.some(item => item.id === group.id) ? '有建议' : '';
        addRow(cabinetType === 'electrical_cabinet' ? cabinetType : kind, reviewListRow({
            id: group.id,
            label: cabinetType && cabinetType !== 'unknown' ? `${label} · ${review.cabinet_types[cabinetType]}` : label,
            hint, selected: group.id === review.selectedId, shown: !review.hidden.has(group.id),
            select: () => selectReviewGroup(group.id),
            setShown: shown => {
                if (shown) {
                    review.hidden.delete(group.id);
                    if (kind !== 'floor') get('floor').checked = false;
                } else review.hidden.add(group.id);
                updateWallsFlag();
                filter();
            }
        }));
    }
    const openings = review.bench ? openingRows() : [];
    const countsByKind = {};
    for (const opening of openings) {
        const kind = opening.kind === 'window' ? 'window' : 'door';
        const number = countsByKind[kind] = (countsByKind[kind] || 0) + 1;
        const label = openingDisplayName(opening, number);
        const hint = opening.enabled === false && review.bench.updates.has(opening.id) ? '保留实体' :
            opening.status === 'existing' ? '已有开口' : solidGlazing(opening) && !opening.force ? '玻璃实体' :
                review.bench.updates.has(opening.id) ? '已修改' : '待核对';
        addRow(kind, reviewListRow({id: opening.id, label, hint,
            selected: review.selectedId === null && opening.id === review.bench.selected?.id,
            shown: !review.hiddenOpenings.has(opening.id), select: () => selectReviewOpening(opening),
            setShown: shown => {
                if (shown) review.hiddenOpenings.delete(opening.id);
                else review.hiddenOpenings.add(opening.id);
                filter();
            }
        }));
    }
    const fragment = document.createDocumentFragment();
    for (const kind of new Set([...reviewCategoryOrder, ...categories.keys()])) {
        const rows = categories.get(kind);
        if (!rows?.length) continue;
        const section = document.createElement('details');
        section.className = 'group-category';
        section.dataset.kind = kind;
        section.open = expanded.has(kind) || (revealActive && rows.some(row => row.classList.contains('active')));
        const summary = document.createElement('summary');
        summary.append(review.classes[kind] || review.cabinet_types[kind] || kind);
        const count = document.createElement('span');
        count.className = 'muted';
        count.textContent = `${rows.length} 项`;
        summary.append(count);
        section.append(summary, ...rows);
        fragment.append(section);
    }
    list.replaceChildren(fragment);
    list.scrollTop = scroll;
    if (focusedRow) {
        const row = list.querySelector(`[data-review-id="${CSS.escape(focusedRow)}"]`);
        if (row?.closest('.group-category').open) row.querySelector(focused.tagName.toLowerCase())?.focus({preventScroll: true});
    } else if (focusedCategory) {
        list.querySelector(`.group-category[data-kind="${CSS.escape(focusedCategory)}"] > summary`)?.focus({preventScroll: true});
    }
    get('groupCount').textContent = `${entries.length + openings.length} 项`;
    const pending = [...review.chairs.values()].map(item => item.chair).filter(chair =>
        isLearnedSeat(chair) && review.pendingLearned.has(chair.id));
    const sizeCount = pending.filter(chair => chair.origin === 'learned').length;
    const missCount = pending.length - sizeCount;
    const counts = [sizeCount && `${sizeCount} 件尺寸建议`, missCount && `${missCount} 件补放建议`].filter(Boolean);
    const notice = get('learnedNotice');
    notice.hidden = pending.length === 0;
    notice.textContent = pending.length ? formatAppText`已预览来自其他扫描的 ${counts.join('和')}。可逐项核对或撤回，确认后写入 FDS。` : '';
    renderMissAdvice();
    updateWallsFlag();
}

function renderMissAdvice() {
    const candidates = review.missAdvice.filter(pose => !review.chairs.has(pose.id) &&
        review.bench?.seatCandidates.get(pose.candidate_id)?.label !== 'false_positive');
    const panel = get('missAdvice');
    const trial = review.missTrial;
    panel.hidden = !candidates.length && !trial;
    get('reviewUnknownEmpty').hidden = Boolean(candidates.length || trial ||
        review.bench?.seatCandidates.size || review.bench?.seatTraining || review.bench?.obstSuggestions?.length);
    if (trial) {
        const hint = trial.points
            ? formatAppText('黄线是试放位置，黄点是对应的原始证据。请核对后决定是否补放。')
            : formatAppText('黄线是试放位置。请对照原始点云后决定是否补放。');
        panel.querySelector('p').textContent = hint + formatAppText(' 确认时提交本轮几何修改。');
        const actions = [
            [review.training ? '确认补放并提交训练' : '确认补放', () => finishMissTrial(true)],
            ...(review.training && trial.points ? [['标成误检', () => finishMissTrial(false)]] : []),
            ['取消试放', () => { closeMissTrial(true); showReviewStatus(formatAppText('已取消试放。')); }]
        ];
        get('missAdviceActions').replaceChildren(...actions.map(([label, action]) => missAdviceButton(label, action)));
        return;
    }
    panel.querySelector('p').textContent = formatAppText('疑似漏检的椅凳，需人工复核。');
    get('missAdviceActions').replaceChildren(...candidates.map(pose => missAdviceButton(
        formatAppText`试放${seatName(pose)}（${pose.x.toFixed(2)}, ${pose.y.toFixed(2)} m）`, () => tryMissAdvice(pose))));
}

function missAdviceButton(label, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.onclick = action;
    button.disabled = Boolean(review.missTrial && busy);
    return button;
}

async function tryMissAdvice(pose) {
    if (busy || !active || review.missTrial) return;
    if (review.bench?.reasonTrial || review.bench?.obstTrial || seatChangesPending()) {
        showReviewStatus(formatAppText('请先完成当前的几何调整。'));
        return;
    }
    if (review.bench?.selectedSeatCandidate) clearSeatCandidateFocus();
    selectReviewGroup(null);
    busy = true;
    try {
        const placed = await post('chair-preview', pose);
        if (!placed.boxes?.length) throw Error(formatAppText('没能生成试放几何。'));
        const candidate = review.bench?.seatCandidates.get(pose.candidate_id);
        let points = null;
        if (candidate) {
            try {
                const result = await post('seat-candidate-preview', {id:candidate.id});
                const xyz = result.evidence?.xyz || [];
                if (xyz.length) points = uploadPoints({xyz, rgb:xyz.map(() => [255,222,93])});
            } catch { /* The aligned point cloud still supports visual review. */ }
        }
        const bounds = placed.boxes.reduce((xb, box) => xb.map((edge, i) =>
            (i % 2 ? Math.max : Math.min)(edge, box.xb[i])), placed.boxes[0].xb.slice());
        const modes = ['cloud','model','overlay','fill'];
        review.missTrial = {placed, candidate, points, center:center.slice(), zoom,
            viewMode:modes.indexOf(review.bench?.mode), floor:get('floor').checked};
        center = [0,2,4].map(i => (bounds[i] + bounds[i + 1]) / 2);
        const extent = Math.max(...[0,2,4].map(i => bounds[i+1] - bounds[i]));
        zoom = Math.max(.45, Math.min(10, radius / Math.max(.70, 1.15 * extent)));
        get('floor').checked = false;
        if (review.bench) get('benchViewModes').children[2].click();
        showReviewStatus(formatAppText('正在试放，等待确认。'));
    } catch (error) {
        showReviewStatus(error.message);
    } finally {
        busy = false;
        updateReviewUndo();
        renderMissAdvice();
        filter();
    }
}

function closeMissTrial(restoreView) {
    const trial = review.missTrial;
    review.missTrial = null;
    if (restoreView && trial) {
        center = trial.center;
        zoom = trial.zoom;
        get('floor').checked = trial.floor;
        if (trial.viewMode >= 0) get('benchViewModes').children[trial.viewMode]?.click();
    }
    updateReviewUndo();
    renderMissAdvice();
    filter();
}

async function finishMissTrial(accept) {
    const trial = review.missTrial;
    if (!trial || !active || busy) return;
    const training = review.training;
    if (!accept && (!training || !trial.points || !trial.candidate)) return;
    if (accept && (review.bench?.reasonTrial || seatChangesPending())) {
        showReviewStatus(formatAppText('请先完成或撤销当前未确认的几何调整。'));
        return;
    }
    busy = true;
    renderMissAdvice();
    try {
        if (accept) {
            const edits = collectReviewEdits();
            const {origin, ...pose} = trial.placed.chair;
            pose.reason = 'missed_detection';
            if (training) pose.confirmed_miss = true;
            edits.chairs.push(pose);
            showReviewStatus(formatAppText('正在核对并提交本轮几何修改…'));
            const result = await post('regenerate', edits);
            await acceptReviewCommit(result, edits);
            recordCommittedUndo(result);
            closeMissTrial(false);
            const receipt = result.missed_seat_feedback;
            const recorded = receipt?.accepted?.includes(pose.id);
            const reason = receipt?.skipped?.[pose.id] || receipt?.error || formatAppText('没有足够的原始点云证据。');
            busy = false;
            selectReviewGroup(pose.id);
            showReviewStatus(training
                ? (recorded ? formatAppText('已确认补放，原始点云样本已收入漏检模型。') : formatAppText`已确认补放到当前场景。训练未收录：${reason}`)
                : formatAppText('已确认补放到当前场景。'), true);
        } else {
            const result = await post('seat-candidate-label', {id:trial.candidate.id,label:'false_positive'});
            trial.candidate.label = result.label;
            if (result.training) review.bench.seatTraining = result.training;
            recordCommittedUndo(result, true);
            closeMissTrial(true);
            showReviewStatus(formatAppText('已保存误检标注。座椅验证模型下次训练时会使用这条样本。'), true);
            renderSeatCandidatePanel();
        }
    } catch (error) {
        showReviewStatus(error.message);
    } finally {
        busy = false;
        renderMissAdvice();
    }
}

function updateWallsFlag() {
    const shellGroups = [...review.groups.values()].filter(group => shell.has(group.kind));
    const shown = shellGroups.filter(group => !review.hidden.has(group.id)).length;
    get('walls').checked = shown > 0 && shown === shellGroups.length;
    get('walls').indeterminate = shown > 0 && shown < shellGroups.length;
}

function reviewFilter() {
    const edits = [...review.chairs.values()];
    const replacedGroups = new Set(edits.map(({chair}) => chair.replaces).filter(Boolean));
    const manual = edits.flatMap(({chair, boxes}) => boxes.map(box => ({...box, groupId: chair.replaces || chair.id})));
    const regenerated = review.regeneratedBoxes && review.regeneratedKey === geometryKey();
    const current = regenerated ? review.regeneratedBoxes :
        [...boxes.filter(box => !replacedGroups.has(box.groupId)), ...manual];
    const trial = review.bench?.reasonTrial;
    const repairing = trial && trial.id === review.selectedId && !trial.showOriginal && trial.key === geometryKey();
    const preview = repairing ? trial.boxes : review.bench ? benchDraftBoxes(current, regenerated) : current;
    visible = preview.filter(item => !review.hidden.has(item.groupId) && !review.bench?.excluded.has(item.groupId) &&
        (!get('floor').checked || item.kind === 'floor'));
    const highlight = visible.filter(item => item.groupId && item.groupId === review.selectedId);
    const painted = visible.map(item => item.groupId && item.groupId === review.selectedId ? {...item, rgb: [255, 222, 96]} : item);
    if (review.bench) {
        if (trial?.id === review.selectedId) renderReasonRepair(review.selectedId);
        paintBenchReview(highlight, painted, repairing);
        render();
        return;
    }
    paintScene(painted,visible);
    renderer.upload(2, geometry([], false));
    renderer.upload(3, geometry([...highlight, ...(review.missTrial?.placed.boxes || [])], true, [1, .77, .25]));
    render();
}

function selectReviewGroup(id) {
    if (busy) return;
    if (id !== review.selectedId) clearQueuedReasonRepair();
    if (id && review.bench?.selectedSeatCandidate) clearSeatCandidateFocus();
    review.selectedId = id;
    review.placingId = null;
    updateReviewUndo();
    status.textContent = '';
    if (id) {
        get('reviewItems').open = true;
        if (review.bench?.obstTrial) closeObstReview(true);
        review.hidden.delete(id);
        if (review.groups.get(id)?.kind !== 'floor') get('floor').checked = false;
        if (review.bench?.selected) {
            focusOpening(null);
            drawOpeningList();
        }
    }
    if (review.bench) clearStaleBlockSelection(id);
    renderReviewList({revealActive: true});
    renderReviewDetails();
    filter();
    get('groupList').querySelector('.active')?.scrollIntoView({block: 'nearest'});
}

function changeReviewClass(kind) {
    if (!active || busy) return;
    const {selectedId, labels, groups} = review;
    const group = groups.get(selectedId);
    if (!group || kind === (labels.get(selectedId) || group.kind)) return;
    rememberReviewEdit('类别修改');
    if (kind === group.kind) labels.delete(selectedId);
    else labels.set(selectedId, kind);
    if (!cabinetBase(groups.get(selectedId), kind)) review.cabinetSpecs.delete(selectedId);
    renderReviewList({revealActive: true});
    renderReviewDetails();
    filter();
    status.textContent = labels.has(selectedId) ? formatAppText('类别修改已记录。') : formatAppText('已恢复原类别。');
}

function cabinetBase(group, kind = group?.kind) {
    if (!group || !['cabinet', 'bookcase'].includes(kind)) return null;
    if (group.cabinet_spec && kind === group.kind) return group.cabinet_spec;
    return {type:'unknown', material:'auto', suggested_type:kind === 'bookcase' ? 'bookcase' : null};
}

function addedCabinetBase(id, blocks) {
    if (!/^user_(obst|group)_\d{1,10}$/.test(id)) return null;
    const members = [...blocks].filter(row => !row.delete && (row.group_id || row.id) === id);
    if (!members.length || members.some(row => !cabinetBase(row) || !cabinetBase(row, row.group_kind))) return null;
    return {type:'unknown', material:'auto'};
}

function cabinetBaseFor(id) {
    const group = review.groups.get(id);
    return group ? cabinetBase(group, review.labels.get(id)) :
        addedCabinetBase(id, review.bench?.blocks.values() || []);
}

function cabinetDraftEdits() {
    return [...review.cabinetSpecs].filter(([id]) => cabinetBaseFor(id));
}

function updateCabinetSpec() {
    if (!active || busy) return;
    const id = review.selectedId;
    const base = cabinetBaseFor(id);
    if (!base) return;
    const spec = {type:get('cabinetType').value, material:get('cabinetMaterial').value};
    const previous = review.cabinetSpecs.get(id) || base;
    if (previous.type === spec.type && previous.material === spec.material) return;
    rememberReviewEdit('柜体属性修改');
    if (spec.type === base.type && spec.material === base.material) review.cabinetSpecs.delete(id);
    else review.cabinetSpecs.set(id, spec);
    renderReviewList({revealActive: true});
    renderReviewDetails();
    status.textContent = formatAppText('柜体用途和导热材料已记录。');
}

function renderCabinetSpec(group, material) {
    const base = cabinetBaseFor(group.id);
    if (!base) return false;
    get('cabinetOptions').hidden = false;
    const edit = review.cabinetSpecs.get(group.id);
    const spec = edit || base;
    get('cabinetType').value = spec.type;
    get('cabinetMaterial').value = spec.material;
    const suggestion = review.cabinet_types[base.suggested_type];
    get('cabinetHint').textContent = spec.type === 'unknown' && suggestion ?
        formatAppText`AI 候选：${suggestion}。请对照点云或设备资料确认用途。` :
        formatAppText('柜体按外部尺寸建模。结合铭牌或设备资料确认用途和材料。');
    if (!edit && material) {
        renderMaterial(material);
    } else {
        const profile = spec.material === 'auto' ? 'UNKNOWN' : spec.material;
        const summary = profile === 'UNKNOWN' ? formatAppText('材料待确认，导出保留几何占位') :
            formatAppText`${review.cabinet_materials[profile]}参考物性，导热方式和厚度在工况页复核`;
        renderMaterial({summary});
    }
    return true;
}

function seatPlacementFor(id) {
    if (!id) return null;
    if (review.replacementDraft?.chair.replaces === id || review.replacementDraft?.chair.id === id) {
        return review.replacementDraft;
    }
    return review.chairs.get(id) || [...review.chairs.values()].find(({chair}) => chair.replaces === id) || null;
}

function renderReviewDetails() {
    if (review.bench) {
        renderFurnitureTools();
        refreshBlocks();
    }
    const group = review.groups.get(review.selectedId);
    const placed = seatPlacementFor(review.selectedId);
    get('classControl').hidden = !group || Boolean(placed);
    get('chairOptions').hidden = !placed;
    get('cabinetOptions').hidden = true;
    get('adoptSuggestion').hidden = true;
    get('adjustChair').hidden = !group?.edit_pose || Boolean(placed) ||
        (review.labels.get(review.selectedId) || group?.kind) !== 'chair';
    get('seatSuggestion').hidden = !group?.edit_pose || !group.learned_dimensions || placed?.chair.origin === 'learned' ||
        (review.labels.get(review.selectedId) || group?.kind) !== 'chair';
    renderReviewIssues(group, Boolean(placed?.chair.replaces));
    const name = get('detailName');
    const learnedStatus = get('learnedSeatStatus');
    learnedStatus.hidden = !isLearnedSeat(placed?.chair);
    if (learnedStatus.hidden) learnedStatus.textContent = '';
    else {
        const what = placed.chair.origin === 'learned_miss' ? '补放' : '尺寸调整';
        learnedStatus.textContent = review.pendingLearned.has(placed.chair.id) ?
            formatAppText`根据其他扫描中的更正，程序建议${what}。请对照原点云核对。` : formatAppText`当前几何采用了来自其他扫描的${what}建议。`;
    }
    if (!group && !placed) {
        const added = review.bench && benchAddedGroups().find(item => item.id === review.selectedId);
        if (added) {
            name.textContent = added.name;
            if (!renderCabinetSpec(added, null)) {
                renderMaterial({summary: formatAppText('材料按部件类别配置。请在「校正所选物品的 OBST」核对。')});
            }
            return;
        }
        name.textContent = '尚未选中物体';
        renderMaterial({summary: formatAppText('点选物体可查看材料和部件。')});
        return;
    }
    if (placed) {
        const {chair} = placed;
        const prefix = chair.origin === 'learned_miss' ? '补放建议' : '新增';
        name.textContent = chair.replaces ? `${group.name} · 几何调整` : `${prefix}${seatName(chair)} ${chair.id.slice(10)}`;
        setSeatFields(chair);
        const actual = seatActual(placed);
        const legs = actual?.leg_count ? ` · ${actual.leg_count === 1 ? '单支柱' : actual.leg_count + ' 条腿'}` : '';
        get('seatActual').textContent = actual ?
            `网格实际尺寸 宽 ${actual.width_m.toFixed(2)} · 深 ${actual.depth_m.toFixed(2)} · 座高 ${actual.seat_height_m.toFixed(2)} · 总高 ${actual.total_height_m.toFixed(2)} m${legs}` :
            formatAppText('调整尺寸或位置，直到通过几何检查。');
        get('chairX').value = Number(chair.x.toFixed(4));
        get('chairY').value = Number(chair.y.toFixed(4));
        get('chairPose').textContent = `底部 Z ${chair.z.toFixed(3)} m · 方向 ${chair.yaw_deg}°`;
        get('chairReason').value = chair.reason || 'unsure';
        get('chairReasonLabel').hidden = Boolean(chair.replaces);
        get('chairReasonHelp').hidden = Boolean(chair.replaces);
        renderMissEvidence(chair);
        get('localSeatEditLabel').hidden = !review.training || !chair.replaces;
        get('localSeatEdit').checked = chair.reason === 'scenario_addition';
        get('dropChair').textContent = chair.origin === 'learned_miss' ? '撤回补放建议' :
            chair.origin === 'learned' ? '撤回尺寸建议' : chair.replaces ? '撤销几何调整' : '撤销摆放';
        updateChairReasonHelp(chair.reason);
        renderMaterial(placed.material || review.chair_material);
        return;
    }
    name.textContent = group.name;
    const {classes, labels} = review;
    const current = labels.get(group.id) || group.kind;
    const kinds = [...new Set([group.kind, ...(group.allowed_kinds || Object.keys(classes))])];
    const options = kinds.map(kind => new Option(classes[kind] || group.name, kind));
    const select = get('classSelect');
    select.replaceChildren(...options);
    select.value = current;
    get('classControl').hidden = options.length <= 1;
    const suggestion = group.suggested_kind;
    if (suggestion && suggestion !== current && kinds.includes(suggestion)) {
        get('adoptSuggestion').textContent = formatAppText`采用历史反馈建议：${classes[suggestion]}`;
        get('adoptSuggestion').hidden = false;
    }
    const material = current === group.kind ? group.material : group.materials_by_kind?.[current];
    if (!renderCabinetSpec(group, material)) {
        renderMaterial(material || {summary: current === group.kind ? '暂无材料信息' : formatAppText('确认后按新类别重配材料。')});
    }
}

function seatName(chair) {
    return chair.template === 'stool' ? '凳子' : '椅子';
}

function isLearnedSeat(chair) {
    return chair?.origin === 'learned' || chair?.origin === 'learned_miss';
}

function eligibleMiss(chair) {
    return chair && !chair.replaces && !isLearnedSeat(chair) &&
        ['missed_detection', 'count_low'].includes(chair.reason);
}

function renderMissEvidence(chair) {
    const show = Boolean(review.training && eligibleMiss(chair));
    get('confirmMissLabel').hidden = !show;
    get('confirmMiss').checked = show && chair.confirmed_miss === true;
}

function setSeatFields(chair) {
    const template = chair.template || 'chair';
    const dims = {...review.seat_defaults[template], ...chair};
    get('seatTemplate').value = template;
    get('seatWidth').value = dims.width_m;
    get('seatDepth').value = dims.depth_m;
    get('seatHeight').value = dims.seat_height_m;
    get('seatTotal').value = dims.total_height_m;
    get('seatTotalLabel').hidden = template === 'stool';
    get('seatTotal').disabled = template === 'stool';
}

function readSeatFields() {
    const template = get('seatTemplate').value;
    const seatHeight = get('seatHeight').valueAsNumber;
    return {template, width_m: get('seatWidth').valueAsNumber, depth_m: get('seatDepth').valueAsNumber,
            seat_height_m: seatHeight, total_height_m: template === 'stool' ? seatHeight : get('seatTotal').valueAsNumber};
}

function readSeatForm() {
    return {...readSeatFields(), x: get('chairX').valueAsNumber, y: get('chairY').valueAsNumber};
}

function seatActual(placed) {
    if (placed.actual) return placed.actual;
    const seat = placed.boxes.find(box => box.role === 'manual_seat');
    if (!seat) return null;
    const {chair} = placed;
    const x = seat.xb[1] - seat.xb[0], y = seat.xb[3] - seat.xb[2];
    const swap = chair.yaw_deg % 180 !== 0;
    return {width_m: swap ? y : x, depth_m: swap ? x : y, seat_height_m: seat.xb[5] - chair.z,
            total_height_m: Math.max(...placed.boxes.map(box => box.xb[5])) - chair.z};
}

function seatChangesPending() {
    if (review.replacementDraft) return true;
    const chair = seatPlacementFor(review.selectedId)?.chair;
    if (!chair) return false;
    const draft = readSeatForm();
    return Object.entries(draft).some(([key, value]) => typeof value === 'number' ?
        !Number.isFinite(value) || !Number.isFinite(chair[key]) || Math.abs(chair[key] - value) > 0.00005001 : chair[key] !== value);
}

function renderReviewIssues(group, originalHints = Boolean(seatPlacementFor(review.selectedId)?.chair.replaces)) {
    const diagnostics = Array.isArray(group?.diagnostics) ? group.diagnostics : [];
    const hints = diagnostics.map(item => typeof item === 'string' ? item : item?.message).filter(Boolean);
    get('diagnostics').hidden = !hints.length;
    get('diagnostics').querySelector('p').textContent = originalHints ? '初始几何检查提示' : '程序检查提示';
    get('diagnosticItems').replaceChildren(...hints.map(hint => {
        const item = document.createElement('li');
        item.textContent = originalHints ? hint.replace(/^当前几何/, '初始几何') : hint;
        return item;
    }));
    get('issueControl').hidden = !group;
    const issue = review.issues.get(group?.id);
    get('issueMarked').checked = Boolean(issue);
    get('issueFields').hidden = !issue;
    renderReasonRepair(group?.id);
    if (!issue) return;
    if (review.bench) {
        get('issueFields').querySelector('p').textContent =
            formatAppText('勾选具体原因后自动试修，可多选。选择「暂不确定」只标记问题。');
    }
    get('issueNote').value = issue.note;
    const reasons = Object.entries(review.issue_reasons).map(([reason, title]) => {
        const label = document.createElement('label');
        const check = document.createElement('input');
        if (review.bench && issueRepairRules[reason]) label.title = issueRepairRules[reason];
        check.type = 'checkbox';
        check.value = reason;
        check.checked = issue.reasons.includes(reason);
        check.disabled = Boolean(review.bench?.reasonWorking || review.bench?.reasonTrial);
        check.onchange = () => {
            if (busy || review.bench?.reasonTrial) {
                check.checked = issue.reasons.includes(reason);
                return;
            }
            rememberReviewEdit('问题原因修改');
            const updated = new Set(issue.reasons);
            if (check.checked) {
                if (reason === 'unsure') updated.clear();
                else updated.delete('unsure');
                updated.add(reason);
            } else updated.delete(reason);
            issue.reasons = updated.size ? [...updated] : ['unsure'];
            review.bench?.reasonAttempts.delete(group.id);
            review.bench?.reasonMessages.delete(group.id);
            for (const input of get('issueReasons').querySelectorAll('input')) {
                input.checked = issue.reasons.includes(input.value);
            }
            queueReasonRepair(group.id);
            renderReviewList();
        };
        label.append(check, document.createTextNode(title));
        return label;
    });
    get('issueReasons').replaceChildren(...reasons);
}

function updateChairReasonHelp(reason) {
    const fromScan = reason === 'missed_detection' || reason === 'count_low';
    get('chairReasonHelp').textContent = fromScan ?
        (review.training ? formatAppText('核对原点云后，勾选确有这件物体。学习还需要实测点支持。') : formatAppText('请对照原点云核对漏检原因。')) :
        formatAppText('摆放位置会写入 FDS。原因可以稍后再补。');
}

function renderMaterial(material) {
    get('materialSummary').textContent = typeof material === 'string' ? material : material.summary || '暂无材料信息';
    const details = document.createDocumentFragment();
    for (const part of material.parts || []) {
        const line = document.createElement('p');
        const title = document.createElement('strong');
        title.textContent = `${part.name || '部件'}${part.count ? ` ×${part.count}` : ''} · ${part.material || '材料待定'}`;
        const value = (label, input, unit) => Number.isFinite(input) ? `${label} ${input} ${unit}` :
            typeof input === 'string' && input ? `${label} ${input}` : '';
        const fields = [value('密度', part.density, 'kg/m³'),
                        value('比热', part.specific_heat, 'kJ/(kg·K)'),
                        value('导热率', part.conductivity, 'W/(m·K)'),
                        part.pyrolysis ? '有热解参数' : ''].filter(Boolean);
        line.append(title);
        if (fields.length) line.append(document.createElement('br'), fields.join(' · '));
        details.append(line);
    }
    if (material.sample_notes) {
        const notes = document.createElement('p');
        notes.className = 'muted';
        notes.textContent = material.sample_notes;
        details.append(notes);
    }
    get('materialParts').replaceChildren(details);
}

function startChairPlacement(id, template = 'chair') {
    if (!active || busy) return;
    review.placingId = id;
    review.placingTemplate = template;
    updateReviewUndo();
    status.textContent = formatAppText`在地面上点击${seatName({template})}的中心。按 Esc 退出摆放。`;
}

async function adjustRecognizedChair(groupId, useSuggestion = false) {
    if (!active || busy) return;
    const group = review.groups.get(groupId);
    if (!group?.edit_pose || (review.labels.get(groupId) || group.kind) !== 'chair') return;
    if (review.replacementDraft && review.replacementDraft.chair.replaces !== groupId) {
        status.textContent = formatAppText('请先完成或撤销另一件椅凳的调整。');
        return;
    }
    const before = reviewUndoSnapshot();
    const existing = seatPlacementFor(groupId)?.chair;
    const suggestion = useSuggestion ? (group.learned_dimensions || {}) : {};
    const chosen = {...(existing || group.edit_pose), ...suggestion};
    const pose = {...review.seat_defaults[chosen.template || 'chair'], yaw_deg: 0, reason: 'unsure', ...chosen,
                  id: existing?.id || `chair_new_${review.nextId++}`, replaces: groupId};
    if (useSuggestion) pose.origin = 'learned';
    if (!existing) {
        review.replacementDraft = {chair: pose, boxes: [], pending: true};
        renderReviewDetails();
        renderReviewList();
    }
    const applied = await placeChair(pose, useSuggestion, before);
    if (!applied && !existing && review.replacementDraft?.chair.id === pose.id) {
        rememberReviewEdit('开始座具调整', before);
    }
    if (applied && useSuggestion) {
        review.pendingLearned.add(pose.id);
        renderReviewDetails();
        renderReviewList();
    }
}

window.addEventListener('keydown', event => {
    if (event.key === 'Escape' && review?.placingId && !busy) {
        review.placingId = null;
        updateReviewUndo();
        status.textContent = formatAppText('已退出摆放。');
    }
    if (event.defaultPrevented || event.repeat || !(event.ctrlKey || event.metaKey) || event.shiftKey ||
            event.altKey || event.key.toLowerCase() !== 'z' || !review || !active || busy ||
            event.target?.closest?.('textarea, input:not([type=checkbox]):not([type=radio]), [contenteditable=true]')) return;
    if (!review.placingId && get('undoReview').disabled) return;
    event.preventDefault();
    undoReviewEdit();
});

async function placeChair(pose, useSuggestion = false, before = null) {
    if (!active || busy) return false;
    if (!Number.isFinite(pose.x) || !Number.isFinite(pose.y)) {
        status.textContent = formatAppText('请输入有效的 X 和 Y 坐标。');
        return false;
    }
    if (![pose.width_m, pose.depth_m, pose.seat_height_m, pose.total_height_m].every(Number.isFinite)) {
        status.textContent = formatAppText('请输入完整的座具尺寸。');
        return false;
    }
    if (pose.origin === 'learned' && !useSuggestion) {
        const prior = seatPlacementFor(pose.replaces)?.chair;
        const changed = prior && (pose.template !== prior.template ||
            ['width_m', 'depth_m', 'seat_height_m', 'total_height_m'].some(key => Math.abs(pose[key] - prior[key]) > 0.00005));
        if (changed) {
            pose = {...pose};
            delete pose.origin;
        }
    }
    if (pose.confirmed_miss) {
        const prior = seatPlacementFor(pose.id)?.chair;
        const changed = prior && (pose.template !== prior.template || pose.yaw_deg !== prior.yaw_deg ||
            ['x', 'y', 'z', 'width_m', 'depth_m', 'seat_height_m', 'total_height_m'].some(key => Math.abs(pose[key] - prior[key]) > 0.00005));
        if (changed || !eligibleMiss(pose)) {
            pose = {...pose};
            delete pose.confirmed_miss;
        }
    }
    busy = true;
    let placed;
    try {
        placed = await post('chair-preview', pose);
    } catch (error) {
        status.textContent = error.message;
        return false;
    } finally {
        busy = false;
    }
    if (!active) return false;
    rememberReviewEdit('座具调整', before || reviewUndoSnapshot());
    review.nextId = Math.max(review.nextId, Number(placed.chair.id.slice(10)) + 1);
    if (review.replacementDraft?.chair.id === placed.chair.id) review.replacementDraft = null;
    review.chairs.set(placed.chair.id, placed);
    if (placed.chair.replaces && placed.chair.origin !== 'learned' && !review.issues.has(placed.chair.replaces)) {
        review.issues.set(placed.chair.replaces, {reasons: ['unsure'], note: ''});
    }
    selectReviewGroup(placed.chair.replaces || placed.chair.id);
    status.textContent = placed.chair.replaces ? formatAppText('几何已更新。提交修改后可重新检查。') :
        formatAppText`${seatName(placed.chair)}已按计算网格摆放。`;
    return true;
}

async function reviewPick(event) {
    const {ray, direction} = rayAt(event);
    const placement = review.placingId;
    const candidates = placement ? boxes.filter(item => item.kind === 'floor') : visible;
    let nearest = null;
    for (const item of candidates) {
        const hit = intersect(ray, direction, item.xb);
        if (hit && (!placement || hit.face === 5) && (!nearest || hit.distance < nearest.distance)) {
            nearest = {...hit, item};
        }
    }
    if (!placement) {
        if (nearest?.item.groupId) selectReviewGroup(nearest.item.groupId);
        return;
    }
    if (!nearest) {
        status.textContent = formatAppText('请选择地面的顶面。');
        return;
    }
    const [x, y] = ray.map((value, i) => value + nearest.distance * direction[i]);
    const z = nearest.item.xb[5];
    const previous = seatPlacementFor(placement)?.chair;
    const draft = previous ? {...previous, ...readSeatFields()} :
        {...review.seat_defaults[review.placingTemplate], yaw_deg: 0, reason: 'unsure'};
    await placeChair({...draft, id: placement, x, y, z});
}

function geometryKey() {
    const bench = review.bench ? benchGeometry() : null;
    return JSON.stringify([[...review.labels], [...review.chairs.values()].map(item => item.chair),
        cabinetDraftEdits(), bench]);
}

function regeneratedPreview(result) {
    const rebuilt = result?.rebuild?.boxes;
    if (!Array.isArray(rebuilt) || !rebuilt.length) return null;
    const placements = new Map([...review.chairs.values()].map(({chair}) => [chair.id, chair.replaces || chair.id]));
    const originalGroups = new Map(boxes.map(box => [box.id, box.groupId]));
    const rebuiltBoxes = rebuilt.map(box => ({...box,
        groupId: box.groupId || box.group_id || placements.get(box.placementId || box.placement_id) || originalGroups.get(box.id)}));
    return review.bench || rebuiltBoxes.every(box => review.groups.has(box.groupId) || review.chairs.has(box.groupId)) ? rebuiltBoxes : null;
}

function collectReviewEdits(skip = false) {
    return {
        labels: skip ? review.initial.labels : Object.fromEntries(review.labels),
        chairs: skip ? review.initial.chairs : [...review.chairs.values()].map(item => item.chair),
        issues: skip ? review.initial.issues : Object.fromEntries(review.issues),
        cabinet_specs: skip ? review.initial.cabinet_specs : Object.fromEntries(cabinetDraftEdits()),
        ...(review.bench ? benchGeometry(skip) : {})
    };
}

function activeIssueReasons(id) {
    return (review.issues.get(id)?.reasons || []).filter(reason => reason !== 'unsure').sort().join(',');
}

const issueRepairRules = {
    class: '比对点云类别证据，试换识别类别',
    angle: '试转方向并检查点云贴合',
    position: '试移动坐标并检查点云贴合',
    size: '按点云范围试调整部件尺寸',
    conflict: '检查相交并试移动或沿边缩减',
    duplicate: '比对重叠范围，试保留一件',
    incorrect_detection: '试移除所选物体',
    unsure: '只标记问题',
};

function clearQueuedReasonRepair(bench = review?.bench) {
    if (!bench?.reasonQueued) return;
    clearTimeout(bench.reasonQueued.timer);
    bench.reasonQueued = null;
}

function queueReasonRepair(id) {
    const bench = review.bench;
    clearQueuedReasonRepair(bench);
    const reasons = activeIssueReasons(id);
    if (!bench || !reasons) {
        if (bench) status.textContent = formatAppText('已标记为暂不确定。勾选具体原因后可试修。');
        renderReasonRepair(id);
        return;
    }
    const run = () => {
        if (bench.reasonQueued !== queued) return;
        if (!active || review.bench !== bench || review.selectedId !== id || activeIssueReasons(id) !== reasons) {
            clearQueuedReasonRepair(bench);
            return;
        }
        if (busy) {
            queued.timer = setTimeout(run, 150);
            return;
        }
        clearQueuedReasonRepair(bench);
        requestReasonRepair(id);
    };
    const queued = {id, timer: setTimeout(run, 400)};
    bench.reasonQueued = queued;
    status.textContent = formatAppText('准备按所选原因试修…');
    renderReasonRepair(id);
}

function renderReasonRepair(id) {
    const bench = review.bench;
    const inherited = bench?.reasonSuggestions.find(row => row.id === id);
    const reasons = activeIssueReasons(id);
    const trial = bench?.reasonTrial?.id === id ? bench.reasonTrial : null;
    const locked = Boolean(bench?.reasonWorking || bench?.reasonTrial);
    get('issueMarked').disabled = locked;
    get('issueNote').disabled = locked;
    for (const input of get('issueReasons').querySelectorAll('input')) input.disabled = locked;
    get('reasonRepair').hidden = !bench || !id || (!reasons && !inherited && !trial && !bench.reasonMessages.has(id));
    if (!bench || !id) return;
    const inheritedText = inherited ? formatAppText`相似点云中曾出现：${inherited.reasons.map(r => review.issue_reasons[r]).join(', ')}。` : '';
    const rules = reasons.split(',').filter(reason => issueRepairRules[reason]).map(reason => issueRepairRules[reason]);
    const basisChanged = Boolean(trial && (trial.key !== geometryKey() || trial.reasons !== reasons));
    get('reasonMessage').textContent = basisChanged ? formatAppText('试修期间的几何已改变。请撤回这版试修，再按新稿重试。') :
        bench.reasonMessages.get(id) || (rules.length ? rules.join('。') + formatAppText('。') : inheritedText);
    get('reasonTry').disabled = busy || Boolean(bench.reasonTrial) || (!reasons && !inherited);
    get('reasonTry').textContent = !reasons && inherited ? '依据已学反馈试修' :
        bench.reasonAttempts.get(id) === reasons ? '再试一种修正' : '提交原因并试修';
    get('reasonCompare').hidden = !trial;
    get('reasonCompare').disabled = busy;
    get('reasonCompare').textContent = trial?.showOriginal ? '看试修结果' : '看修正前';
    get('reasonDecision').hidden = !trial;
    get('reasonAccept').disabled = busy || basisChanged;
    get('reasonReject').disabled = busy;
}

function openIssueEditor(reason) {
    if (reason === 'class' && !get('classControl').hidden) {
        get('classSelect').focus({preventScroll:true});
    } else if (['angle', 'position', 'size', 'conflict', 'duplicate', 'incorrect_detection'].includes(reason)) {
        const furniture = get('furnitureTools');
        if (furniture.hidden) {
            const part = selectedObjectBlocks().find(row => !row.delete);
            if (part) {
                get('benchBlockPanel').open = true;
                focusBlock(part);
            }
        } else {
            furniture.open = true;
        }
    }
}

async function requestReasonRepair(id = review.selectedId) {
    if (!active || busy || !review.bench) return;
    const bench = review.bench;
    clearQueuedReasonRepair(bench);
    if (bench.reasonTrial) {
        selectReviewGroup(bench.reasonTrial.id);
        status.textContent = formatAppText('请先确认或撤回当前试修。');
        return;
    }
    if (seatChangesPending()) {
        status.textContent = formatAppText('椅凳表单还有修改，请先应用尺寸和坐标。');
        return;
    }
    if (id !== review.selectedId) selectReviewGroup(id);
    const reasons = activeIssueReasons(id);
    const key = geometryKey();
    busy = true;
    bench.reasonWorking = true;
    renderReasonRepair(id);
    status.textContent = formatAppText('正在对照这件物体的点云试修…');
    try {
        const result = await post('reason-preview', {id, edits:collectReviewEdits()});
        if (!active || review.bench !== bench || review.selectedId !== id || key !== geometryKey() ||
                reasons !== activeIssueReasons(id)) return;
        bench.reasonAttempts.set(id, reasons);
        const diagnostics = Object.entries(result.diagnostics || {}).flatMap(([reason, row]) => {
            const detail = typeof row === 'string' ? row : row?.message;
            return detail && detail !== result.message ? [formatAppText`${review.issue_reasons[reason] || reason}：${detail}`] : [];
        });
        const message = [result.message, ...diagnostics].filter(Boolean).join(' ');
        bench.reasonMessages.set(id, message);
        if (result.trial_id) {
            const preview = regeneratedPreview(result);
            if (!preview) throw Error(formatAppText('未能显示试修，请重新提交原因。'));
            bench.reasonTrial = {id, token:result.trial_id, boxes:preview, key, reasons,
                reason:result.proposal?.reason, showOriginal:false};
            updateReviewUndo();
            get('benchViewModes').children[2].click();
        } else if (result.editor) openIssueEditor(result.editor);
        status.textContent = message;
    } catch (error) {
        status.textContent = error.message;
    } finally {
        bench.reasonWorking = false;
        busy = false;
        renderReasonRepair(review.selectedId);
        renderReviewList();
        filter();
    }
}

async function acceptReviewCommit(result, fallback) {
    const edits = result.edits || fallback;
    if (result.edits) {
        const before = [...review.issues.keys()];
        const restored = new Map();
        for (const chair of edits.chairs) {
            const cached = review.chairs.get(chair.id);
            const placement = cached && Object.keys(chair).every(key => chair[key] === cached.chair[key]) ?
                cached : await post('chair-preview', chair);
            restored.set(chair.id, placement);
        }
        review.labels = new Map(Object.entries(edits.labels));
        review.issues = new Map(Object.entries(edits.issues));
        review.cabinetSpecs = new Map(Object.entries(edits.cabinet_specs || {}));
        review.chairs = restored;
        review.replacementDraft = null;
        if (review.bench) {
            const bench = review.bench;
            bench.blocks = new Map((edits.block_edits || []).map(row => [row.id,row]));
            bench.updates = new Map((edits.openings || []).map(row => [row.id,row]));
            bench.excluded = new Set(edits.excluded_walls || []);
            bench.openBoundaries = new Set(edits.open_boundaries || []);
            for (const id of before) {
                if (review.issues.has(id)) continue;
                bench.resolvedIssues.add(id);
                bench.reasonAttempts.delete(id);
                bench.reasonMessages.delete(id);
            }
        }
    }
    review.initial = structuredClone({labels:edits.labels, chairs:edits.chairs, issues:edits.issues,
                                      cabinet_specs:edits.cabinet_specs || {}});
    if (review.bench) acceptBenchResult(result, edits);
    review.pendingLearned.clear();
    review.regeneratedBoxes = regeneratedPreview(result);
    review.regeneratedKey = geometryKey();
    get('skipReview').textContent = '保留已提交修改';
}

async function resolveReasonRepair(decision) {
    const bench = review.bench;
    const trial = bench?.reasonTrial;
    if (!active || busy || !trial) return;
    busy = true;
    bench.reasonWorking = true;
    let accepted = false;
    renderReasonRepair(trial.id);
    try {
        const result = await post('reason-resolve', {
            id:trial.id, trial_id:trial.token, decision, edits:collectReviewEdits()
        });
        if (result.edits) await acceptReviewCommit(result);
        bench.reasonTrial = null;
        recordCommittedUndo(result, !result.edits);
        updateReviewUndo();
        accepted = decision === 'accepted';
        if (decision === 'rejected' || review.issues.has(trial.id)) bench.reasonMessages.set(trial.id, result.message);
        status.textContent = result.message;
        if (decision === 'rejected') openIssueEditor(trial.reason || 'position');
    } catch (error) {
        status.textContent = error.message;
    } finally {
        bench.reasonWorking = false;
        busy = false;
        renderReviewList();
        renderReviewDetails();
        filter();
        if (accepted && review.selectedId === trial.id && activeIssueReasons(trial.id)) {
            review.bench.reasonAttempts.delete(trial.id);
            review.bench.reasonMessages.delete(trial.id);
            queueReasonRepair(trial.id);
        }
    }
}

function pendingReasonId() {
    const bench = review.bench;
    const id = review.selectedId;
    if (!bench || !id || !review.groups.has(id)) return null;
    const reasons = activeIssueReasons(id);
    if (!reasons || bench.reasonAttempts.get(id) === reasons) return null;
    const changedLabel = review.labels.get(id) !== review.initial.labels[id];
    const changedCabinet = JSON.stringify(review.cabinetSpecs.get(id)) !== JSON.stringify(review.initial.cabinet_specs[id]);
    const chairNow = seatPlacementFor(id)?.chair;
    const chairBefore = review.initial.chairs.find(chair => chair.replaces === id);
    const changedChair = JSON.stringify(chairNow) !== JSON.stringify(chairBefore);
    const baseParts = new Set(review.groups.get(id).parts);
    const belongs = row => row.group_id === id || baseParts.has(row.id);
    const after = [...bench.blocks.values()].filter(belongs);
    const before = bench.initial.block_edits.filter(belongs);
    return changedLabel || changedCabinet || changedChair || JSON.stringify(after) !== JSON.stringify(before) ? null : id;
}

function showReviewStatus(message, saved = false) {
    const note = document.createElement('span');
    note.className = saved ? 'status-saved' : 'status-note';
    note.textContent = message;
    status.replaceChildren(note);
}

async function submitReview(skip, iterate = false) {
    if (!active || busy) return;
    if (review.missTrial) {
        showReviewStatus(formatAppText('请先确认补放或取消试放。'));
        return;
    }
    if (review.bench?.obstTrial) {
        showReviewStatus(formatAppText('请先采用 OBST 修正或取消核对。'));
        return;
    }
    const queuedRepair = review.bench?.reasonQueued?.id;
    clearQueuedReasonRepair();
    if (!skip && queuedRepair && queuedRepair === review.selectedId) return requestReasonRepair(queuedRepair);
    if (!skip && seatChangesPending()) {
        const placed = seatPlacementFor(review.selectedId);
        if (!placed || (review.replacementDraft && placed !== review.replacementDraft)) {
            status.textContent = formatAppText('请先完成或撤销尚未通过几何检查的调整。');
            return;
        }
        if (!await placeChair({...placed.chair, ...readSeatForm()})) return;
    }
    if (review.bench?.reasonTrial) {
        selectReviewGroup(review.bench.reasonTrial.id);
        status.textContent = formatAppText('请先确认这版试修，或选择继续手动调整。');
        return;
    }
    if (!skip && iterate) {
        const queued = pendingReasonId();
        if (queued) return requestReasonRepair(queued);
    }
    const edits = collectReviewEdits(skip);
    const inputs = ['confirm', 'skipReview', 'regenerate', 'cancel'].map(get);
    busy = true;
    for (const input of inputs) input.disabled = true;
    try {
        if (iterate) {
            showReviewStatus(formatAppText('正在提交修改并重生成几何…'));
            const result = await post('regenerate', edits);
            await acceptReviewCommit(result, edits);
            recordCommittedUndo(result);
            renderReviewList();
            renderReviewDetails();
            filter();
            showReviewStatus(result?.message || formatAppText('已重生成预览。可继续调整，确认后再导出 FDS。'), true);
            for (const input of inputs) input.disabled = false;
        } else {
            await post('confirm', edits);
            finish(review.bench ? '几何已确认。接下来会打开工况设置。' :
                (review.next_fire ? '几何已确认。接下来会打开点火位置选择。' : '几何已确认。终端正在生成 FDS。'));
        }
    } catch (error) {
        status.textContent = error.message;
        for (const input of inputs) input.disabled = false;
    } finally {
        busy = false;
        if (iterate) renderReasonRepair(review.selectedId);
    }
}
