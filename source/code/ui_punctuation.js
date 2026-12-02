'use strict';

const appPunctuation = {
    '，': ',', '、': ',', '。': '.', '．': '.', '；': ';', '：': ':', '！': '!', '？': '?',
    '（': '(', '）': ')', '［': '[', '］': ']', '【': '[', '】': ']', '｛': '{', '｝': '}',
    '“': '"', '”': '"', '‘': "'", '’': "'", '「': '"', '」': '"', '『': '"', '』': '"',
    '《': '"', '》': '"', '〈': '"', '〉': '"', '…': '...'
};
const appPunctuationPattern = new RegExp(`[${Object.keys(appPunctuation).join('')}]`, 'g');
const sentencePunctuation = new Set(['，', '、', '。', '．', '；', '：', '！', '？']);
const trailingPunctuation = /[\s，、。．；：！？）］】｝”’」』》〉,.;:!?)\]}"']/;

function formatAppText(text, ...values) {
    function formatPart(part, next = '') {
        return part.replace(appPunctuationPattern, (character, index) => {
            const following = part[index + 1] ?? next[0];
            const gap = sentencePunctuation.has(character) && following && !trailingPunctuation.test(following);
            return appPunctuation[character] + (gap ? ' ' : '');
        }).replace(/(?<=[\p{L}\p{N}])[,;](?=[\p{L}])/gu, '$& ');
    }

    if (typeof text === 'string') return formatPart(text);
    // Formatting a template's literal parts preserves all interpolated values.
    return text.reduce((result, part, index) => {
        const next = index < values.length ? String(values[index]) : '';
        return result + formatPart(part, next) + next;
    }, '');
}

function formatAppMarkup(root) {
    const untouched = 'script, style, code, pre, textarea, option:not([value]), [contenteditable]';
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
        acceptNode: node => node.nodeType === Node.ELEMENT_NODE && node.matches(untouched)
            ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
    });
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (node.nodeType === Node.TEXT_NODE) {
            node.data = formatAppText(node.data);
        } else {
            for (const attribute of ['aria-label', 'alt', 'placeholder', 'title']) {
                if (node.hasAttribute(attribute)) {
                    node.setAttribute(attribute, formatAppText(node.getAttribute(attribute)));
                }
            }
        }
    }
}

const responseProseFields = new Set([
    'message', 'error', 'errors', 'detail', 'details', 'diagnostics', 'summary', 'description',
    'notice', 'warning', 'warnings', 'wind_warning', 'sample_notes', 'open_boundary_hint'
]);
const responseDataFields = new Set(['points', 'boxes', 'xyz', 'xb', 'rgb', 'vertices', 'corners', 'ijk', 'draft_ui', 'logs']);
const pathInMessage = /(?:[a-z]:[\\/]|\\\\|https?:\/\/|(?:^|[\s"'“‘「（【：:])\/[\p{L}\d._-]|\.{1,2}[\\/]|\.(?:ply|fds|json|npz|csv|txt|bin|zip|jpe?g|png|e57|las|laz|stl)(?![\p{L}\d.]))/iu;

function formatAppResponse(payload) {
    function visit(value, field = '') {
        if (responseDataFields.has(field)) return value;
        if (typeof value === 'string') {
            return responseProseFields.has(field) && !pathInMessage.test(value) ? formatAppText(value) : value;
        }
        if (Array.isArray(value)) return value.map(item => visit(item, field));
        if (value && typeof value === 'object') {
            return Object.fromEntries(Object.entries(value).map(([key, item]) => [
                key, visit(item, field === 'diagnostics' && typeof item === 'string' ? 'detail' : key)
            ]));
        }
        return value;
    }

    return visit(payload);
}

formatAppMarkup(document);
