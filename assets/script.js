(function () {
    const saved = localStorage.getItem('theme');
    const prefersLight = window.matchMedia('(prefers-color-scheme: light)').matches;
    const theme = saved || (prefersLight ? 'light' : 'dark');
    document.documentElement.dataset.theme = theme;
})();

function showCopyToast(message) {
    let toast = document.getElementById('copy-toast');
    if (!toast) {
        toast = document.createElement('div');
        toast.id = 'copy-toast';
        toast.className = 'copy-toast';
        document.body.appendChild(toast);
    }
    toast.textContent = message || 'Copied!';
    toast.classList.add('visible');
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => toast.classList.remove('visible'), 1800);
}

function copyWithToast(text, message, onDone) {
    const finish = () => {
        showCopyToast(message || 'Copied!');
        if (onDone) onDone();
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(finish, () => {
            fallbackCopy(text);
            finish();
        });
    } else {
        fallbackCopy(text);
        finish();
    }
}

function fallbackCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (e) { }
    ta.remove();
}

window.copyWithToast = copyWithToast;

function copyCode(button) {
    const wrapper = button.closest('.code-block-wrapper');
    const codeEl = wrapper ? wrapper.querySelector('pre code') : button.nextElementSibling.querySelector('code');
    if (!codeEl) return;
    const code = codeEl.textContent;
    const original = button.textContent;
    copyWithToast(code, 'Code copied!', () => {
        button.textContent = 'Copied';
        button.classList.add('copied');
        setTimeout(() => {
            button.textContent = original;
            button.classList.remove('copied');
        }, 1600);
    });
}

document.addEventListener('DOMContentLoaded', () => {
    const root = document.documentElement;
    const inputs = document.querySelectorAll('.switch input');

    const currentTheme = root.dataset.theme || 'dark';
    inputs.forEach(i => i.checked = currentTheme === 'light');

    inputs.forEach(input => {
        input.addEventListener('change', () => {
            const newTheme = input.checked ? 'light' : 'dark';
            root.dataset.theme = newTheme;
            localStorage.setItem('theme', newTheme);
        });
    });

    const searchInput = document.getElementById('search-input');
    const tagFilters = document.querySelectorAll('.tag-filter');
    const posts = document.querySelectorAll('.post-item');

    const filter = () => {
        const query = (searchInput?.value || '').toLowerCase();
        const selectedTags = Array.from(tagFilters)
            .filter(c => c.checked)
            .map(c => c.dataset.tag.toLowerCase());

        posts.forEach(post => {
            const title = post.querySelector('.post-info a')?.textContent.toLowerCase() || '';
            const tags = (post.dataset.tags || '').toLowerCase().split(' ');
            const matchesSearch = !query || title.includes(query) || tags.some(t => t.includes(query));
            const matchesTags = selectedTags.length === 0 || selectedTags.some(t => tags.includes(t));
            post.style.display = (matchesSearch && matchesTags) ? '' : 'none';
        });

        document.querySelectorAll('.tag-btn').forEach(btn => {
            btn.classList.toggle('active', selectedTags.includes((btn.dataset.tag || '').toLowerCase()));
        });
    };

    if (searchInput) {
        searchInput.addEventListener('input', filter);
        document.addEventListener('keydown', (e) => {
            if (e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                const tag = document.activeElement?.tagName;
                if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
                e.preventDefault();
                searchInput.focus();
                searchInput.select();
            } else if (e.key === 'Escape' && document.activeElement === searchInput) {
                if (searchInput.value) {
                    searchInput.value = '';
                    filter();
                } else {
                    searchInput.blur();
                }
            }
        });
    }
    tagFilters.forEach(cb => cb.addEventListener('change', filter));
    document.querySelectorAll('.tag-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const t = btn.dataset.tag;
            const cb = Array.from(tagFilters).find(c => c.dataset.tag === t);
            if (cb) {
                cb.checked = !cb.checked;
                filter();
            }
        });
    });

    const progressBar = document.getElementById('reading-progress');
    if (progressBar) {
        let ticking = false;
        const updateProgress = () => {
            const docH = document.documentElement.scrollHeight - window.innerHeight;
            const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
            progressBar.style.width = pct + '%';
            ticking = false;
        };
        window.addEventListener('scroll', () => {
            if (!ticking) {
                ticking = true;
                requestAnimationFrame(updateProgress);
            }
        }, { passive: true });
        updateProgress();
    }

    document.querySelectorAll('.heading-anchor').forEach(anchor => {
        anchor.addEventListener('click', () => {
            const href = anchor.getAttribute('href');
            if (!href) return;
            const url = window.location.origin + window.location.pathname + href;
            copyWithToast(url, 'Link copied!', () => {
                anchor.classList.add('copied');
                anchor.textContent = '✓';
                setTimeout(() => {
                    anchor.classList.remove('copied');
                    anchor.textContent = '#';
                }, 1400);
            });
        });
    });

    const toc = document.getElementById('post-toc');
    if (toc) {
        const tocLinks = Array.from(toc.querySelectorAll('.toc-link'));
        const headingEls = tocLinks
            .map(l => document.getElementById(l.getAttribute('href').slice(1)))
            .filter(Boolean);
        if (headingEls.length > 0) {
            let activeId = headingEls[0].id;
            const setActive = (id) => {
                activeId = id;
                tocLinks.forEach(l => {
                    l.classList.toggle('active', l.getAttribute('href') === '#' + id);
                });
            };
            let spyTick = false;
            const onScrollSpy = () => {
                const y = window.scrollY + 110;
                let current = headingEls[0].id;
                for (let i = 0; i < headingEls.length; i++) {
                    if (headingEls[i].offsetTop <= y) current = headingEls[i].id;
                    else break;
                }
                if (current !== activeId) setActive(current);
                spyTick = false;
            };
            window.addEventListener('scroll', () => {
                if (!spyTick) {
                    spyTick = true;
                    requestAnimationFrame(onScrollSpy);
                }
            }, { passive: true });
            setActive(activeId);
        }
    }
});


let currentZoom = 1;
let isDragging = false;
let startX, startY, translateX = 0, translateY = 0;

function openLightbox(element) {
    const lightbox = document.getElementById('lightbox');
    if (!lightbox) return;

    const media = document.getElementById('lightbox-media');

    currentZoom = 1;
    translateX = 0;
    translateY = 0;

    if (element.tagName === 'VIDEO') {
        const video = document.createElement('video');
        video.src = element.src;
        video.controls = true;
        video.className = 'lightbox-media';
        video.id = 'lightbox-media';
        media.replaceWith(video);
    } else {
        if (media.tagName === 'VIDEO') {
            const img = document.createElement('img');
            img.className = 'lightbox-media';
            img.id = 'lightbox-media';
            media.replaceWith(img);
        }
        const lbImg = document.getElementById('lightbox-media');
        lbImg.src = element.src;
        lbImg.classList.toggle('theme-adapt', element.classList.contains('theme-adapt'));
        lbImg.classList.toggle('theme-adapt-dark', element.classList.contains('theme-adapt-dark'));
    }

    lightbox.classList.add('active');
    document.body.style.overflow = 'hidden';
    updateTransform();
}

function closeLightbox() {
    const lightbox = document.getElementById('lightbox');
    if (!lightbox) return;

    lightbox.classList.remove('active');
    document.body.style.overflow = '';

    const media = document.getElementById('lightbox-media');
    if (media.tagName === 'VIDEO') {
        media.pause();
    }
}

function zoomIn() {
    currentZoom = Math.min(currentZoom + 0.25, 5);
    updateTransform();
}

function zoomOut() {
    currentZoom = Math.max(currentZoom - 0.25, 0.5);
    updateTransform();
}

function resetZoom() {
    currentZoom = 1;
    translateX = 0;
    translateY = 0;
    updateTransform();
}

function updateTransform() {
    const media = document.getElementById('lightbox-media');
    if (!media) return;

    media.style.transform = `translate(${translateX}px, ${translateY}px) scale(${currentZoom})`;
    const zoomLevel = document.getElementById('zoom-level');
    if (zoomLevel) {
        zoomLevel.textContent = `${Math.round(currentZoom * 100)}%`;
    }
    media.style.cursor = currentZoom > 1 ? 'grab' : 'default';
}

document.addEventListener('DOMContentLoaded', () => {
    const lightbox = document.getElementById('lightbox');
    if (lightbox) {
        lightbox.addEventListener('click', (e) => {
            if (e.target.id === 'lightbox') {
                closeLightbox();
            }
        });
    }

    document.addEventListener('keydown', (e) => {
        if (!lightbox || !lightbox.classList.contains('active')) return;

        if (e.key === 'Escape') closeLightbox();
        else if (e.key === '+' || e.key === '=') zoomIn();
        else if (e.key === '-') zoomOut();
        else if (e.key === '0') resetZoom();
    });

    const mediaEl = document.getElementById('lightbox-media');
    if (mediaEl) {
        mediaEl.addEventListener('wheel', (e) => {
            e.preventDefault();
            if (e.deltaY < 0) {
                zoomIn();
            } else {
                zoomOut();
            }
        });

        mediaEl.addEventListener('mousedown', (e) => {
            if (currentZoom <= 1) return;
            isDragging = true;
            startX = e.clientX - translateX;
            startY = e.clientY - translateY;
            mediaEl.style.cursor = 'grabbing';
        });

        mediaEl.addEventListener('touchstart', (e) => {
            if (currentZoom <= 1 || e.touches.length !== 1) return;
            isDragging = true;
            startX = e.touches[0].clientX - translateX;
            startY = e.touches[0].clientY - translateY;
        }, { passive: true });
    }

    document.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        translateX = e.clientX - startX;
        translateY = e.clientY - startY;
        updateTransform();
    });

    document.addEventListener('touchmove', (e) => {
        if (!isDragging) return;
        translateX = e.touches[0].clientX - startX;
        translateY = e.touches[0].clientY - startY;
        updateTransform();
    }, { passive: true });

    document.addEventListener('mouseup', () => {
        if (isDragging) {
            isDragging = false;
            const media = document.getElementById('lightbox-media');
            if (media) {
                media.style.cursor = currentZoom > 1 ? 'grab' : 'default';
            }
        }
    });

    document.addEventListener('touchend', () => {
        isDragging = false;
    });

    const images = document.querySelectorAll('main img, main video');
    images.forEach(img => {
        img.addEventListener('click', () => openLightbox(img));
    });
});

document.addEventListener('DOMContentLoaded', () => {
    const burger = document.querySelector('.burger-menu');
    const nav = document.querySelector('nav');

    if (burger) {
        burger.addEventListener('click', () => {
            burger.classList.toggle('active');
            nav.classList.toggle('active');
        });
        document.addEventListener('click', (e) => {
            if (!burger.contains(e.target) && !nav.contains(e.target) && nav.classList.contains('active')) {
                burger.classList.remove('active');
                nav.classList.remove('active');
            }
        });
    }

    const filterToggle = document.querySelector('.filter-toggle');
    const rightSidebar = document.querySelector('.right-sidebar');

    if (filterToggle && rightSidebar) {
        filterToggle.addEventListener('click', () => {
            rightSidebar.classList.toggle('active');
        });
        document.addEventListener('click', (e) => {
            if (!filterToggle.contains(e.target) && !rightSidebar.contains(e.target) && rightSidebar.classList.contains('active')) {
                rightSidebar.classList.remove('active');
            }
        });
    }

    var pwTrigger = document.getElementById('past-work-trigger');
    var pwModal = document.getElementById('past-work-modal');
    if (pwTrigger && pwModal) {
        var pwBackdrop = pwModal.querySelector('.pw-modal-backdrop');
        var pwClose = pwModal.querySelector('.pw-modal-close');
        pwTrigger.addEventListener('click', function (e) {
            e.preventDefault();
            pwModal.classList.add('active');
            document.body.classList.add('modal-open');
            document.body.style.overflow = 'hidden';
        });
        var closePwModal = function () {
            pwModal.classList.remove('active');
            document.body.classList.remove('modal-open');
            document.body.style.overflow = '';
        };
        pwBackdrop.addEventListener('click', closePwModal);
        pwClose.addEventListener('click', closePwModal);
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && pwModal.classList.contains('active')) {
                e.stopImmediatePropagation();
                closePwModal();
            }
        });
    }

    const infoBtn = document.querySelector('.post-info-btn');
    const postStats = document.querySelector('.post-stats');
    if (infoBtn && postStats) {
        let tooltip = null;
        infoBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (tooltip) {
                tooltip.remove();
                tooltip = null;
                return;
            }
            tooltip = document.createElement('div');
            tooltip.className = 'post-info-tooltip';
            tooltip.textContent = postStats.textContent;
            infoBtn.parentElement.appendChild(tooltip);

            document.addEventListener('click', function closeTooltip() {
                if (tooltip) {
                    tooltip.remove();
                    tooltip = null;
                }
                document.removeEventListener('click', closeTooltip);
            });
        });
    }

    const authorLinks = document.querySelectorAll('.coauthor-link, .link-preview');
    if (authorLinks.length > 0 && window.matchMedia('(hover: hover)').matches) {
        const card = document.createElement('div');
        card.className = 'author-preview-card';
        card.innerHTML =
            '<div class="ap-shot-wrap"></div>' +
            '<div class="ap-meta">' +
              '<div class="ap-top">' +
                '<span class="ap-name"></span>' +
                '<span class="ap-ext">&#8599;</span>' +
              '</div>' +
              '<div class="ap-sub">' +
                '<span class="ap-affil"></span>' +
                '<span class="ap-host"></span>' +
              '</div>' +
            '</div>';
        document.body.appendChild(card);

        const elName = card.querySelector('.ap-name');
        const elAffil = card.querySelector('.ap-affil');
        const elHost = card.querySelector('.ap-host');
        const elShotWrap = card.querySelector('.ap-shot-wrap');
        let hideTimer = null;
        const frameCache = new Map();

        const positionCard = (link) => {
            const rect = link.getBoundingClientRect();
            const cw = card.offsetWidth || 300;
            const ch = card.offsetHeight || 240;
            let left = rect.left + rect.width / 2 - cw / 2;
            left = Math.max(12, Math.min(window.innerWidth - cw - 12, left));
            let top = rect.top - ch - 10;
            if (top < 12) top = rect.bottom + 10;
            if (top + ch > window.innerHeight - 12) top = Math.max(12, window.innerHeight - ch - 12);
            card.style.left = left + 'px';
            card.style.top = top + 'px';
        };

        const showCard = (link) => {
            clearTimeout(hideTimer);
            elName.textContent = link.dataset.name || link.textContent;
            const affil = link.dataset.affil || link.dataset.sub || '';
            elAffil.textContent = affil;
            elAffil.style.display = affil ? 'inline' : 'none';
            elHost.textContent = link.dataset.host || '';

            const url = link.href;
            let entry = frameCache.get(url);
            if (!entry) {
                const iframe = document.createElement('iframe');
                iframe.className = 'ap-frame';
                iframe.setAttribute('sandbox', 'allow-same-origin allow-scripts');
                iframe.setAttribute('referrerpolicy', 'no-referrer');
                iframe.setAttribute('tabindex', '-1');
                iframe.setAttribute('aria-hidden', 'true');
                iframe.style.opacity = '0';
                entry = { iframe, loaded: false };
                iframe.addEventListener('load', () => {
                    entry.loaded = true;
                    iframe.style.opacity = '1';
                }, { once: true });
                if (link.dataset.srcdoc) iframe.srcdoc = link.dataset.srcdoc;
                else iframe.src = url;
                elShotWrap.appendChild(iframe);
                frameCache.set(url, entry);
            }

            frameCache.forEach((item, key) => {
                item.iframe.style.display = key === url ? 'block' : 'none';
            });
            entry.iframe.style.opacity = entry.loaded ? '1' : '0';

            card.classList.add('visible');
            positionCard(link);
        };

        const hideCard = () => {
            hideTimer = setTimeout(() => card.classList.remove('visible'), 120);
        };

        authorLinks.forEach(link => {
            link.addEventListener('mouseenter', () => showCard(link));
            link.addEventListener('mouseleave', hideCard);
            link.addEventListener('focus', () => showCard(link));
            link.addEventListener('blur', hideCard);
        });
    }

    const cmdTrigger = document.getElementById('cmd-trigger');
    let cmdEl = null;
    let cmdPosts = null;
    let cmdItems = [];
    let cmdIdx = 0;

    const buildBaseActions = () => {
        const actions = [
            { label: 'Home', kind: 'NAV', run: () => { window.location.href = '/'; } },
            { label: 'Posts', kind: 'NAV', run: () => { window.location.href = '/posts/'; } },
            {
                label: 'Papers, experience & talks',
                kind: 'VIEW',
                run: () => {
                    const trigger = document.getElementById('past-work-trigger');
                    if (trigger) trigger.click();
                    else window.location.href = '/#work';
                }
            },
            {
                label: 'Toggle light / dark theme',
                kind: 'SYS',
                run: () => {
                    const sw = document.querySelector('.switch input');
                    if (sw) { sw.checked = !sw.checked; sw.dispatchEvent(new Event('change')); }
                }
            },
            {
                label: 'Toggle anomalies',
                kind: 'SYS',
                run: () => {
                    if (!window.Anomaly) return;
                    const on = window.Anomaly.toggle();
                    showCopyToast(on ? 'Anomalies on' : 'Anomalies off');
                }
            },
            {
                label: 'Toggle Particle Life simulation',
                kind: 'SYS',
                run: () => {
                    const btn = document.getElementById('immersive-toggle');
                    if (btn) btn.click();
                }
            }
        ];
        if (cmdPosts) {
            cmdPosts.forEach(p => {
                actions.push({
                    label: p.title,
                    meta: p.date,
                    kind: 'POST',
                    run: () => { window.location.href = p.url; }
                });
            });
        }
        return actions;
    };

    const ensureCmdPalette = () => {
        if (cmdEl) return cmdEl;
        cmdEl = document.createElement('div');
        cmdEl.className = 'cmd-palette';
        cmdEl.innerHTML =
            '<div class="cmd-backdrop"></div>' +
            '<div class="cmd-palette-box" role="dialog" aria-label="Command palette">' +
              '<div class="cmd-input-row">' +
                '<span class="cmd-prompt">&gt;</span>' +
                '<input type="text" class="cmd-input" placeholder="Jump to page, post, or command..." autocomplete="off" spellcheck="false">' +
                '<kbd class="cmd-esc">ESC</kbd>' +
              '</div>' +
              '<ul class="cmd-list"></ul>' +
            '</div>';
        document.body.appendChild(cmdEl);

        const input = cmdEl.querySelector('.cmd-input');
        const list = cmdEl.querySelector('.cmd-list');
        const backdrop = cmdEl.querySelector('.cmd-backdrop');

        const renderList = () => {
            const q = input.value.trim().toLowerCase();
            const all = buildBaseActions();
            cmdItems = q
                ? all.filter(it => (it.label + ' ' + (it.meta || '') + ' ' + it.kind).toLowerCase().includes(q))
                : all;
            if (cmdIdx >= cmdItems.length) cmdIdx = 0;
            list.innerHTML = '';
            if (cmdItems.length === 0) {
                const empty = document.createElement('li');
                empty.className = 'cmd-empty';
                empty.textContent = 'No matching commands.';
                list.appendChild(empty);
                return;
            }
            cmdItems.forEach((it, idx) => {
                const li = document.createElement('li');
                li.className = 'cmd-item' + (idx === cmdIdx ? ' active' : '');
                li.innerHTML =
                    '<span class="cmd-kind">' + it.kind + '</span>' +
                    '<span class="cmd-label"></span>' +
                    (it.meta ? '<span class="cmd-meta">' + it.meta + '</span>' : '');
                li.querySelector('.cmd-label').textContent = it.label;
                li.addEventListener('mouseenter', () => {
                    cmdIdx = idx;
                    list.querySelectorAll('.cmd-item').forEach((n, i) => n.classList.toggle('active', i === cmdIdx));
                });
                li.addEventListener('click', () => {
                    closeCmd();
                    it.run();
                });
                list.appendChild(li);
            });
        };

        input.addEventListener('input', () => { cmdIdx = 0; renderList(); });
        input.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                if (cmdItems.length) { cmdIdx = (cmdIdx + 1) % cmdItems.length; renderList(); }
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                if (cmdItems.length) { cmdIdx = (cmdIdx - 1 + cmdItems.length) % cmdItems.length; renderList(); }
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (cmdItems[cmdIdx]) { const fn = cmdItems[cmdIdx].run; closeCmd(); fn(); }
            } else if (e.key === 'Escape') {
                closeCmd();
            }
        });
        backdrop.addEventListener('click', closeCmd);
        cmdEl._render = renderList;
        return cmdEl;
    };

    const openCmd = () => {
        const el = ensureCmdPalette();
        el.classList.add('active');
        const input = el.querySelector('.cmd-input');
        input.value = '';
        cmdIdx = 0;
        el._render();
        setTimeout(() => input.focus(), 10);
        if (cmdPosts === null) {
            fetch('/posts.json')
                .then(r => r.ok ? r.json() : [])
                .then(data => { cmdPosts = Array.isArray(data) ? data : []; el._render(); })
                .catch(() => { cmdPosts = []; });
        }
    };

    const closeCmd = () => {
        if (cmdEl) cmdEl.classList.remove('active');
    };

    if (cmdTrigger) cmdTrigger.addEventListener('click', openCmd);
    document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            if (cmdEl && cmdEl.classList.contains('active')) closeCmd();
            else openCmd();
        }
    });

    if (window.location.hash === '#work') {
        const trigger = document.getElementById('past-work-trigger');
        if (trigger) trigger.click();
    }
});

(function () {
    'use strict';

    var FPS = 12;
    var HOLD = parseFloat(new URLSearchParams(location.search).get("anomaly-hold")) || 2.5;
    var FRAME = 1000 / FPS * HOLD;
    var OFF_KEY = 'anomaly-off';
    var params = new URLSearchParams(location.search);
    var mode = params.get('anomaly');
    var reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

    var GLYPHS = '0123456789abcdef#$%&*+<>/\\|=_^~:;{}[]';
    var BLOCKS = '▖▗▘▝▚▞░▒';
    var SASS = ['HMMA.16816.F32', 'LDG.E.128', 'STS.128', 'IMAD.WIDE', 'BAR.SYNC', 'LDSM.16.M88.4',
        'FFMA R4, R2, R7, R4', '@P0 BRA', 'S2R R0, SR_TID.X', 'ISETP.GE.AND', 'ld.global.v4.f32',
        'mma.sync.aligned', 'cp.async.cg', '0x7f3a9c10', 'DEPBAR.LE SB0', 'SHFL.BFLY', 'LDGSTS.E.128',
        'UMOV UR4, 0x400', 'warpgroup.arrive', 'EXIT'];
    var CAPTIONS = ['MEANWHILE…', 'ELSEWHERE IN THE MULTIVERSE…', 'MEANWHILE, ON THE GPU…',
        'SOMEWHERE, A WARP STALLS…', 'EARTH-1610.', 'NOT THE SAME TIMELINE.', 'DÉJÀ VU?', 'MEANWHILE, IN L2…'];
    var WORDS = ['THWIP!', 'KRAKK!', 'SEGFAULT!', 'OOM!', 'NaN!', 'TRAP!', 'BZZT!', 'SYNC!', 'ZAP!'];

    function now() { return performance.now(); }
    function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
    function frames(n) { return sleep(n * FRAME); }
    function rand(a, b) { return a + Math.random() * (b - a); }
    function irand(a, b) { return Math.floor(rand(a, b + 1)); }
    function pick(arr) { return arr[Math.floor(Math.random() * arr.length)]; }
    function chance(p) { return Math.random() < p; }
    function isLight() { return document.documentElement.dataset.theme === 'light'; }
    function scrambleChar() { return chance(0.85) ? GLYPHS[irand(0, GLYPHS.length - 1)] : BLOCKS[irand(0, BLOCKS.length - 1)]; }
    function scramble(s, keep) {
        var out = '';
        for (var i = 0; i < s.length; i++) out += (i < (keep || 0) || s[i] === ' ' || s[i] === '\n') ? s[i] : scrambleChar();
        return out;
    }
    function ink() {
        return isLight()
            ? { c: '#00a3c4', m: '#d4007a', y: '#e3b800', g: '#0b7a3b', ink: '#14171a', paper: '#f2f0eb' }
            : { c: '#29f0ff', m: '#ff2bd6', y: '#ffe14a', g: '#5dff8a', ink: '#f4f6f9', paper: '#08090c' };
    }

    function viewportRect() { return { top: 0, left: 0, bottom: innerHeight, right: innerWidth }; }
    function inView(r, margin) {
        margin = margin || 0;
        return r.width > 0 && r.height > 0 && r.top >= Math.max(margin, topInset() + 8) && r.left >= 0 &&
            r.bottom <= innerHeight - margin && r.right <= innerWidth;
    }
    function partlyInView(r) { return r.width > 0 && r.bottom > topInset() + 20 && r.top < innerHeight - 20; }

    function topInset() {
        var h = document.querySelector('header');
        if (!h) return 0;
        var p = getComputedStyle(h).position;
        return (p === 'fixed' || p === 'sticky') ? Math.max(0, h.getBoundingClientRect().bottom) : 0;
    }

    function visibleFraction(r) {
        var top = Math.max(r.top, topInset()), bot = Math.min(r.bottom, innerHeight);
        var left = Math.max(r.left, 0), right = Math.min(r.right, innerWidth);
        if (bot <= top || right <= left || !r.width || !r.height) return 0;
        return ((bot - top) * (right - left)) / (r.width * r.height);
    }

    function seen(el, r, need) {
        r = r || el.getBoundingClientRect();
        if (el.checkVisibility && !el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return false;
        var top = Math.max(r.top, topInset()), bot = Math.min(r.bottom, innerHeight);
        var left = Math.max(r.left, 0), right = Math.min(r.right, innerWidth);
        if (bot - top < 4 || right - left < 4) return false;
        var ix = Math.min(3, (right - left) / 4), iy = Math.min(3, (bot - top) / 4);
        var pts = [[(left + right) / 2, (top + bot) / 2], [left + ix, top + iy], [right - ix, top + iy], [left + ix, bot - iy], [right - ix, bot - iy]];
        var hits = 0;
        for (var i = 0; i < pts.length; i++) {
            var h = document.elementFromPoint(pts[i][0], pts[i][1]);
            if (h && (h === el || el.contains(h))) hits++;
        }
        return hits >= (need || pts.length);
    }

    var pointer = { x: -1e4, y: -1e4 };
    function underPointer(r) {
        return pointer.x > r.left - 24 && pointer.x < r.right + 24 && pointer.y > r.top - 24 && pointer.y < r.bottom + 24;
    }

    function inHeader(el) { return !!(el && el.closest && el.closest('header')); }

    function layer(rect, opts) {
        opts = opts || {};
        var d = document.createElement('div');
        d.className = 'anm-layer ' + (opts.cls || '');
        d.setAttribute('aria-hidden', 'true');
        var pad = opts.pad || 0;
        d.style.left = (rect.left + scrollX - pad) + 'px';
        d.style.top = (rect.top + scrollY - pad) + 'px';
        d.style.width = (rect.width + 2 * pad) + 'px';
        d.style.height = (rect.height + 2 * pad) + 'px';
        if (openModal()) d.style.zIndex = '20001';
        else if (opts.top) d.style.zIndex = '120';
        document.body.appendChild(d);
        return d;
    }

    function ghost(host, text, cls) {
        var g = document.createElement('span');
        g.className = 'anm-ghost ' + (cls || '');
        g.setAttribute('aria-hidden', 'true');
        g.textContent = text;
        host.appendChild(g);
        return g;
    }

    function copyFont(from, to) {
        var cs = getComputedStyle(from);
        to.style.font = cs.font;
        to.style.letterSpacing = cs.letterSpacing;
        to.style.lineHeight = cs.lineHeight;
    }

    var SKIP = 'pre, code, script, style, svg, button, input, textarea, select, kbd, .katex, .anm-host, .anm-layer,' +
        ' .cmd-palette, .post-toc, .toc-mobile, nav, .tag, .copy-toast, [aria-hidden="true"], .lightbox-overlay, .anm-panel';
    var TEXT_BLOCKS = 'main p, main li, main blockquote, main h2, main h3, main td, header h1, .not-found-msg';

    function openModal() { return document.querySelector('.pw-modal.active .pw-modal-content'); }
    function scopeRoot(scope) { return scope || openModal() || document; }

    function visibleBlocks(sel, scope, needFull) {
        var out = [];
        scopeRoot(scope).querySelectorAll(sel).forEach(function (el) {
            if (el.closest(SKIP)) return;
            var r = el.getBoundingClientRect();
            if ((needFull ? inView(r, 40) : partlyInView(r)) && !underPointer(r) && seen(el, r, needFull ? 5 : 1)) out.push(el);
        });
        return out;
    }

    function textNodes(el) {
        var nodes = [];
        var w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, {
            acceptNode: function (n) {
                if (!n.nodeValue || n.nodeValue.trim().length < 3) return NodeFilter.FILTER_REJECT;
                var p = n.parentElement;
                if (!p || p.closest(SKIP)) return NodeFilter.FILTER_REJECT;
                return NodeFilter.FILTER_ACCEPT;
            }
        });
        while (w.nextNode()) nodes.push(w.currentNode);
        return nodes;
    }

    function findRun(kind, scope) {
        var blocks = visibleBlocks(TEXT_BLOCKS, scope, false);
        for (var attempt = 0; attempt < 12 && blocks.length; attempt++) {
            var el = pick(blocks);
            var nodes = textNodes(el);
            if (!nodes.length) continue;
            var node = pick(nodes);
            var text = node.nodeValue;
            var re = /[A-Za-z0-9][\w'’\-]{2,}/g, m, words = [];
            while ((m = re.exec(text))) words.push([m.index, m.index + m[0].length]);
            if (!words.length) continue;
            var wi = irand(0, words.length - 1), s = words[wi][0], e = words[wi][1];
            if (kind === 'phrase') {
                var n = irand(2, 4);
                e = words[Math.min(words.length - 1, wi + n - 1)][1];
            } else if (kind === 'char') {
                var len = e - s, k = irand(1, Math.min(3, len));
                s = s + irand(0, len - k);
                e = s + k;
            }
            var range = document.createRange();
            range.setStart(node, s);
            range.setEnd(node, e);
            var rects = range.getClientRects();
            if (rects.length !== 1) continue;
            var r = rects[0];
            if (!inView(r, 50) || underPointer(r) || !seen(el, r)) continue;
            return { range: range, el: el };
        }
        return null;
    }

    function wrap(t, cls) {
        var span = document.createElement('span');
        span.className = 'anm-host ' + (cls || '');
        try { t.range.surroundContents(span); } catch (e) { return null; }
        span.dataset.orig = span.textContent;
        return span;
    }

    function unwrap(span) {
        var p = span && span.parentNode;
        if (!p) return;
        p.replaceChild(document.createTextNode(span.dataset.orig), span);
        p.normalize();
    }

    function lockBox(span) {
        var r = span.getBoundingClientRect();
        span.classList.add('anm-locked');
        span.style.width = r.width + 'px';
        return r;
    }

    function pickVisible(sel, scope, minW) {
        var c = [];
        scopeRoot(scope).querySelectorAll(sel).forEach(function (el) {
            var r = el.getBoundingClientRect();
            if (r.width >= (minW || 0) && partlyInView(r) && !underPointer(r) && seen(el, r, 3)) c.push(el);
        });
        return c.length ? pick(c) : null;
    }

    function lineInfo(code, idx) {
        var w = document.createTreeWalker(code, NodeFilter.SHOW_TEXT), line = 0, node, startNode = null, startOff = 0;
        while ((node = w.nextNode())) {
            var v = node.nodeValue;
            for (var i = 0; i < v.length; i++) {
                if (line === idx && !startNode) { startNode = node; startOff = i; }
                if (v[i] === '\n') { line++; if (line > idx && startNode) break; }
            }
            if (line > idx && startNode) break;
        }
        if (!startNode) return null;
        var r = document.createRange();
        r.setStart(startNode, startOff);
        r.setEnd(startNode, Math.min(startNode.nodeValue.length, startOff + 1));
        var rect = r.getBoundingClientRect();
        return rect.height ? rect : null;
    }

    function codeLines(code) { return code.textContent.replace(/\n$/, '').split('\n'); }

    function visibleLines(code) {
        var lines = codeLines(code), out = [];
        for (var i = 0; i < lines.length; i++) {
            if (lines[i].trim().length < 3) continue;
            var r = lineInfo(code, i);
            if (r && r.top > topInset() + 10 && r.bottom < innerHeight - 20 &&
                document.elementFromPoint(r.left + 2, r.top + r.height / 2) && code.contains(document.elementFromPoint(r.left + 2, r.top + r.height / 2))) out.push(i);
        }
        return out;
    }

    var effects = {};
    function effect(name, ctx, weight, run, opts) {
        effects[name] = Object.assign({ name: name, ctx: ctx, weight: weight, run: run }, opts || {});
    }

    effect('misregister', 'word', 10, async function (scope) {
        var t = findRun(chance(0.5) ? 'phrase' : 'word', scope); if (!t) return false;
        var h = wrap(t, 'anm-rel'); if (!h) return false;
        var col = ink(), a = ghost(h, h.dataset.orig, 'anm-plate'), b = ghost(h, h.dataset.orig, 'anm-plate');
        a.style.color = col.c; b.style.color = col.m;
        var seq = [[3, -1, -2, 1], [-2, 1, 3, 0], [4, 0, -3, -1], [-1, 0, 2, 1], [1, 0, -1, 0]];
        for (var i = 0; i < seq.length; i++) {
            a.style.transform = 'translate(' + seq[i][0] + 'px,' + seq[i][1] + 'px)';
            b.style.transform = 'translate(' + seq[i][2] + 'px,' + seq[i][3] + 'px)';
            await frames(1);
        }
        unwrap(h);
        return true;
    });

    effect('slice', 'word', 7, async function (scope) {
        var t = findRun(chance(0.5) ? 'phrase' : 'word', scope); if (!t) return false;
        var h = wrap(t, 'anm-rel anm-sliced'); if (!h) return false;
        var top = ghost(h, h.dataset.orig, 'anm-slice-top'), bot = ghost(h, h.dataset.orig, 'anm-slice-bot');
        var col = ink();
        var seq = [[6, -4], [-9, 5], [12, -2], [-3, 8], [2, -1]];
        for (var i = 0; i < seq.length; i++) {
            top.style.transform = 'translateX(' + seq[i][0] + 'px)';
            bot.style.transform = 'translateX(' + seq[i][1] + 'px)';
            top.style.color = i === 2 ? col.c : '';
            await frames(1);
        }
        unwrap(h);
        return true;
    });

    var STYLES = [[0x1D4D0, 0x1D4EA, null], [0x1D56C, 0x1D586, null], [0x1D670, 0x1D68A, 0x1D7F6], [0xFF21, 0xFF41, 0xFF10]];
    function otherUniverse(ch) {
        var c = ch.charCodeAt(0), s = pick(STYLES);
        if (c >= 65 && c <= 90) return String.fromCodePoint(s[0] + c - 65);
        if (c >= 97 && c <= 122) return String.fromCodePoint(s[1] + c - 97);
        if (c >= 48 && c <= 57 && s[2]) return String.fromCodePoint(s[2] + c - 48);
        return scrambleChar();
    }

    effect('universe', 'char', 4, async function (scope) {
        var t = findRun('char', scope); if (!t) return false;
        var h = wrap(t, ''); if (!h) return false;
        lockBox(h);
        var orig = h.dataset.orig, col = ink();
        for (var i = 0; i < 4; i++) {
            var s = '';
            for (var k = 0; k < orig.length; k++) s += otherUniverse(orig[k]);
            h.textContent = s;
            h.style.color = i === 1 ? col.m : (i === 2 ? col.c : '');
            await frames(i === 3 ? 1 : 2);
        }
        unwrap(h);
        return true;
    });

    effect('decode', 'word', 7, async function (scope) {
        var t = findRun(chance(0.5) ? 'phrase' : 'word', scope); if (!t) return false;
        var h = wrap(t, 'anm-term'); if (!h) return false;
        lockBox(h);
        var orig = h.dataset.orig, n = 8;
        h.style.color = ink().g;
        for (var i = 0; i <= n; i++) {
            h.textContent = scramble(orig, Math.floor(i * orig.length / n));
            await frames(1);
        }
        unwrap(h);
        return true;
    });

    effect('dejavu', 'phrase', 7, async function (scope) {
        var t = findRun('phrase', scope); if (!t) return false;
        var h = wrap(t, 'anm-rel'); if (!h) return false;
        var g = ghost(h, h.dataset.orig, 'anm-plate');
        g.style.color = ink().g;
        g.style.transform = 'translate(7px,-1px)';
        var seq = [1, 1, 0, 0, 0, 1, 1, 0];
        for (var i = 0; i < seq.length; i++) { g.style.opacity = seq[i] ? '0.75' : '0'; await frames(1); }
        unwrap(h);
        return true;
    });

    effect('caption', 'para', 6, async function (scope) {
        var p = pickVisible('main p', scope, 200); if (!p) return false;
        var r = p.getBoundingClientRect();
        if (r.top < topInset() + 30 || r.top > innerHeight - 60) return false;
        var box = layer({ left: r.left - 6, top: r.top - 18, width: 10, height: 10 }, { cls: 'anm-caption-wrap' });
        var c = document.createElement('span');
        c.className = 'anm-caption';
        c.textContent = pick(CAPTIONS);
        box.appendChild(c);
        var scales = [0.55, 1.1, 1];
        for (var i = 0; i < scales.length; i++) { c.style.transform = 'rotate(-2deg) scale(' + scales[i] + ')'; await frames(1); }
        await frames(14);
        c.style.transform = 'rotate(-2deg) scale(1.08)'; await frames(1);
        c.style.transform = 'rotate(-2deg) scale(0.4)'; await frames(1);
        box.remove();
        return true;
    });

    function wavyPath(x, y, len, dir, amp) {
        var d = 'M' + x + ' ' + y, steps = 4;
        for (var i = 1; i <= steps; i++) {
            var px = x + dir * len * i / steps, py = y + (i % 2 ? -amp : amp) + rand(-1, 1);
            d += ' Q' + (px - dir * len / (2 * steps)) + ' ' + (py + rand(-2, 2)) + ' ' + px + ' ' + (y + rand(-1, 1));
        }
        return d;
    }

    effect('sense', 'word', 5, async function (scope) {
        var t = findRun('word', scope); if (!t) return false;
        var r = t.range.getBoundingClientRect(), pad = 26;
        var L = layer(r, { pad: pad, top: inHeader(t.el) });
        var W = r.width + 2 * pad, H = r.height + 2 * pad, col = ink();
        for (var f = 0; f < 4; f++) {
            var paths = '';
            for (var k = -1; k <= 1; k++) {
                var y = H / 2 + k * (r.height * 0.45);
                paths += '<path d="' + wavyPath(pad - 4, y, 16, -1, 2.5) + '"/><path d="' + wavyPath(W - pad + 4, y, 16, 1, 2.5) + '"/>';
            }
            L.innerHTML = '<svg width="' + W + '" height="' + H + '" fill="none" stroke-linecap="round">' +
                '<g stroke="' + col.c + '" stroke-width="1.6" transform="translate(1.5,1)">' + paths + '</g>' +
                '<g stroke="' + col.ink + '" stroke-width="1.6">' + paths + '</g></svg>';
            await frames(2);
        }
        L.remove();
        return true;
    });

    effect('opcode', 'inlinecode', 8, async function (scope) {
        var c = [];
        scopeRoot(scope).querySelectorAll('main :not(pre) > code').forEach(function (el) {
            if (el.children.length || el.textContent.length < 2) return;
            var r = el.getBoundingClientRect();
            if (inView(r, 60) && !underPointer(r) && seen(el, r)) c.push(el);
        });
        if (!c.length) return false;
        var el = pick(c), orig = el.textContent, r = el.getBoundingClientRect();
        el.classList.add('anm-locked', 'anm-term');
        el.style.width = r.width + 'px';
        el.style.color = ink().g;
        el.textContent = pick(SASS); await frames(2);
        el.textContent = pick(SASS); await frames(1);
        for (var i = 0; i <= 4; i++) { el.textContent = scramble(orig, Math.floor(i * orig.length / 4)); await frames(1); }
        el.textContent = orig;
        el.classList.remove('anm-locked', 'anm-term');
        el.style.width = el.style.color = '';
        return true;
    });

    function pickCodeBlock(scope) {
        var c = [];
        scopeRoot(scope).querySelectorAll('.code-block-wrapper').forEach(function (w) {
            var r = w.getBoundingClientRect();
            var visH = Math.min(r.bottom, innerHeight) - Math.max(r.top, topInset());
            if ((visibleFraction(r) >= 0.6 || visH >= 0.6 * (innerHeight - topInset())) && !underPointer(r) && seen(w, r, 4)) c.push(w);
        });
        if (!c.length) return null;
        var w = pick(c), pre = w.querySelector('pre'), code = w.querySelector('pre code');
        return pre && code ? { w: w, pre: pre, code: code } : null;
    }

    function sassLine() {
        var op = pick(SASS), reg = function () { return 'R' + irand(0, 63); };
        var addr = '/*' + ('000' + (irand(0, 4095) * 16).toString(16)).slice(-4) + '*/';
        return addr + '  ' + op + (op.indexOf(' ') < 0 ? ' ' + reg() + ', ' + reg() + ', ' + reg() : '') + ' ;';
    }

    effect('recompile', 'codeblock', 6, async function (scope) {
        var b = pickCodeBlock(scope); if (!b) return false;
        var idxs = visibleLines(b.code); if (!idxs.length) return false;
        var idx = pick(idxs), line = codeLines(b.code)[idx], lr = lineInfo(b.code, idx), pr = b.pre.getBoundingClientRect();
        var indent = line.match(/^\s*/)[0];
        var bg = getComputedStyle(b.pre).backgroundColor;
        if (!bg || bg === 'rgba(0, 0, 0, 0)') bg = getComputedStyle(b.w).backgroundColor;
        var L = layer({ left: lr.left, top: lr.top, width: pr.right - lr.left - 8, height: lr.height }, { cls: 'anm-codeline' });
        copyFont(b.code, L);
        L.style.background = bg && bg !== 'rgba(0, 0, 0, 0)' ? bg : 'var(--code-bg)';
        L.style.color = ink().g;
        var sass = indent + sassLine();
        var seq = [scramble(line), sass, sass, indent + sassLine(), scramble(line, indent.length)];
        for (var i = 0; i < seq.length; i++) { L.textContent = seq[i]; await frames(1); }
        L.remove();
        return true;
    });

    effect('rain', 'codeblock', 4, async function (scope) {
        var b = pickCodeBlock(scope); if (!b) return false;
        var pr = b.pre.getBoundingClientRect();
        var top = Math.max(pr.top, 64), bottom = Math.min(pr.bottom, innerHeight);
        if (bottom - top < 80) return false;
        var rect = { left: pr.left, top: top, width: pr.width, height: bottom - top };
        var L = layer(rect, { cls: 'anm-rain' });
        var cv = document.createElement('canvas'), dpr = Math.min(devicePixelRatio || 1, 2);
        cv.width = rect.width * dpr; cv.height = rect.height * dpr;
        cv.style.width = rect.width + 'px'; cv.style.height = rect.height + 'px';
        L.appendChild(cv);
        var ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
        var fs = parseFloat(getComputedStyle(b.code).fontSize) || 13;
        ctx.font = fs + 'px ' + getComputedStyle(b.code).fontFamily;
        var pool = b.code.textContent.replace(/\s+/g, '');
        if (pool.length < 10) pool = GLYPHS;
        var cols = Math.floor(rect.width / (fs * 0.9)), drops = [];
        for (var i = 0; i < cols; i++) if (chance(0.38)) drops.push({ x: i * fs * 0.9 + 4, y: rand(-rect.height * 0.6, rect.height * 0.3), v: rand(1.2, 2.4) * fs, len: irand(4, 10) });
        var col = ink();
        b.code.style.opacity = '0.35';
        for (var f = 0; f < 16; f++) {
            ctx.clearRect(0, 0, rect.width, rect.height);
            drops.forEach(function (d) {
                for (var k = 0; k < d.len; k++) {
                    var y = d.y - k * fs;
                    if (y < -fs || y > rect.height + fs) continue;
                    ctx.globalAlpha = k === 0 ? 1 : Math.max(0, 0.8 - k / d.len);
                    ctx.fillStyle = k === 0 ? col.ink : col.g;
                    ctx.fillText(pool[irand(0, pool.length - 1)], d.x, y);
                }
                d.y += d.v;
            });
            await frames(1);
        }
        b.code.style.opacity = '';
        L.remove();
        return true;
    });

    effect('tear', 'codeblock', 5, async function (scope) {
        var b = pickCodeBlock(scope); if (!b) return false;
        var idxs = visibleLines(b.code); if (idxs.length < 3) return false;
        var start = pick(idxs.slice(0, -2)), first = lineInfo(b.code, start), last = lineInfo(b.code, start + irand(1, 3));
        if (!first || !last) return false;
        var clone = b.pre.cloneNode(true);
        clone.classList.add('anm-tear');
        clone.setAttribute('aria-hidden', 'true');
        var pr = b.pre.getBoundingClientRect(), wr = b.w.getBoundingClientRect();
        if (getComputedStyle(b.w).position === 'static') b.w.style.position = 'relative';
        clone.style.top = (pr.top - wr.top) + 'px';
        clone.style.left = (pr.left - wr.left) + 'px';
        clone.style.width = pr.width + 'px';
        clone.style.height = pr.height + 'px';
        var bg = getComputedStyle(b.pre).backgroundColor;
        if (!bg || bg === 'rgba(0, 0, 0, 0)') bg = getComputedStyle(b.w).backgroundColor;
        clone.style.background = bg && bg !== 'rgba(0, 0, 0, 0)' ? bg : 'var(--code-bg)';
        var t0 = first.top - pr.top, t1 = last.bottom - pr.top;
        clone.style.clipPath = 'inset(' + t0 + 'px 0 ' + Math.max(0, pr.height - t1) + 'px 0)';
        b.w.appendChild(clone);
        clone.scrollLeft = b.pre.scrollLeft;
        var col = ink(), seq = [14, -9, 22, -4, 9, 3];
        for (var i = 0; i < seq.length; i++) {
            clone.style.transform = 'translateX(' + seq[i] + 'px)';
            clone.style.textShadow = i % 2 ? '2px 0 ' + col.m + ', -2px 0 ' + col.c : 'none';
            await frames(1);
        }
        clone.remove();
        return true;
    });

    effect('phosphor', 'codeblock', 4, async function (scope) {
        var b = pickCodeBlock(scope); if (!b) return false;
        var seq = [1, 1, 1, 0, 0, 1, 1, 0];
        for (var i = 0; i < seq.length; i++) { b.w.classList.toggle('anm-phosphor', !!seq[i]); await frames(1); }
        b.w.classList.remove('anm-phosphor');
        return true;
    });

    var HEADINGS = 'main h2, main h3, header h1, .not-found-code';
    function pickHeading(scope) {
        var c = visibleBlocks(HEADINGS, scope, true).filter(function (h) { return h.textContent.trim().length > 1; });
        return c.length ? pick(c) : null;
    }

    function withRel(el) {
        var was = el.style.position;
        if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
        return function () { el.style.position = was; };
    }

    effect('plates', 'heading', 8, async function (scope) {
        var h = pickHeading(scope); if (!h) return false;
        var restore = withRel(h), col = ink(), txt = h.textContent;
        var gs = [col.c, col.m, col.y].map(function (c) {
            var g = document.createElement('span');
            g.className = 'anm-plate anm-plate-block';
            g.setAttribute('aria-hidden', 'true');
            g.textContent = txt;
            g.style.color = c;
            h.appendChild(g);
            return g;
        });
        for (var f = 0; f < 6; f++) {
            var amp = f < 5 ? 5 - f * 0.8 : 0;
            gs.forEach(function (g) { g.style.transform = 'translate(' + rand(-amp, amp) + 'px,' + rand(-amp / 2, amp / 2) + 'px)'; });
            await frames(1);
        }
        gs.forEach(function (g) { g.remove(); });
        restore();
        return true;
    });

    effect('halftone', 'heading', 6, async function (scope) {
        var h = pickHeading(scope); if (!h) return false;
        h.classList.add('anm-halftone');
        var rs = [1.1, 1.7, 2.3, 2.9, 2.2, 1.4];
        for (var i = 0; i < rs.length; i++) {
            h.style.setProperty('--anm-r', rs[i]);
            h.style.backgroundPosition = (i * 2) + 'px ' + i + 'px';
            await frames(1);
        }
        h.classList.remove('anm-halftone');
        h.style.removeProperty('--anm-r');
        h.style.backgroundPosition = '';
        return true;
    });

    effect('burst', 'heading', 6, async function (scope) {
        var h = pickHeading(scope); if (!h) return false;
        var r = h.getBoundingClientRect();
        var range = document.createRange(); range.selectNodeContents(h);
        var tr = range.getBoundingClientRect();
        var w = Math.min(tr.width || r.width, r.width), pad = 46;
        var L = layer({ left: r.left, top: r.top, width: w, height: r.height }, { pad: pad, cls: 'anm-burst', top: inHeader(h) });
        var col = ink();
        L.style.setProperty('--anm-a', col.y);
        L.style.setProperty('--anm-b', col.m);
        var word = document.createElement('span');
        word.className = 'anm-sound';
        word.textContent = pick(WORDS);
        word.style.setProperty('--anm-plate', col.c);
        L.appendChild(word);
        var scales = [0.6, 1.15, 1, 1];
        for (var i = 0; i < scales.length; i++) {
            L.style.setProperty('--anm-rot', (i * 7) + 'deg');
            word.style.transform = 'rotate(-8deg) scale(' + scales[i] + ')';
            await frames(1);
        }
        L.remove();
        return true;
    });

    function pickImage(scope) {
        var c = [];
        scopeRoot(scope).querySelectorAll('main img').forEach(function (im) {
            var r = im.getBoundingClientRect();
            if (im.complete && im.naturalWidth && r.width >= 140 && r.height >= 90 && inView(r, 50) && !underPointer(r) && seen(im, r)) c.push(im);
        });
        return c.length ? pick(c) : null;
    }

    function guillotine(x, y, w, h, depth, out) {
        if (depth === 0 || w < 50 || h < 40 || chance(0.18)) { out.push([x, y, w, h]); return out; }
        if (w > h ? chance(0.75) : chance(0.25)) {
            var s = Math.round(w * rand(0.25, 0.75));
            guillotine(x, y, s, h, depth - 1, out); guillotine(x + s, y, w - s, h, depth - 1, out);
        } else {
            var t = Math.round(h * rand(0.25, 0.75));
            guillotine(x, y, w, t, depth - 1, out); guillotine(x, y + t, w, h - t, depth - 1, out);
        }
        return out;
    }

    var LOOKS = ['none', 'hue-rotate(110deg) saturate(2.2)', 'invert(1)', 'contrast(1.8) saturate(1.8)',
        'grayscale(1) contrast(2.2)', 'url(#anm-plates)', 'hue-rotate(250deg) saturate(3)'];

    effect('cells', 'img', 5, async function (scope) {
        var im = pickImage(scope); if (!im) return false;
        var r = im.getBoundingClientRect(), base = getComputedStyle(im).filter;
        var L = layer(r, { cls: 'anm-cells' });
        var src = im.currentSrc || im.src;
        for (var f = 0; f < 5; f++) {
            L.innerHTML = '';
            if (f !== 2) {
                guillotine(0, 0, r.width, r.height, 3, []).forEach(function (c) {
                    if (chance(0.35)) return;
                    var z = rand(1.3, 2.6), d = document.createElement('div');
                    d.className = 'anm-cell';
                    d.style.cssText = 'left:' + c[0] + 'px;top:' + c[1] + 'px;width:' + c[2] + 'px;height:' + c[3] + 'px;' +
                        'background-image:url("' + src + '");background-size:' + (r.width * z) + 'px ' + (r.height * z) + 'px;' +
                        'background-position:' + (-rand(0, r.width * (z - 1)) - c[0] * z) + 'px ' + (-rand(0, r.height * (z - 1)) - c[1] * z) + 'px;';
                    var look = pick(LOOKS);
                    d.style.filter = ((base && base !== 'none') ? base + ' ' : '') + (look === 'none' ? '' : look);
                    L.appendChild(d);
                });
            }
            await frames(1);
        }
        L.remove();
        return true;
    });

    effect('screen', 'img', 4, async function (scope) {
        var im = pickImage(scope); if (!im) return false;
        var L = layer(im.getBoundingClientRect(), { cls: 'anm-screen' });
        var rs = [2.7, 2.1, 1.6, 2.1, 2.7];
        for (var i = 0; i < rs.length; i++) { L.style.setProperty('--anm-r', rs[i] + 'px'); await frames(1); }
        L.remove();
        return true;
    });

    function jagged(x0, y0, x1, y1, depth) {
        var pts = [[x0, y0], [x1, y1]];
        for (var d = 0; d < depth; d++) {
            var nx = [pts[0]];
            for (var i = 1; i < pts.length; i++) {
                var a = pts[i - 1], b = pts[i], dx = b[0] - a[0], dy = b[1] - a[1], k = rand(-0.3, 0.3);
                nx.push([(a[0] + b[0]) / 2 - dy * k, (a[1] + b[1]) / 2 + dx * k], b);
            }
            pts = nx;
        }
        return pts;
    }

    effect('tiles', 'img', 4, async function (scope) {
        var im = pickImage(scope); if (!im) return false;
        var r = im.getBoundingClientRect();
        var L = layer(r, { cls: 'anm-tiles' });
        var cv = document.createElement('canvas');
        cv.width = Math.round(r.width); cv.height = Math.round(r.height);
        L.appendChild(cv);
        var ctx = cv.getContext('2d'), T = Math.max(8, Math.round(r.width / 48)), col = ink();
        var pal = [col.c, col.m, '#ffffff', col.y, '#1b2a6b'];
        var sx = im.naturalWidth / r.width, sy = im.naturalHeight / r.height;
        var cx = rand(0.3, 0.7) * r.width, cy = rand(0.3, 0.7) * r.height;
        var R = [0.12, 0.22, 0.3, 0.34, 0.3, 0.2, 0.1];
        for (var f = 0; f < R.length; f++) {
            ctx.clearRect(0, 0, cv.width, cv.height);
            var rad = R[f] * Math.min(r.width, r.height) * 1.6;
            for (var y = 0; y < r.height; y += T) {
                var band = pick(pal);
                for (var x = 0; x < r.width; x += T) {
                    var dx = (x - cx) / rad, dy = (y - cy) / (rad * 0.8);
                    if (dx * dx + dy * dy > 1 + rand(-0.25, 0.25) || chance(0.25)) continue;
                    if (chance(0.55)) {
                        var off = irand(-3, 3) * T, srcX = Math.min(Math.max(0, x + off), r.width - T);
                        try { ctx.drawImage(im, srcX * sx, y * sy, T * sx, T * sy, x, y, T - 1, T - 1); } catch (e) { }
                    } else {
                        ctx.fillStyle = chance(0.8) ? band : pick(pal);
                        ctx.globalAlpha = 0.85;
                        ctx.fillRect(x, y, T - 1, T - 1);
                        ctx.globalAlpha = 1;
                    }
                }
            }
            if (f === 2 || f === 4) {
                for (var k = 0; k < 3; k++) {
                    var a = rand(0, Math.PI * 2), x0 = cx + Math.cos(a) * rad, y0 = cy + Math.sin(a) * rad * 0.8;
                    var pts = jagged(x0, y0, x0 + Math.cos(a) * rand(25, 60), y0 + Math.sin(a) * rand(25, 60), 4);
                    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
                    pts.forEach(function (p) { ctx.lineTo(p[0], p[1]); });
                    ctx.strokeStyle = pick([col.y, col.c, '#ffffff']); ctx.lineWidth = 2; ctx.stroke();
                }
            }
            await frames(1);
        }
        L.remove();
        return true;
    });

    function pickSvg(scope) {
        var c = [];
        scopeRoot(scope).querySelectorAll('main svg').forEach(function (s) {
            if (s.closest('button, a, .post-info-btn, .code-plate-header')) return;
            var r = s.getBoundingClientRect();
            if (r.width >= 160 && r.height >= 80 && visibleFraction(r) >= 0.7 && !underPointer(r) && seen(s, r, 4)) c.push(s);
        });
        return c.length ? pick(c) : null;
    }

    effect('redraw', 'svg', 6, async function (scope) {
        var s = pickSvg(scope); if (!s) return false;
        var els = Array.prototype.filter.call(s.querySelectorAll('path, line, polyline, polygon, rect, circle, ellipse'), function (e) {
            var st = getComputedStyle(e).stroke;
            return st && st !== 'none' && typeof e.getTotalLength === 'function';
        });
        if (!els.length || els.length > 400) return false;
        var saved = els.map(function (e) {
            var len = 0; try { len = e.getTotalLength(); } catch (x) { }
            return { e: e, len: len || 1, da: e.style.strokeDasharray, dof: e.style.strokeDashoffset };
        });
        saved.forEach(function (o) { o.e.style.strokeDasharray = o.len + ' ' + o.len; });
        var seq = [0.34, 0.67, 1, 0.8, 0.6, 0.4, 0.2, 0];
        for (var i = 0; i < seq.length; i++) {
            saved.forEach(function (o) { o.e.style.strokeDashoffset = (o.len * seq[i] * (i < 3 ? -1 : 1)) + ''; });
            await frames(1);
        }
        saved.forEach(function (o) { o.e.style.strokeDasharray = o.da; o.e.style.strokeDashoffset = o.dof; });
        return true;
    });

    effect('svgplates', 'svg', 3, async function (scope) {
        var s = pickSvg(scope); if (!s) return false;
        var prev = s.style.filter;
        for (var i = 0; i < 4; i++) { setPlates(rand(2, 5)); s.style.filter = 'url(#anm-plates)'; await frames(1); }
        s.style.filter = prev;
        return true;
    });

    function pickRow(scope, needDigits) {
        var c = [];
        scopeRoot(scope).querySelectorAll('main table tbody tr').forEach(function (tr) {
            var r = tr.getBoundingClientRect();
            if (inView(r, 60) && !underPointer(r) && seen(tr, r) && (!needDigits || /\d/.test(tr.textContent))) c.push(tr);
        });
        return c.length ? pick(c) : null;
    }

    effect('rowslip', 'table', 4, async function (scope) {
        var tr = pickRow(scope); if (!tr) return false;
        var cells = Array.prototype.slice.call(tr.children), col = ink(), seq = [10, -6, 16, -3, 0];
        for (var i = 0; i < seq.length; i++) {
            cells.forEach(function (td) {
                td.style.transform = 'translateX(' + seq[i] + 'px)';
                td.style.textShadow = i === 2 ? '2px 0 ' + col.m + ', -2px 0 ' + col.c : '';
            });
            await frames(1);
        }
        cells.forEach(function (td) { td.style.transform = td.style.textShadow = ''; });
        return true;
    });

    effect('numbers', 'table', 4, async function (scope) {
        var tr = pickRow(scope, true); if (!tr) return false;
        var cells = Array.prototype.filter.call(tr.children, function (td) { return /\d/.test(td.textContent) && !td.children.length; });
        if (!cells.length) return false;
        var saved = cells.map(function (td) { var w = td.getBoundingClientRect().width; return { td: td, t: td.textContent, w: td.style.width, minW: w }; });
        saved.forEach(function (o) { o.td.style.minWidth = o.minW + 'px'; o.td.classList.add('anm-term'); });
        for (var i = 0; i <= 6; i++) {
            saved.forEach(function (o) {
                var keep = Math.floor(i * o.t.length / 6), s = '';
                for (var k = 0; k < o.t.length; k++) s += (k < keep || !/\d/.test(o.t[k])) ? o.t[k] : String(irand(0, 9));
                o.td.textContent = s;
            });
            await frames(1);
        }
        saved.forEach(function (o) { o.td.textContent = o.t; o.td.style.minWidth = ''; o.td.classList.remove('anm-term'); });
        return true;
    });

    effect('kirby', 'gutter', 3, async function () {
        var main = document.querySelector('main');
        if (!main) return false;
        var mr = main.getBoundingClientRect(), left = mr.left, right = innerWidth - mr.right;
        if (Math.max(left, right) < 170) return false;
        var onLeft = left > right ? true : (right > left ? false : chance(0.5));
        var gw = onLeft ? left : right, size = Math.min(150, gw - 40);
        var x = onLeft ? rand(20, left - size - 20) : mr.right + rand(20, right - size - 20);
        var y = rand(topInset() + 30, innerHeight - size - 40);
        var probe = [[x + size / 2, y + size / 2], [x + 4, y + 4], [x + size - 4, y + 4], [x + 4, y + size - 4], [x + size - 4, y + size - 4]];
        for (var pi = 0; pi < probe.length; pi++) {
            var hit = document.elementFromPoint(probe[pi][0], probe[pi][1]);
            if (hit && !hit.contains(main) && hit.id !== 'particle-life') return false;
        }
        var L = layer({ left: x, top: y, width: size, height: size }, { cls: 'anm-kirby' });
        var col = ink(), dots = [];
        for (var i = 0; i < 16; i++) {
            var d = document.createElement('span');
            L.appendChild(d);
            dots.push({ d: d, x: rand(0.15, 0.85) * size, y: rand(0.15, 0.85) * size, r: rand(3, 16), c: pick([col.ink, col.c, col.m]) });
        }
        var grow = [0.3, 0.7, 1, 1.15, 1, 0.8, 0.4];
        for (var f = 0; f < grow.length; f++) {
            dots.forEach(function (o) {
                var rr = Math.max(1, o.r * grow[f] * rand(0.8, 1.2));
                o.d.style.cssText = 'left:' + (o.x - rr + rand(-2, 2)) + 'px;top:' + (o.y - rr + rand(-2, 2)) + 'px;width:' + (2 * rr) + 'px;height:' + (2 * rr) + 'px;background:' + o.c;
            });
            await frames(1);
        }
        L.remove();
        return true;
    });

    effect('bullettime', 'canvas', 6, async function () {
        var cv = document.getElementById('particle-life');
        if (!cv || !document.body.classList.contains('immersive-mode')) return false;
        window.__plFreeze = true;
        var x = rand(0.25, 0.75) * innerWidth, y = rand(0.25, 0.75) * innerHeight;
        var ring = document.createElement('div');
        ring.className = 'anm-ripple';
        ring.setAttribute('aria-hidden', 'true');
        document.body.appendChild(ring);
        var prev = cv.style.filter, col = ink();
        for (var f = 0; f < 12; f++) {
            var rr = 30 + f * Math.max(innerWidth, innerHeight) / 14;
            ring.style.cssText = 'left:' + (x - rr) + 'px;top:' + (y - rr) + 'px;width:' + (2 * rr) + 'px;height:' + (2 * rr) + 'px;border-color:' + (f % 2 ? col.c : col.m);
            setPlates(f < 6 ? 4 : 2);
            cv.style.filter = f % 3 === 2 ? '' : 'url(#anm-plates)';
            await frames(1);
        }
        ring.remove();
        cv.style.filter = prev;
        window.__plFreeze = false;
        return true;
    });

    function rectsPath(rects) {
        return 'path("' + rects.map(function (c) {
            return 'M' + c[0] + ' ' + c[1] + 'h' + c[2] + 'v' + c[3] + 'h' + (-c[2]) + 'z';
        }).join(' ') + '")';
    }

    function cellFrames(n) {
        var kf = [];
        for (var i = 0; i < n; i++) {
            var cells = guillotine(0, 0, innerWidth, innerHeight, 4, []).filter(function () { return chance(0.55); });
            if (!cells.length) cells = [[0, 0, innerWidth, innerHeight / 2]];
            kf.push({
                clipPath: rectsPath(cells),
                transform: 'translate(' + irand(-18, 18) + 'px,' + irand(-6, 6) + 'px)',
                filter: pick(['none', 'none', 'hue-rotate(90deg) saturate(1.6)', 'invert(1) hue-rotate(180deg)', 'contrast(1.4)']),
                easing: 'steps(1, end)'
            });
        }
        kf.push({ clipPath: 'path("M0 0z")', transform: 'none', filter: 'none' });
        return kf;
    }

    function viewTransition(update, keyframes) {
        if (!document.startViewTransition) { update(); return Promise.resolve(false); }
        var root = document.documentElement;
        root.classList.add('anm-vt');
        var vt = document.startViewTransition(update);
        return vt.ready.then(function () {
            var a = root.animate(keyframes, { duration: (keyframes.length - 1) * FRAME, pseudoElement: '::view-transition-old(root)', fill: 'forwards' });
            return a.finished;
        }).catch(function () { }).then(function () { return vt.finished; }).catch(function () { }).then(function () {
            root.classList.remove('anm-vt');
            return true;
        });
    }

    effect('pagecells', 'page', 0, async function () {
        if (!document.startViewTransition) return false;
        await viewTransition(function () { }, cellFrames(5));
        return true;
    }, { big: true });

    effect('pagedejavu', 'page', 0, async function () {
        if (!document.startViewTransition) return false;
        var kf = [1, 1, 0, 0, 1, 0].map(function (on) {
            return { opacity: on ? 0.55 : 0, transform: 'translate(10px,-2px)', filter: 'hue-rotate(95deg) saturate(2)', easing: 'steps(1, end)' };
        });
        kf.push({ opacity: 0 });
        await viewTransition(function () { }, kf);
        return true;
    }, { big: true });

    var plateOffsets = [];
    function ensureDefs() {
        if (document.getElementById('anm-defs')) return;
        var s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        s.id = 'anm-defs';
        s.setAttribute('aria-hidden', 'true');
        s.setAttribute('width', '0'); s.setAttribute('height', '0');
        s.style.position = 'absolute';
        s.innerHTML = '<filter id="anm-plates" x="-5%" y="-5%" width="110%" height="110%" color-interpolation-filters="sRGB">' +
            '<feColorMatrix in="SourceGraphic" values="1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0" result="r"/><feOffset in="r" dx="3" dy="0" result="ro"/>' +
            '<feColorMatrix in="SourceGraphic" values="0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1 0" result="g"/><feOffset in="g" dx="-2" dy="1" result="go"/>' +
            '<feColorMatrix in="SourceGraphic" values="0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 1 0" result="b"/><feOffset in="b" dx="0" dy="-2" result="bo"/>' +
            '<feBlend in="ro" in2="go" mode="screen" result="rg"/><feBlend in="rg" in2="bo" mode="screen"/></filter>';
        document.body.appendChild(s);
        plateOffsets = s.querySelectorAll('feOffset');
    }
    function setPlates(a) {
        if (!plateOffsets.length) return;
        plateOffsets[0].setAttribute('dx', a.toFixed(1));
        plateOffsets[1].setAttribute('dx', (-a * 0.7).toFixed(1)); plateOffsets[1].setAttribute('dy', (a * 0.3).toFixed(1));
        plateOffsets[2].setAttribute('dy', (-a * 0.6).toFixed(1));
    }

    var last = { scroll: 0, key: 0, pointer: 0 };
    var running = false, count = 0, startedAt = now(), timer = null;
    var loud = !!document.querySelector('.not-found-page');
    var fast = mode === 'fast' || loud;
    var forced = mode && effects[mode] ? mode : null;

    function disabled() { return mode === 'off' || localStorage.getItem(OFF_KEY) === '1'; }

    function busy() {
        var t = now();
        if (document.hidden || t - last.scroll < 900 || t - last.key < 1500 || t - last.pointer < 600) return true;
        var sel = window.getSelection && String(window.getSelection());
        if (sel && sel.length) return true;
        var ae = document.activeElement;
        if (ae && ae.matches && ae.matches('input, textarea, select, [contenteditable]')) return true;
        if (document.querySelector('.cmd-palette.active, .lightbox-overlay.active')) return true;
        return false;
    }

    function weighted(list) {
        var total = list.reduce(function (s, e) { return s + e.weight; }, 0), x = Math.random() * total;
        for (var i = 0; i < list.length; i++) { x -= list[i].weight; if (x <= 0) return list[i]; }
        return list[list.length - 1];
    }

    async function runEffect(name, scope) {
        var e = effects[name];
        if (!e || running) return false;
        running = true;
        var ok = false;
        try { ok = await e.run(scope); } catch (err) { if (mode) console.warn('[anomaly]', name, err); }
        running = false;
        if (ok) document.dispatchEvent(new CustomEvent('anomaly', { detail: name }));
        return ok;
    }

    async function fire() {
        var pool = Object.keys(effects).map(function (k) { return effects[k]; }).filter(function (e) { return e.weight > 0 && hasTarget(e); });
        if (forced) return runEffect(forced);
        var bigDone = sessionStorage.getItem('anomaly-big') === '1';
        if (!bigDone && now() - startedAt > 45000 && chance(fast ? 0.12 : 0.08)) {
            sessionStorage.setItem('anomaly-big', '1');
            if (await runEffect(pick(['pagecells', 'pagedejavu']))) return true;
        }
        for (var tries = 0; tries < 6 && pool.length; tries++) {
            var e = weighted(pool);
            pool = pool.filter(function (p) { return p !== e; });
            if (await runEffect(e.name)) {
                if (chance(0.35)) {
                    await sleep(380);
                    var next = weighted(pool.filter(function (p) { return p.ctx !== e.ctx; }));
                    if (next) await runEffect(next.name);
                }
                return true;
            }
        }
        return false;
    }

    function schedule(ms) {
        clearTimeout(timer);
        if (disabled()) return;
        if (ms === undefined) ms = forced ? 2500 : (fast ? rand(2500, 6000) : rand(5000, 12000));
        timer = setTimeout(async function () {
            if (disabled()) return;
            if (busy() || running) { schedule(rand(2500, 4500)); return; }
            if (!forced && !fast && count >= 100) return;
            var ok = await fire();
            if (ok) count++;
            schedule();
        }, ms);
    }

    var isLab = mode === 'lab' || document.documentElement.hasAttribute('data-anomaly-lab');
    var GROUPS = [
        ['Text', ['misregister', 'slice', 'universe', 'decode', 'dejavu', 'sense', 'caption']],
        ['Code', ['opcode', 'recompile', 'rain', 'tear', 'phosphor']],
        ['Headings', ['plates', 'halftone', 'burst']],
        ['Media', ['cells', 'screen', 'tiles', 'redraw', 'svgplates']],
        ['Tables', ['rowslip', 'numbers']],
        ['Page', ['kirby', 'pagecells', 'pagedejavu', 'bullettime']]
    ];
    var NEEDS = {
        inlinecode: 'main :not(pre) > code', codeblock: '.code-block-wrapper', heading: HEADINGS,
        img: 'main img', svg: 'main svg', table: 'main table tbody tr'
    };

    function hasTarget(e) {
        if (e.ctx === 'canvas') return document.body.classList.contains('immersive-mode');
        if (e.ctx === 'page') return !!document.startViewTransition;
        var sel = NEEDS[e.ctx];
        if (!sel) return true;
        return Array.prototype.some.call(document.querySelectorAll(sel), function (el) {
            return el.getClientRects().length && (!el.checkVisibility || el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) &&
                !el.closest('.anm-panel, [aria-hidden="true"], header button');
        });
    }

    function buildPanel() {
        var root = document.createElement('aside');
        root.className = 'anm-panel';
        root.setAttribute('aria-label', 'Anomaly lab');
        if (sessionStorage.getItem('anm-panel-min') === '1') root.classList.add('anm-min');
        var html = '<div class="anm-panel-head"><button class="anm-panel-title" type="button" aria-expanded="true">' +
            '<span class="anm-dot"></span>anomaly lab</button>' +
            '<label class="anm-auto" title="Let the director fire random effects every few seconds"><input type="checkbox"> auto</label></div>' +
            '<div class="anm-panel-body">';
        GROUPS.forEach(function (g) {
            html += '<div class="anm-panel-group"><div class="anm-panel-label">' + g[0] + '</div><div class="anm-chips">';
            g[1].forEach(function (n) { if (effects[n]) html += '<button type="button" data-anm-run="' + n + '">' + n + '</button>'; });
            html += '</div></div>';
        });
        html += '<div class="anm-panel-foot"><label>hold <input type="range" min="1" max="5" step="0.5" value="' + HOLD + '"><output>' + HOLD + '×</output></label>' +
            '<button type="button" data-anm-random>random</button></div>' +
            '<p class="anm-panel-hint">Dimmed = nothing to hit on this page. Add <code>?anomaly=lab</code> to any post for code, table and image targets.</p></div>';
        root.innerHTML = html;
        document.body.appendChild(root);

        var title = root.querySelector('.anm-panel-title');
        title.addEventListener('click', function () {
            var min = root.classList.toggle('anm-min');
            title.setAttribute('aria-expanded', String(!min));
            sessionStorage.setItem('anm-panel-min', min ? '1' : '0');
        });

        function refresh() {
            root.querySelectorAll('[data-anm-run]').forEach(function (b) {
                var ok = hasTarget(effects[b.dataset.anmRun]);
                b.classList.toggle('anm-na', !ok);
                b.title = ok ? '' : 'Nothing to hit on this page';
            });
        }
        refresh();
        root.addEventListener('pointerenter', refresh);

        function fireFrom(btn, name) {
            pointer.x = pointer.y = -1e4;
            root.classList.add('anm-busy');
            btn.classList.add('anm-on');
            return runEffect(name).then(function (ok) {
                root.classList.remove('anm-busy');
                btn.classList.remove('anm-on');
                if (!ok) { btn.classList.add('anm-miss'); setTimeout(function () { btn.classList.remove('anm-miss'); }, 900); }
                return ok;
            });
        }
        root.querySelectorAll('[data-anm-run]').forEach(function (btn) {
            btn.addEventListener('click', function () { if (!running) fireFrom(btn, btn.dataset.anmRun); });
        });
        root.querySelector('[data-anm-random]').addEventListener('click', async function () {
            if (running) return;
            var btns = Array.prototype.filter.call(root.querySelectorAll('[data-anm-run]'), function (b) { return !b.classList.contains('anm-na'); });
            for (var i = 0; i < 6 && btns.length; i++) {
                var b = pick(btns);
                if (await fireFrom(b, b.dataset.anmRun)) return;
                btns = btns.filter(function (x) { return x !== b; });
            }
        });
        var range = root.querySelector('input[type=range]'), out = root.querySelector('output');
        range.addEventListener('input', function () {
            HOLD = parseFloat(range.value);
            FRAME = 1000 / FPS * HOLD;
            out.textContent = HOLD + '×';
        });
        root.querySelector('.anm-auto input').addEventListener('change', function (ev) {
            fast = ev.target.checked;
            if (fast) schedule(800); else clearTimeout(timer);
        });
    }

    function init() {
        ensureDefs();
        addEventListener('scroll', function () { last.scroll = now(); }, { passive: true, capture: true });
        addEventListener('keydown', function () { last.key = now(); });
        addEventListener('pointerdown', function () { last.pointer = now(); });
        addEventListener('pointermove', function (e) { pointer.x = e.clientX; pointer.y = e.clientY; }, { passive: true });
        document.addEventListener('mouseleave', function () { pointer.x = pointer.y = -1e4; });
        if (isLab) { buildPanel(); return; }
        if (reduced && !mode) return;
        schedule(forced ? 1200 : (fast ? 1500 : rand(3000, 7000)));
        if (loud) setTimeout(function () { runEffect('plates'); }, 600);
    }

    window.Anomaly = {
        effects: effects,
        run: runEffect,
        toggle: function () {
            var off = !disabled();
            localStorage.setItem(OFF_KEY, off ? '1' : '0');
            if (off) clearTimeout(timer); else schedule();
            return !off;
        },
        enabled: function () { return !disabled(); }
    };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
