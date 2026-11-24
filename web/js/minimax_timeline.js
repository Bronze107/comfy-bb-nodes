const { app } = window.comfyAPI.app;

// MiniMaxH3Timeline frontend: a slot_count widget shows and hides the kf_*_<i>
// widget groups (schema-declared, so hiding keeps values and validation
// consistent), and a custom timeline widget drawn on the node canvas visualizes
// the keyframe slots over the duration. Click empty timeline space to add a
// keyframe, drag a marker to move it, click a marker to select its widgets.
// Keyframe pictures come from the kf_images batch and anchor the earliest
// slots in timeline order; markers with a picture draw filled.

const MAX_SLOTS = 9;
const FPS = 24;
const WIDGET_H = 64;
const SLOT_RE = /^kf_(frame|transition|camera|text)_(\d+)$/;

function slotCount(node) {
    const w = node.widgets?.find((w) => w.name === "slot_count");
    return Math.max(0, Math.min(MAX_SLOTS, w?.value | 0));
}

function slotWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function frameOf(node, i, total) {
    return Math.max(0, Math.min(total - 1, slotWidget(node, `kf_frame_${i}`)?.value | 0));
}

// mirrors the backend's untouched-slot check (default frame, no text, default
// transition/camera)
function slotUntouched(node, i) {
    if ((slotWidget(node, `kf_frame_${i}`)?.value | 0) !== 0) return false;
    if ((slotWidget(node, `kf_text_${i}`)?.value || "").trim()) return false;
    if ((slotWidget(node, `kf_transition_${i}`)?.value ?? "cut") !== "cut") return false;
    return (slotWidget(node, `kf_camera_${i}`)?.value ?? "none") === "none";
}

function imagesConnected(node) {
    const idx = node.inputs?.findIndex((inp) => inp.name === "kf_images");
    return idx >= 0 && node.isInputConnected(idx);
}

// mirrors backend _collect_slots + picture assignment: which slots are kept and
// their picture rank in frame order. batch == null (before the first run)
// optimistically assumes every slot carries a picture
function slotRanks(node, n, total, batch) {
    let nConfigured = 0;
    for (let i = 0; i < n; i++) if (!slotUntouched(node, i)) nConfigured++;
    let spill = batch == null ? n : Math.max(0, batch - nConfigured);
    const kept = [];
    for (let i = 0; i < n; i++) {
        if (!slotUntouched(node, i)) kept.push(i);
        else if (spill > 0) { kept.push(i); spill--; }
    }
    kept.sort((a, b) => (frameOf(node, a, total) - frameOf(node, b, total)) || (a - b));
    const rank = new Map();
    kept.forEach((si, k) => rank.set(si, k));
    return rank;
}

function makeTimelineWidget(node, count, duration, sync, state) {
    const w = node.addWidget("custom", "bb_timeline", "", () => {});
    w.serialize = false;
    w.computeSize = (width) => [width, WIDGET_H];

    function addSlotAt(frame) {
        let i = -1;
        for (let k = 0; k < Number(count.value); k++) {
            if (slotUntouched(node, k)) { i = k; break; }
        }
        if (i < 0 && Number(count.value) < MAX_SLOTS) {
            count.value = Number(count.value) + 1;
            i = Number(count.value) - 1;
        }
        if (i < 0) return -1;
        const fw = slotWidget(node, `kf_frame_${i}`);
        if (fw) fw.value = Math.max(0, frame);
        // the legacy widget renders into its own DOM canvas; canvas dirty
        // flags do not reach it, only triggerDraw does
        w.triggerDraw?.();
        return i;
    }

    w.draw = function (ctx, node, width, y, h) {
        const n = slotCount(node);
        const dur = Math.max(1 / FPS, Number(duration?.value ?? 5));
        const total = Math.max(1, Math.round(dur * FPS));
        const pad = 8;
        const barX = pad + 2;
        const barY = y + 22;
        const barW = width - (pad + 6) * 2;
        const barH = 16;
        this.last_y = y;
        this._geom = { barX, barY, barW, barH, total, n };

        ctx.save();
        // frame band
        ctx.fillStyle = "rgba(0,0,0,0.25)";
        if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(0, y, width, h, 4); ctx.fill(); }
        else ctx.fillRect(0, y, width, h);

        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.font = "9px sans-serif";
        // second ticks
        const seconds = Math.floor(dur);
        for (let s = 0; s <= seconds; s++) {
            const x = barX + (barW * (s * FPS)) / total;
            ctx.fillStyle = s % 5 === 0 ? "rgba(255,255,255,0.55)" : "rgba(255,255,255,0.22)";
            ctx.fillRect(x - 0.5, barY + barH, 1, 4);
            if (s % 5 === 0) {
                ctx.fillStyle = "rgba(255,255,255,0.6)";
                ctx.fillText(s + "s", x, barY + barH + 5);
            }
        }

        // bar
        ctx.fillStyle = "rgba(120,120,120,0.35)";
        if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(barX, barY, barW, barH, barH / 2); ctx.fill(); }
        else ctx.fillRect(barX, barY, barW, barH);

        // markers: filled when the slot carries a batch picture
        const connected = imagesConnected(node);
        const ranks = slotRanks(node, n, total, state.batch);
        ctx.font = "bold 10px sans-serif";
        for (let i = 0; i < n; i++) {
            const frame = frameOf(node, i, total);
            const x = barX + (barW * frame) / total;
            const filled = connected && ranks.has(i) && (state.batch == null || ranks.get(i) < state.batch);
            const selected = state.selected === i;
            ctx.beginPath();
            ctx.arc(x, barY + barH / 2, selected ? 8 : 7, 0, Math.PI * 2);
            if (filled) {
                ctx.fillStyle = "#e6a23c";
                ctx.fill();
                ctx.fillStyle = "#1e1e1e";
            } else {
                ctx.fillStyle = "#3a3a3a";
                ctx.fill();
                ctx.strokeStyle = selected ? "#ffffff" : "#bbbbbb";
                ctx.lineWidth = 1.5;
                ctx.stroke();
                ctx.fillStyle = "#dddddd";
            }
            ctx.fillText(String(i + 1), x, barY + barH / 2 - 5);
            if (selected || this._drag === i) {
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = this._drag === i ? 2 : 1.5;
                ctx.beginPath();
                ctx.arc(x, barY + barH / 2, 11, 0, Math.PI * 2);
                ctx.stroke();
            }
        }

        ctx.fillStyle = "rgba(255,255,255,0.45)";
        ctx.textAlign = "left";
        ctx.fillText("click: add keyframe   drag: move", pad + 2, y + 4);
        ctx.textAlign = "right";
        const imgNote = state.batch != null ? `   ${state.batch} img` : "";
        ctx.fillText(dur.toFixed(2) + "s / " + total + "f" + imgNote, width - pad - 6, y + 4);
        ctx.restore();
    };

    w.mouse = function (event, pos, node) {
        const g = this._geom;
        if (!g || this.hidden) return false;
        const y = pos[1], x = pos[0];
        if (y < this.last_y || y > this.last_y + WIDGET_H) return false;
        const type = event.type;
        const down = type === "pointerdown" || type === "mousedown";
        const move = type === "pointermove" || type === "mousemove";
        const up = type === "pointerup" || type === "mouseup";

        if (down && event.button === 0) {
            let hit = -1, best = 11;
            for (let i = 0; i < g.n; i++) {
                const frame = frameOf(node, i, g.total);
                const mx = g.barX + (g.barW * frame) / g.total;
                const d = Math.abs(x - mx);
                if (d < best) { best = d; hit = i; }
            }
            if (hit >= 0) {
                this._drag = hit;
                if (state.selected !== hit) {
                    state.selected = hit;
                    sync?.();
                }
                this.triggerDraw?.();
                return true;
            }
            if (x >= g.barX && x <= g.barX + g.barW) {
                const frame = Math.round(((x - g.barX) / g.barW) * g.total);
                const i = addSlotAt(Math.max(0, Math.min(g.total - 1, frame)));
                if (i >= 0 && state.selected !== i) {
                    state.selected = i;
                    sync?.();
                }
                this.triggerDraw?.();
                return true;
            }
        } else if (move && this._drag != null) {
            const fw = slotWidget(node, `kf_frame_${this._drag}`);
            if (fw) {
                const frame = Math.round(((x - g.barX) / g.barW) * g.total);
                fw.value = Math.max(0, Math.min(g.total - 1, frame));
                this.triggerDraw?.();
            }
            return true;
        } else if (up) {
            const was = this._drag != null;
            this._drag = null;
            return was;
        }
        return false;
    };
    return w;
}

app.registerExtension({
    name: "bbnodes.minimax_timeline",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "MiniMaxH3Timeline") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            const count = this.widgets.find((w) => w.name === "slot_count");
            const duration = this.widgets.find((w) => w.name === "duration");

            const state = { selected: 0, batch: null };
            this._bbTimelineState = state;
            const syncFn = () => {
                const countNow = this.widgets?.find((w) => w.name === "slot_count");
                if (!countNow) return;
                const n = slotCount(this);
                // only the selected slot's widget group shows; the timeline dot
                // is the selector. Hidden slots keep their values.
                if (state.selected >= n) state.selected = Math.max(0, n - 1);
                for (const input of this.inputs) {
                    const m = input.name?.match(SLOT_RE);
                    if (m) input.hidden = Number(m[2]) >= n || Number(m[2]) !== state.selected;
                }
                for (const widget of this.widgets) {
                    const m = widget.name?.match(SLOT_RE);
                    if (m) widget.hidden = Number(m[2]) >= n || Number(m[2]) !== state.selected;
                }
                this.onResize?.();
                this.setDirtyCanvas(true, true);
            };

            const timeline = makeTimelineWidget(this, count, duration, syncFn, state);
            // the timeline reads best right under slot_count
            const order = this.widgets.indexOf(count);
            this.widgets.splice(this.widgets.indexOf(timeline), 1);
            this.widgets.splice(order + 1, 0, timeline);

            const chain = (widget) => {
                if (!widget) return;
                const orig = widget.callback;
                widget.callback = function () {
                    const result = orig?.apply(this, arguments);
                    syncFn();
                    return result;
                };
            };
            chain(count);
            chain(duration);
            const onConfigure = this.onConfigure;
            this.onConfigure = function () {
                const result = onConfigure?.apply(this, arguments);
                syncFn();
                return result;
            };
            syncFn();
            return r;
        };

        // the backend echoes the anchored picture count with the execution
        // result so the markers can show which slots carry a picture
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            const state = this._bbTimelineState;
            // custom UI values arrive as lists, like every other node's ui output
            const batch = message?.kf_batch?.[0];
            if (state && batch !== undefined) {
                state.batch = Number(batch);
                this.widgets?.find((w) => w.name === "bb_timeline")?.triggerDraw?.();
            }
            return r;
        };
    },
});
