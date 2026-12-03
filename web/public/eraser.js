export function manualEraser(art, overlay, ring, size, send) {
  const paper = art.parentElement;
  const context = overlay.getContext('2d');
  const pending = [];
  let enabled = false, draft, pointer;
  let latestEdit = 0, latestBackdrop = 0, shownBackdrop = 0;

  function redraw() {
    const { width, height } = overlay;
    context.clearRect(0, 0, width, height);
    context.fillStyle = context.strokeStyle = '#000';
    context.lineCap = context.lineJoin = 'round';
    for (const stroke of draft ? [...pending, draft] : pending) {
      const radius = stroke.radius / 1000 * height;
      const [[x, y], ...rest] = stroke.points;
      context.beginPath();
      if (rest.length) {
        context.lineWidth = radius * 2;
        context.moveTo(x / 1000 * width, y / 1000 * height);
        for (const [px, py] of rest) context.lineTo(px / 1000 * width, py / 1000 * height);
        context.stroke();
      } else {
        context.arc(x / 1000 * width, y / 1000 * height, radius, 0, 2 * Math.PI);
        context.fill();
      }
    }
  }

  function showRing(x, y, height) {
    const diameter = (draft?.radius ?? size.valueAsNumber) / 1000 * height * 2;
    ring.style.width = ring.style.height = `${diameter}px`;
    ring.style.left = `${x / 10}%`;
    ring.style.top = `${y / 10}%`;
    ring.hidden = false;
  }

  function trace(event) {
    const rect = art.getBoundingClientRect();
    const coordinate = (offset, extent) => Math.round(Math.max(0, Math.min(1, offset / extent)) * 1000);
    const samples = event.getCoalescedEvents?.();
    for (const sample of samples?.length ? samples : [event]) {
      const x = coordinate(sample.clientX - rect.left, rect.width);
      const y = coordinate(sample.clientY - rect.top, rect.height);
      showRing(x, y, rect.height);
      if (!draft) continue;
      const last = draft.points.at(-1);
      if (last && Math.hypot(last[0] - x, last[1] - y) < 3 && event.type !== 'pointerup') continue;
      if (last?.[0] === x && last[1] === y) continue;
      if (draft.points.length === 180) draft.points = draft.points.filter((_, index) => index % 2 === 0 || index === 179);
      draft.points.push([x, y]);
    }
    if (draft) redraw();
  }

  function cancel() {
    const id = pointer;
    pointer = draft = undefined;
    if (id !== undefined && art.hasPointerCapture(id)) art.releasePointerCapture(id);
    ring.hidden = true;
  }

  function acknowledge() {
    if (latestBackdrop !== shownBackdrop || !pending.length || pending[0].edit > latestEdit) return;
    while (pending.length && pending[0].edit <= latestEdit) pending.shift();
    redraw();
  }

  art.addEventListener('pointerdown', (event) => {
    if (!enabled || event.button !== 0 || draft || pending.length >= 8) return;
    event.preventDefault();
    pointer = event.pointerId;
    draft = { radius: size.valueAsNumber, points: [] };
    art.setPointerCapture(pointer);
    trace(event);
  });
  art.addEventListener('pointermove', (event) => {
    if (enabled && (pointer === undefined || pointer === event.pointerId)) trace(event);
  });
  art.addEventListener('pointerleave', () => { if (!draft) ring.hidden = true; });
  art.addEventListener('pointerup', (event) => {
    if (pointer !== event.pointerId) return;
    trace(event);
    const stroke = draft;
    cancel();
    stroke.edit = Math.max(latestEdit, pending.at(-1)?.edit ?? 0) + 1;
    if (send([stroke.radius, ...stroke.points.flat()])) pending.push(stroke);
    redraw();
  });
  for (const type of ['pointercancel', 'lostpointercapture']) {
    art.addEventListener(type, (event) => {
      if (pointer === event.pointerId) {
        cancel();
        redraw();
      }
    });
  }

  return {
    sync(active, edits, backdrop) {
      if (enabled && !active) {
        cancel();
        redraw();
      }
      enabled = active;
      latestEdit = edits;
      latestBackdrop = backdrop;
      paper.toggleAttribute('data-erasing', active);
      acknowledge();
    },
    displayed(backdrop) {
      shownBackdrop = backdrop;
      if (pending.length) acknowledge();
    },
    reset() {
      cancel();
      pending.length = 0;
      redraw();
    },
  };
}
