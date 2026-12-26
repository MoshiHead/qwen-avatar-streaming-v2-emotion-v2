// The avatar player of both pages: every frame reaches the screen, in order, also when a picture is decoded a little late.
//     node tools/dev/test_player_page.js
// Before 2026-12-26 a frame that was not decoded at its due time was thrown away: with a thin network buffer 28 % of the frames were
// lost, which made emotion changes look like jumps. This runs the pages' own draw function on a simulated 60 Hz screen.
const fs = require('fs'), path = require('path'); const root = path.join(__dirname, '..', '..', 'integration', 'qwen_duplex'); let bad = 0;
for (const [file, fn] of [['avatar_page.html', 'drawLoop'], ['page.html', 'avDraw']]) {
  const h = fs.readFileSync(path.join(root, file), 'utf8').replace(/\r/g, '');
  const i = h.indexOf('function ' + fn + '(){'), j = h.indexOf('requestAnimationFrame(' + fn + ');\n}', i), src = h.slice(i, h.indexOf('}', j) + 1);
  for (const [name, buffer, slow] of [['thin buffer', .015, .035], ['normal buffer', .12, .01]]) {
    const shown = [], N = 250, dec = [], av = { frames: [] }; let now = 0, closed = 0, seed = 1;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, pac = { get currentTime() { return now; } };
    const draw = b => { if (b.shut) bad = 1; shown.push(b.id); };
    const run = new Function('pac', 'av', 'outLatency', 'drawBitmap', 'vctx', 'vid', 'requestAnimationFrame', src + '\nreturn ' + fn)(
      pac, av, () => 0, draw, { drawImage: draw }, { style: {} }, () => { });
    for (let k = 0; k < N; k++) { const a = Math.floor(k / 2) * .08; dec.push({ a, t: a + buffer + (k % 2) * .04, ready: a + .005 + rnd() * slow, id: k }); }
    for (now = 0; now < N * .04 + .3; now += 1 / 60) {
      for (const d of dec) {
        if (!d.fr && d.a <= now) { d.fr = { t: d.t, bmp: null }; av.frames.push(d.fr); }
        if (d.fr && !d.fr.bmp && !d.done && d.ready <= now) { d.done = 1; d.fr.bmp = { id: d.id, close() { this.shut = 1; closed++; } }; }
      }
      run();
    }
    const ok = shown.length >= N - 2 && shown.every((x, q) => !q || x > shown[q - 1]) && !av.frames.length && closed === N;
    console.log((ok ? 'PASS ' : 'FAIL ') + `${file}, ${name}: ${shown.length} of ${N} frames shown in order, all pictures freed`); if (!ok) bad = 1;
  }
}
console.log(bad ? 'FAILED' : 'ALL PLAYER CHECKS PASSED'); process.exit(bad);
