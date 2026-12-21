const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { readFileSync, writeFileSync } = require("node:fs");
const cases = require("./experiment-cases.json");
const fullAlt = require("./alt.json");
const clues = {
  "15-1": "One generated face with a smile and a yellow shirt.",
  "22-1": "A yellow head crop, a dimmed yellow bird, a grey wing crop and a flipped grey bird.",
  "23-1": "Both models see “the” before a missing noun.",
  "26-1": "A shows black and white dog heads. B reverses them.",
};

// Compare what the reader sees. A clipped image still has its full layout box.
// SVG paths can rasterize slightly differently across Chromium builds.
async function checkCrop(page, image, id, state) {
  const name = id + "-" + state;
  const fixture = readFileSync(__dirname + "/experiment-fixtures/" + name + ".png");
  // A fractional origin can add a row to a screenshot after adjacent copy wraps.
  await image.evaluate(el => {
    const { x, y } = el.getBoundingClientRect();
    el.style.position = "relative";
    el.style.left = (Math.round(x) - x) + "px";
    el.style.top = (Math.round(y) - y) + "px";
  });
  const screenshot = await image.screenshot();
  // UPDATE_FIXTURES=22-1-hidden,22-1-revealed refreshes fixtures after an intended figure change.
  if ((process.env.UPDATE_FIXTURES || "").split(",").includes(name)) {
    writeFileSync(__dirname + "/experiment-fixtures/" + name + ".png", screenshot);
  }
  await image.evaluate(el => {
    for (const prop of ["position", "left", "top"]) el.style.removeProperty(prop);
  });
  const mismatch = await page.evaluate(async ([expected, actual, name]) => {
    async function pixels(png) {
      const image = new Image();
      image.src = "data:image/png;base64," + png;
      await image.decode();
      const canvas = document.createElement("canvas");
      const w = canvas.width = image.width;
      const h = canvas.height = image.height;
      const context = canvas.getContext("2d");
      context.drawImage(image, 0, 0);
      return context.getImageData(0, 0, w, h);
    }
    const a = await pixels(expected);
    const b = await pixels(actual);
    if (a.width !== b.width || a.height !== b.height) return 1;
    let changed = 0;
    for (let i = 0; i < b.data.length; i += 4) {
      // Small regions of text can leak an answer below the overall tolerance.
      // In particular, the verb in 23-1 starts at 483/900 of the width.
      const x = ((i / 4) % b.width) / b.width;
      const y = Math.floor(i / 4 / b.width) / b.height;
      if (b.data[i] < 240 &&
          ((name === "22-1-hidden" && y < 0.16) ||
           (name === "23-1-hidden" && x >= 483 / 900))) return 1;
      if (Math.abs(a.data[i] - b.data[i]) > 32 ||
          Math.abs(a.data[i + 1] - b.data[i + 1]) > 32 ||
          Math.abs(a.data[i + 2] - b.data[i + 2]) > 32) changed++;
    }
    return changed / (b.width * b.height);
  }, [fixture.toString("base64"), screenshot.toString("base64"), name]);
  assert.ok(mismatch < 0.01, name + " changed by " + mismatch);
}

async function checkClue(page, id) {
  const src = "assets/" + id + ".svg";
  const image = page.locator('img[src="' + src + '"]');
  const link = page.locator("a.art").filter({ has: image });
  const form = page.locator('form[data-figure="' + id + '"]');
  await page.evaluate(() => document.fonts.ready);
  await image.scrollIntoViewIfNeeded();
  for (const state of ["hidden", "revealed"]) {
    const covered = state === "hidden";
    if (!covered) {
      for (const [label, value] of Object.entries(cases[id].select))
        await form.getByLabel(label).selectOption(value);
    }
    const name = covered ? clues[id] : fullAlt[id];
    assert.equal(await link.getAttribute("aria-label"), null);
    assert.equal(await link.getAttribute("href"), covered ? null : src);
    assert.equal(await link.getByRole("img", { name, exact: true }).count(), 1);
    assert.equal(await page.getByRole("link", {
      name: fullAlt[id], exact: true,
    }).count(), covered ? 0 : 1);
    await checkCrop(page, image, id, state);
    if (covered) {
      await page.emulateMedia({ media: "print" });
      await page.waitForFunction(src => {
        const img = document.querySelector('img[src="' + src + '"]');
        return img.style.clipPath === "" && img.closest("a").hasAttribute("href");
      }, src);
      await page.emulateMedia({ media: "screen" });
      await page.waitForFunction(src => {
        const img = document.querySelector('img[src="' + src + '"]');
        return img.style.clipPath !== "" && !img.closest("a").hasAttribute("href");
      }, src);
    }
    // Start just before the image, regardless of any links in the caption.
    await link.evaluate(el => {
      const figure = el.closest("figure");
      figure.tabIndex = -1;
      figure.focus();
    });
    await page.keyboard.press("Tab");
    assert.equal(await link.evaluate(el => el === document.activeElement), !covered, id);
  }
  await page.keyboard.press("Enter");
  await page.waitForURL("**/" + src);
}

(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
  });
  try {
    const page = await b.newPage(),
      errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    const go = (k) =>
      page.goto(require("node:url").pathToFileURL("site/" + k + ".html").href);

    for (const width of [1366, 360]) {
      const found = new Set();
      let worked = 0;
      await page.setViewportSize({ width, height: 850 });
      for (const k of [
        "index",
        "foreword",
        "guide",
        ...Array.from({ length: 31 }, (_, i) => String(i + 1).padStart(2, "0")),
        "reference",
        "concepts",
        "subject-index",
        "contributors",
        "errata",
      ]) {
        await go(k);
        const checks = await page.locator("main .check").all();
        if (/^\d\d$/.test(k)) assert.ok(checks.length, k + " lacks a worked problem");
        for (const check of checks) {
          const summary = check.locator("details > summary");
          const answer = check.locator("details > p").first();
          assert.ok(await check.locator(".prompt > p").first().isVisible(), k);
          assert.equal(await summary.innerText(), "Solution", k);
          assert.equal(await answer.isVisible(), false, k);
          await summary.press("Enter");
          assert.ok(await answer.isVisible(), k);
          assert.ok(await check.evaluate(el => el.scrollWidth <= el.clientWidth), k);
          await summary.press("Enter");
          assert.equal(await answer.isVisible(), false, k);
          worked++;
        }
        const size = await page.evaluate(
          () => document.documentElement.scrollWidth,
        );
        if (size > width) errors.push([k, width, size]);
        assert.equal(await page.locator("#sidebar").isVisible(), width > 600);
        const ids = await page.locator(".experiment").evaluateAll(
          forms => forms.map(f => f.dataset.figure),
        );
        for (const id of ids) found.add(id);
        const bad = await page.evaluate(async (cases) => {
          const problems = [];
          for (const f of document.querySelectorAll(".experiment")) {
            const id = f.dataset.figure;
            const test = cases[id];
            const out = f.querySelector("output");
            const original = out.textContent;
            const inputs = [...f.querySelectorAll("select")];
            const defaults = inputs.map(input => input.value);
            if (f.getAttribute("aria-labelledby") !== f.querySelector("strong").id ||
                out.getAttribute("for") !== inputs.map(input => input.id).join(" "))
              problems.push([id, "missing form or output label"]);
            if (!test) {
              problems.push([id, "missing exercise test"]);
              continue;
            }
            if (!original.includes(test.default))
              problems.push([id, "wrong default", original, test.default]);

            function change(input, value) {
              input.value = value;
              input.dispatchEvent(new Event("change", { bubbles: true }));
              if (!out.textContent || /NaN|undefined\b|Infinity/.test(out.textContent))
                problems.push([id, out.textContent]);
            }
            async function reset() {
              f.reset();
              await new Promise(requestAnimationFrame);
              if (out.textContent !== original ||
                  inputs.some((input, i) => input.value !== defaults[i]))
                problems.push([id, "reset failed"]);
            }
            for (const [label, value] of Object.entries(test.select)) {
              const input = inputs.find(
                el => el.labels[0].firstChild.textContent.trim() === label,
              );
              if (!input || input.value === value ||
                  ![...input.options].some(option => option.value === value))
                problems.push([id, "invalid non-default choice", label, value]);
              else change(input, value);
            }
            if (original.includes(test.expected) || !out.textContent.includes(test.expected))
              problems.push([id, "wrong result", out.textContent, test.expected]);
            await reset();
            for (const input of inputs) change(input, input.options[input.length - 1].value);
            await reset();
          }
          return problems;
        }, cases);
        errors.push(...bad);
        if (["01", "03", "06", "19", "29", "31"].includes(k)) {
          const id = {
            "01": "01-1",
            "03": "03-2",
            "06": "06-1",
            19: "19-3",
            29: "29-1",
            31: "31-1",
          }[k];
          const pilot = page.locator('form[data-figure="' + id + '"]');
          let o = pilot.locator("output");
          assert.equal(await o.count(), 1);
          let select = pilot.locator("select").first();
          if (k === "29") {
            await select.selectOption("0.6");
            assert.match(await o.textContent(), /Tie/);
          }
          if (k === "31") {
            await select.selectOption("7");
            assert.match(await o.textContent(), /82\.9%/);
          }
          if (k === "19") {
            await select.selectOption("2");
            assert.match(await o.textContent(), /13456/);
          }
          if (k === "03" || k === "06") {
            if (k === "03") {
              assert.equal(await pilot.getByLabel("Coordinates").count(), 0);
              await pilot.getByLabel("Rule").selectOption("AND");
              await pilot.getByLabel("Cutoff").selectOption("1.5");
            } else {
              await select.selectOption("Helper outputs (Chapter 6)");
            }
            assert.doesNotMatch(await o.textContent(), /Mistakes/);
            await pilot.getByLabel("Show").selectOption("Reveal");
            assert.match(await o.textContent(), /Mistakes: 0 of 4/);
          }
          if (k === "01") {
            await select.selectOption({ index: 2 });
            assert.equal(await page.locator("#chosen-event").count(), 1);
          }
        }
      }
      assert.deepEqual([...found].sort(), Object.keys(cases).sort());
      console.log(found.size, "interactive figures and", worked, "worked problems tested at", width);
      await go("subject-index");
      await page.locator('.alphabet a[href="#letter-B"]').press("Enter");
      await page.locator("#term-BPTT a").press("Enter");
      await page.waitForURL("**/subject-index.html#term-backpropagation_through_time");
      await page.locator("#term-backpropagation_through_time > a").first().press("Enter");
      await page.waitForURL("**/08.html#idx-backpropagation_through_time-*");
      assert.ok(await page.locator("p:has(.index-point:target)").isVisible());
      await go("29");
      const toggle = page.locator("[aria-controls=sidebar]");
      const sidebar = page.locator("#sidebar");
      if (width === 360) {
        for (const key of ["Escape", "Enter"]) {
          await toggle.click();
          // Close contents has initial focus in the drawer.
          await page.keyboard.press(key);
          assert.equal(await sidebar.isVisible(), false);
          assert.ok(await toggle.evaluate(el => el === document.activeElement));
        }
        await toggle.click();
        await sidebar.locator('a[href="#primary-reading"]').press("Enter");
        await page.waitForURL("**/29.html#primary-reading");
        assert.equal(await sidebar.isVisible(), false);
        await page.keyboard.press("Tab");
        assert.ok(await page.evaluate(() => {
          const focus = document.activeElement;
          const from = document.querySelector("#primary-reading");
          const to = document.querySelector("#further-reading");
          return from.compareDocumentPosition(focus) & Node.DOCUMENT_POSITION_FOLLOWING &&
            to.compareDocumentPosition(focus) & Node.DOCUMENT_POSITION_PRECEDING;
        }), "Tab after the drawer link should reach a primary reading");
      } else {
        await page.keyboard.press("Escape");
        assert.equal(await sidebar.isVisible(), true);
        await toggle.click();
        await page.reload();
        assert.equal(await sidebar.isVisible(), false);
        await toggle.click();
      }
    }
    await page.setViewportSize({ width: 1366, height: 850 });
    for (const id of Object.keys(clues)) {
      await go(id.slice(0, 2));
      await checkClue(page, id);
    }
    const noScripts = await b.newPage({
      javaScriptEnabled: false,
      viewport: { width: 360, height: 800 },
    });
    for (const k of ["01", "03", "06", "15", "19", "22", "23", "26", "29", "31"]) {
      await noScripts.goto(
        require("node:url").pathToFileURL("site/" + k + ".html").href,
      );
      assert.ok((await noScripts.locator("a.art img[alt]").count()) > 0);
      assert.ok((await noScripts.locator("#going-deeper nav > a").count()) === 2);
      assert.equal(await noScripts.locator(".experiment").count(), 0);
      const id = k + "-1";
      if (id in clues) {
        const link = noScripts.getByRole("link", { name: fullAlt[id], exact: true });
        assert.equal(await link.getAttribute("href"), "assets/" + id + ".svg");
      }
    }
    await noScripts.close();
    assert.deepEqual(errors, []);
    console.log("Reader layouts, exercise cases, clue images and navigation passed");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
