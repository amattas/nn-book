const { chromium } = require("playwright");
const assert = require("node:assert/strict");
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
    const cases = JSON.parse(
      require("fs").readFileSync("web/experiment-cases.json", "utf8"),
    );

    for (const width of [1366, 360]) {
      const found = new Set();
      await page.setViewportSize({ width, height: 850 });
      for (const k of [
        "index",
        "foreword",
        "guide",
        ...Array.from({ length: 31 }, (_, i) => String(i + 1).padStart(2, "0")),
        "reference",
        "concepts",
        "contributors",
        "errata",
      ]) {
        await go(k);
        const size = await page.evaluate(
          () => document.documentElement.scrollWidth,
        );
        if (size > width) errors.push([k, width, size]);
        assert.equal(await page.locator("#sidebar").isVisible(), width > 600);
        const forms = await page
          .locator(".experiment")
          .evaluateAll((forms) =>
            forms.map((f) => [
              f.dataset.figure,
              f.querySelector("output").textContent,
            ]),
          );
        for (const [id, text] of forms) {
          found.add(id);
          if (!text.includes(cases[id])) errors.push([id, text, cases[id]]);
        }
        const bad = await page.evaluate(async () => {
          const problems = [];
          for (const f of document.querySelectorAll(".experiment")) {
            const out = f.querySelector("output"),
              original = out.textContent;
            for (const input of f.querySelectorAll("select")) {
              input.selectedIndex = input.options.length - 1;
              input.dispatchEvent(new Event("change", { bubbles: true }));
              if (
                !out.textContent ||
                /NaN|undefined\b|Infinity/.test(out.textContent)
              )
                problems.push([f.dataset.figure, out.textContent]);
            }
            f.reset();
            await new Promise(requestAnimationFrame);
            if (out.textContent !== original)
              problems.push([f.dataset.figure, "reset failed"]);
          }
          return problems;
        });
        errors.push(...bad);
        if (["01", "03", "06", "18", "29", "31"].includes(k)) {
          const id = {
            "01": "01-1",
            "03": "03-2",
            "06": "06-1",
            18: "18-3",
            29: "29-1",
            31: "31-1",
          }[k];
          const pilot = page.locator('[data-figure="' + id + '"]');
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
          if (k === "18") {
            await select.selectOption("2");
            assert.match(await o.textContent(), /13456/);
          }
          if (k === "03" || k === "06") {
            await select.selectOption("Helpers");
            assert.doesNotMatch(await o.textContent(), /wrong/);
          }
          if (k === "01") {
            await select.selectOption({ index: 2 });
            assert.equal(await page.locator("#chosen-event").count(), 1);
          }
        }
      }
      assert.deepEqual([...found].sort(), Object.keys(cases).sort());
      console.log(found.size, "exercises tested at", width);
      await go("29");
      if (width === 360) {
        await page.locator("[aria-controls=sidebar]").click();
        await page.keyboard.press("Escape");
        assert.equal(
          await page.evaluate(() =>
            document.activeElement.getAttribute("aria-controls"),
          ),
          "sidebar",
        );
      } else {
        await page.locator("[aria-controls=sidebar]").click();
        await page.reload();
        assert.equal(await page.locator("#sidebar").isVisible(), false);
        await page.locator("[aria-controls=sidebar]").click();
      }
    }
    const noScripts = await b.newPage({
      javaScriptEnabled: false,
      viewport: { width: 360, height: 800 },
    });
    for (const k of ["01", "03", "06", "18", "29", "31"]) {
      await noScripts.goto(
        require("node:url").pathToFileURL("site/" + k + ".html").href,
      );
      assert.ok((await noScripts.locator("a.art img[alt]").count()) > 0);
      assert.ok((await noScripts.locator("#going-deeper nav > a").count()) === 2);
      assert.equal(await noScripts.locator(".experiment").count(), 0);
    }
    await noScripts.close();
    assert.deepEqual(errors, []);
    console.log("All reader layouts, pilot controls and navigation passed");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
