import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { chromium } from "playwright-core";

const origin = process.env.READING_BASE_URL || "http://127.0.0.1:3000";
let browser;
before(async () => { browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH }); });
after(async () => { await browser?.close(); });

async function article(t, route, options = {}) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce", ...options });
  t.after(() => context.close());
  await context.route("**/*", route => new URL(route.request().url()).origin === new URL(origin).origin
    ? route.continue() : route.abort());
  const page = await context.newPage();
  assert.equal((await page.goto(origin + route, { waitUntil: "networkidle" })).status(), 200);
  return page;
}

async function open(page, id) {
  const tool = page.locator(`[data-reading-tool="${id}"]`);
  const details = tool.locator("details");
  await details.waitFor();
  if (!await details.evaluate(d => d.open)) await details.locator("summary").click();
  await tool.locator(".reading-tool-body > :not([role='status'])").first().waitFor();
  return tool;
}

test("the home page gives About a full row and keeps the mobile reading order", async t => {
  const page = await article(t, "/");
  for (const width of [1280, 1024, 1023, 390]) {
    await page.setViewportSize({ width, height: 844 });
    const layout = await page.getByRole("main").evaluate(async main => {
      await new Promise(requestAnimationFrame);
      const headings = [...main.querySelectorAll("h2")];
      const heading = name => headings.find(el => el.textContent === name);
      const portrait = main.querySelector("img").getBoundingClientRect();
      const skills = heading("Skills").parentElement.getBoundingClientRect();
      const about = heading("About").parentElement.getBoundingClientRect();
      const text = heading("About").nextElementSibling.getBoundingClientRect();
      const career = heading("Career").getBoundingClientRect();
      const education = heading("Education").getBoundingClientRect();
      return {
        fullWidth: Math.abs(text.left - career.left) <= 1 && Math.abs(text.right - education.right) <= 1,
        wide: portrait.right <= skills.left && Math.max(portrait.bottom, skills.bottom) <= about.top
          && about.bottom <= career.top && Math.abs(career.top - education.top) <= 1,
        stacked: portrait.bottom <= about.top && about.bottom <= skills.top
          && skills.bottom <= career.top && career.bottom <= education.top,
      };
    });
    assert.ok(layout.fullWidth, `About leaves part of the row empty at ${width}px`);
    assert.ok(width >= 1024 ? layout.wide : layout.stacked, `Unexpected section order at ${width}px`);
  }
});

test("teaching pages link only the published assignment files", async t => {
  for (const [slug, expected] of [
    ["comp335", []],
    ["comp5361", [
      "/assets/teaching/comp5361/assignments/Programming_Assignment1_Comp5361.zip",
      "/assets/teaching/comp5361/assignments/Programming_Assignment2_Comp5361.pdf",
    ]],
  ]) {
    const page = await article(t, `/teaching/${slug}`);
    const hrefs = await page
      .locator('a[href^="/assets/teaching/"]')
      .evaluateAll(nodes => nodes.map(node => node.getAttribute("href")));
    assert.deepEqual(hrefs, expected, `${slug} resources`);

    const responses = await page.evaluate(async paths => Promise.all(paths.map(async path => {
      const response = await fetch(path, { method: "HEAD" });
      return {
        path,
        status: response.status,
        type: response.headers.get("content-type") || "",
      };
    })), hrefs);

    for (const response of responses) {
      assert.equal(response.status, 200, response.path);
      assert.match(response.type, /^(application\/pdf|application\/zip)\b/, response.path);
    }
  }
});

test("project cards keep their descriptions and action links inside the card padding", async t => {
  const page = await article(t, "/projects");
  const cards = page.locator("main .rounded-xl");
  await cards.first().waitFor();
  for (const [width, stacked] of [[768, false], [782, false], [320, true], [767, false], [1280, false]]) {
    await page.setViewportSize({ width, height: 649 });
    const layouts = await cards.evaluateAll(async cards => {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      return cards.map(card => {
        const box = card.getBoundingClientRect();
        const style = getComputedStyle(card);
        const left = box.left + card.clientLeft + parseFloat(style.paddingLeft);
        const right = box.left + card.clientLeft + card.clientWidth - parseFloat(style.paddingRight);
        const heading = card.querySelector("h3");
        const media = card.querySelector("img, video").getBoundingClientRect();
        const details = document.createRange();
        details.selectNodeContents(card);
        const bounds = details.getBoundingClientRect();
        return {
          title: heading.textContent,
          fits: bounds.left >= left - 1 && bounds.right <= right + 1,
          stacked: heading.getBoundingClientRect().top >= media.bottom - 1,
        };
      });
    });
    for (const layout of layouts) {
      assert.ok(layout.fits, `${layout.title}: text or links outside the padding at ${width}px`);
      assert.equal(layout.stacked, stacked, `${layout.title}: thumbnail placement at ${width}px`);
    }
  }
});

test("long project descriptions use the space below their thumbnails", async t => {
  const page = await article(t, "/projects");
  const description = page.getByText(/^This is a study based on the paper/);
  for (const [width, startsBesideImage] of [[1000, true], [782, false]]) {
    await page.setViewportSize({ width, height: 649 });
    const layout = await description.evaluate(async el => {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const card = el.closest(".rounded-xl");
      const media = card.querySelector("video, img").getBoundingClientRect();
      const left = card.getBoundingClientRect().left + card.clientLeft + parseFloat(getComputedStyle(card).paddingLeft);
      const text = document.createRange();
      text.selectNodeContents(el);
      const lines = [...text.getClientRects()].filter(rect => rect.width > 0);
      return {
        beside: lines[0].top < media.bottom && lines[0].left >= media.right - 1,
        usesFullRow: lines.some(line => line.top >= media.bottom && Math.abs(line.left - left) <= 1),
      };
    });
    assert.deepEqual(layout, { beside: startsBesideImage, usesFullRow: true }, `Description flow at ${width}px`);
  }
});

test("expanded publication citations wrap inside their cards and leave Copy accessible", async t => {
  const page = await article(t, "/publication", { viewport: { width: 1032, height: 900 } });
  for (const title of [/^Model breadcrumbs:/, /^Reliability of CKA/]) {
    const card = page.locator("main .rounded-xl").filter({ has: page.getByRole("heading", { name: title }) });
    const cite = card.getByRole("button", { name: "Cite", exact: true });
    await cite.click();
    const pre = card.locator("pre");
    await pre.waitFor();
    for (const width of [1032, 1024, 1280, 320]) {
      await page.setViewportSize({ width, height: 900 });
      const layout = await card.evaluate(async el => {
        await new Promise(requestAnimationFrame);
        const pre = el.querySelector("pre");
        const copy = el.querySelector('button[aria-label="Copy citation"]').getBoundingClientRect();
        const card = el.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(pre);
        const fits = rect => rect.left >= card.left - 1 && rect.right <= card.right + 1;
        return {
          textFits: fits(range.getBoundingClientRect()),
          copyFits: fits(copy) && copy.top >= pre.getBoundingClientRect().bottom - 1,
          overflow: pre.scrollWidth - pre.clientWidth,
        };
      });
      assert.ok(layout.textFits, `BibTeX extends outside the card at ${width}px`);
      assert.ok(layout.copyFits, `Copy does not fit below the citation at ${width}px`);
      assert.ok(layout.overflow <= 1, `BibTeX needs horizontal scrolling at ${width}px`);
    }
    await cite.click();
    assert.ok(await pre.isHidden());
  }
});

test("Abstract and Cite span the full card below the responsive publication header", async t => {
  const page = await article(t, "/publication");
  const card = page.locator("main .rounded-xl").first();
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    for (const name of ["Abstract", "Cite"]) {
      await card.getByRole("button", { name, exact: true }).click();
      const layout = await card.evaluate(el => {
        const media = el.querySelector("img, video").getBoundingClientRect();
        const title = el.querySelector("h3").getBoundingClientRect();
        const controls = el.querySelector("button").parentElement.getBoundingClientRect();
        const panel = el.querySelector(".rounded-lg.border").getBoundingClientRect();
        return {
          sideBySide: title.left >= media.right,
          fullWidth: Math.abs(panel.left - media.left) < 1 && Math.abs(panel.right - title.right) < 1,
          belowHeader: panel.top >= Math.max(media.bottom, controls.bottom) - 1,
        };
      });
      assert.deepEqual(layout, { sideBySide: width === 1440, fullWidth: true, belowHeader: true },
        `${name} layout at ${width}px`);
    }
  }
});

test("report captions span their tables on both sides of the mobile layout switch", async t => {
  for (const slug of ["reinforcement-learning-cricket", "neural-turing-machines", "road-crossing-aid", "adam-convergence"]) {
    const page = await article(t, `/projects/${slug}`);
    const captions = page.locator("article table > caption");
    await captions.first().waitFor();
    for (const width of [320, 452, 529, 1440]) {
      await page.setViewportSize({ width, height: 844 });
      const narrow = await captions.evaluateAll(async captions => {
        await new Promise(requestAnimationFrame);
        return captions.filter(caption => {
          const box = caption.getBoundingClientRect();
          const table = caption.parentElement.getBoundingClientRect();
          return Math.abs(box.left - table.left) > 1 || Math.abs(box.right - table.right) > 1;
        }).map(caption => caption.textContent);
      });
      assert.deepEqual(narrow, [], `${slug} at ${width}px`);
    }
  }
});

test("short comparison headers keep whole words when the columns first fit", async t => {
  for (const [slug, role, name] of [
    ["adam-convergence", "columnheader", "Panel"],
    ["reinforcement-learning-cricket", "rowheader", "Team 1"],
  ]) {
    const page = await article(t, `/projects/${slug}`, { viewport: { width: 529, height: 844 } });
    const lines = await page.getByRole(role, { name, exact: true }).evaluate(cell => {
      const word = document.createRange();
      word.setStart(cell.firstChild, 0);
      word.setEnd(cell.firstChild, cell.textContent.split(" ")[0].length);
      return word.getClientRects().length;
    });
    assert.equal(lines, 1, `${name} starts with a broken word`);
  }
});

test("policy selections keep the source figure mapping and exact update lines", async t => {
  const page = await article(t, "/projects/policy-gradient-methods#compare-discount");
  await page.locator("#compare-discount details[open]").waitFor();
  const plots = await open(page, "policy-plots");
  for (let gamma = 1; gamma <= 9; gamma++) {
    await plots.getByRole("combobox").selectOption(String(gamma));
    for (const [i, id] of [gamma, gamma + 10, gamma + 20].entries()) {
      const original = page.locator(`#figure-${id} > a`);
      assert.equal(await plots.locator("img").nth(i).getAttribute("src"), await original.getAttribute("href"));
      assert.ok((await original.locator("img").getAttribute("alt")).includes(`gamma = 0.${gamma}`));
    }
  }
  const snippets = await open(page, "policy-updates");
  const functions = await page.locator("#policy-both pre, #policy-critic pre, #policy-one-step pre").allTextContents();
  for (const phase of ["trace", "critic", "actor"]) {
    await snippets.getByRole("combobox").selectOption(phase);
    for (const [i, slot] of (await snippets.locator(".reading-columns > div").all()).entries()) {
      if (phase === "trace" && i === 2) {
        assert.equal(await slot.locator("pre").count(), 0);
        assert.match(await slot.innerText(), /Not maintained/);
        continue;
      }
      const lines = (await slot.locator("code").textContent()).split("\n");
      for (const line of lines) assert.ok(functions[i].split("\n").includes(line), line);
      assert.ok(lines.some(l => (phase === "trace" ? /z_\w+=np.zeros/ : phase === "critic" ? /w=w\+/ : /theta=theta\+/).test(l)));
      assert.ok(await slot.locator("code .pl-k").count() > 0);
    }
  }
});

test("the selected start tile and stored transcript are not reconstructed simulations", async t => {
  const sr = await article(t, "/projects/successor-representation");
  await sr.locator('#future-occupancy-grid [data-choice="0"]').click();
  const state = await open(sr, "sr-state");
  assert.deepEqual(await state.locator("li").allTextContents(),
    ["(0, 0): probability 0.50", "(0, 1): probability 0.25", "(1, 0): probability 0.25"]);
  await sr.locator('#future-occupancy-grid [data-choice="15"]').click();
  assert.equal(await state.locator("li").textContent(), "(3, 3): probability 1.00");
  assert.equal(await state.locator(".reading-plate a").getAttribute("href"), "#figure-17");
  const road = await article(t, "/projects/road-crossing-aid");
  const book = await open(road, "road-episode");
  const frames = await road.locator(".report-storyboard > div").all();
  for (const [i, frame] of frames.entries()) {
    assert.equal(await book.locator("pre").textContent(), await frame.locator("pre").textContent());
    assert.equal(await book.locator("img").getAttribute("src"), await frame.locator("figure > a").getAttribute("href"));
    assert.ok((await book.getByRole("status").innerText()).includes(`reward: ${[-1,-2,-3,-4,-5,-6,4,4][i]}.`));
    if (i < 7) await book.getByRole("button", { name: "Next" }).click();
  }
  assert.ok(await book.getByRole("button", { name: "Next" }).isDisabled());
});

test("saved face crops stay paired and the four experiment keys select their original quadrants", async t => {
  const vae = await article(t, "/projects/variational-auto-encoders");
  const frames = await open(vae, "vae-frames");
  const slider = frames.getByRole("slider");
  await slider.focus();
  await vae.keyboard.press("Home");
  const visited = new Set();
  for (let n = 1; n <= 11; n++) {
    if (n > 1) await vae.keyboard.press("ArrowRight");
    const boxes = await frames.locator("svg").evaluateAll(nodes => nodes.map(n => [
      n.viewBox.baseVal.x, n.viewBox.baseVal.y, n.viewBox.baseVal.width, n.querySelector("image").getAttribute("href"),
    ]));
    assert.equal(boxes[0][0] - boxes[1][0], 12);
    assert.deepEqual(boxes.map(b => b[1]), [128,557]);
    assert.equal(boxes[0][2], boxes[1][2]);
    assert.ok(boxes.every(b => b[3].endsWith("/interpolation.webp")));
    visited.add(boxes[0][0]);
  }
  assert.equal(visited.size, 11);
  const textures = await open(vae, "vae-textures");
  for (const [region, w] of [["whole",299],["forehead",110],["nose",110]]) {
    await textures.getByRole("combobox").selectOption(region);
    assert.deepEqual(await textures.locator("svg").evaluateAll(ns => ns.map(n => n.viewBox.baseVal.width)), [w,w,w]);
  }
  const adam = await article(t, "/projects/adam-convergence");
  for (const [i, id] of ["a","b","c","d"].entries()) {
    const key = adam.locator(`a[data-tool-target="adam-panels"][data-choice="${id}"]`);
    await key.focus(); await adam.keyboard.press("Enter");
    const panel = await open(adam, "adam-panels");
    assert.equal(await panel.getByRole("combobox").inputValue(), id);
    assert.equal(await panel.locator("svg").getAttribute("viewBox"), `${i % 2 * 567} ${Math.floor(i / 2) * 425} 567 425`);
  }
  await adam.locator("#expected-slope summary").click();
  assert.match(await adam.locator("#expected-slope").innerText(), /−9\.9[\s\S]*\+10\.1[\s\S]*\+0\.2/);
});

test("the two shot objectives, shift ranges and normalized kernel weights remain distinct", async t => {
  const cricket = await article(t, "/projects/reinforcement-learning-cricket");
  const shot = await open(cricket, "cricket-shot");
  await shot.getByLabel("Shot", { exact: true }).selectOption("6");
  assert.match(await shot.getByRole("status").textContent(), /3\.60 expected runs/);
  await shot.getByLabel("Objective").selectOption("chase");
  await shot.getByLabel("Shot", { exact: true }).selectOption("1");
  assert.match(await shot.getByRole("status").textContent(), /0\.95/);
  const ntm = await article(t, "/projects/neural-turing-machines");
  const shifts = await open(ntm, "memory-shift");
  await shifts.getByRole("button", { name: "Shift -1", exact: true }).click();
  assert.match(await shifts.getByRole("status").textContent(), /position: 4/);
  await shifts.getByRole("combobox").selectOption("forward");
  assert.equal(await shifts.getByRole("button", { name: "Shift -1", exact: true }).count(), 0);
  await shifts.getByRole("button", { name: "Shift +1", exact: true }).click();
  assert.match(await shifts.getByRole("status").textContent(), /position: 0/);
  const kernel = await article(t, "/projects/kernel-based-reinforcement-learning");
  const neighbors = await open(kernel, "kernel-weights");
  for (const [value, expected] of [["0.5",["0.998","0.002"]],["1",["0.818","0.182"]],["2",["0.593","0.407"]]]) {
    await neighbors.getByRole("combobox").selectOption(value);
    assert.deepEqual(await neighbors.locator(".weight-row span").allTextContents(), expected);
  }
});

test("the blog fits a phone, reveals existing panels and opens the captioned native diagram", async t => {
  const page = await article(t, "/blog/attention-is-all-you-read", { colorScheme: "dark" });
  for (const width of [320,390,768,1440]) {
    await page.setViewportSize({ width, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
  }
  const clue = await open(page, "attention-clues");
  await clue.getByRole("button").click();
  assert.ok(await clue.locator("#attention-answer").isVisible());
  await clue.getByRole("button").click();
  assert.ok(await clue.locator("#attention-answer").isHidden());
  const arch = await open(page, "attention-architecture");
  await arch.getByRole("combobox").selectOption("4");
  assert.equal(await arch.locator("img").getAttribute("src"), await page.locator("#figure-4 > a").getAttribute("href"));
  const link = page.locator("#figure-4 > a");
  await link.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog");
  assert.equal(await dialog.locator(".viewer-caption").textContent(), await page.locator("#figure-4 figcaption").textContent());
  await page.keyboard.press("Escape");
  assert.ok(await link.evaluate(el => el === document.activeElement));
  const plain = await article(t, "/blog/attention-is-all-you-read", { javaScriptEnabled: false });
  assert.equal(await plain.locator("article figure > a").count(), 9);
  assert.equal(await plain.locator(".reading-tool").count(), 0);
});

test("course pages link every lecture page, and the slide decks are not published", async t => {
  for (const [slug, count, slides] of [
    ["comp335", 13, "/assets/teaching/comp335/comp335_tutorial1.pdf"],
    ["comp5361", 10, "/assets/teaching/comp5361/Tutorial-2.pdf"],
  ]) {
    const page = await article(t, `/teaching/${slug}`);
    const lectures = await page.locator(`main a[href^="/teaching/${slug}/lecture-"]`)
      .evaluateAll(nodes => nodes.map(node => node.getAttribute("href")));
    assert.deepEqual(lectures, Array.from({ length: count }, (_, i) => `/teaching/${slug}/lecture-${i + 1}`));
    const statuses = await page.evaluate(paths => Promise.all(paths.map(async path => (await fetch(path)).status)), lectures);
    assert.ok(statuses.every(status => status === 200), `${slug}: ${statuses}`);
    assert.equal(await page.evaluate(async path => (await fetch(path, { method: "HEAD" })).status, slides), 404, slides);
  }
});

test("scope boxes outline the marked lines of a code block", async t => {
  const page = await article(t, "/teaching/comp5361/lecture-1", { viewport: { width: 1280, height: 900 } });
  const blocks = page.locator("pre.lecture-code-marked");
  assert.deepEqual(await blocks.evaluateAll(pres => pres.map(pre => pre.querySelectorAll(".lecture-code-mark").length)), [2, 1, 1]);
  const { box, word } = await blocks.first().evaluate(pre => {
    const walker = document.createTreeWalker(pre.querySelector("code"), NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode()) && !node.data.includes("print"));
    const range = document.createRange();
    range.setStart(node, node.data.indexOf("print"));
    range.setEnd(node, node.data.indexOf("print") + 5);
    return { box: pre.querySelector(".lecture-code-mark").getBoundingClientRect().toJSON(), word: range.getBoundingClientRect().toJSON() };
  });
  assert.ok(box.left < word.left && word.left - box.left < 12, `box starts at ${box.left}, the first print at ${word.left}`);
  assert.ok(box.top <= word.top && box.bottom >= word.bottom, `box ${box.top}-${box.bottom}, line ${word.top}-${word.bottom}`);
});

test("a lecture links to its neighbours and course, and fits a phone", async t => {
  const first = await article(t, "/teaching/comp335/lecture-1");
  assert.equal(await first.locator('a[rel="prev"]').count(), 0);
  assert.deepEqual(await first.locator('a[rel="next"]').evaluateAll(links => links.map(link => link.getAttribute("href"))),
    ["/teaching/comp335/lecture-2", "/teaching/comp335/lecture-2"]);
  assert.ok(await first.getByRole("link", { name: "All COMP-335 lectures" }).isVisible());
  assert.equal(await first.locator('main a[href$=".pdf"]').count(), 0);
  const last = await article(t, "/teaching/comp5361/lecture-10");
  assert.equal(await last.locator('a[rel="next"]').count(), 0);
  assert.equal(await last.locator('a[rel="prev"]').first().getAttribute("href"), "/teaching/comp5361/lecture-9");
  for (const width of [320, 390]) {
    await last.setViewportSize({ width, height: 844 });
    assert.equal(await last.evaluate(() => document.documentElement.scrollWidth), width);
  }
});

test("solutions open on request and reveal their steps one at a time", async t => {
  const page = await article(t, "/teaching/comp335/lecture-1", { viewport: { width: 1280, height: 900 } });
  const solution = page.locator("details.lecture-solution").filter({ has: page.locator("[data-steps]") }).first();
  assert.equal(await solution.evaluate(details => details.open), false);
  await solution.locator("summary").click();
  const steps = solution.locator("[data-steps]");
  const status = steps.getByRole("status");
  const total = Number(await steps.getAttribute("data-steps"));
  assert.ok(total > 1);
  assert.equal(await status.textContent(), `Step 1 of ${total}`);
  const visible = () => steps.locator("[data-step]").evaluateAll(nodes => nodes.filter(node => node.checkVisibility()).length);
  const shown = await visible();
  await steps.getByRole("button", { name: "Next step" }).click();
  assert.equal(await status.textContent(), `Step 2 of ${total}`);
  assert.ok(await visible() > shown);
  await steps.getByRole("button", { name: "Show all" }).click();
  assert.equal(await status.textContent(), `Step ${total} of ${total}`);
  assert.ok(await steps.getByRole("button", { name: "Next step" }).isDisabled());
  const back = steps.getByRole("button", { name: "Back" });
  assert.ok(await back.evaluate(button => button === document.activeElement), "focus stays on the controls");
  await back.click();
  assert.equal(await status.textContent(), `Step ${total - 1} of ${total}`);
});

test("show all solutions opens every solution, step and answer, and hides them again", async t => {
  const page = await article(t, "/teaching/comp335/lecture-2", { viewport: { width: 1280, height: 900 } });
  const answer = page.locator("[data-answer]").first();
  const body = answer.locator(".lecture-answer-body");
  assert.ok(await body.isHidden());
  await answer.getByRole("button", { name: "Show answer" }).click();
  assert.ok(await body.isVisible());
  await answer.getByRole("button", { name: "Hide answer" }).click();
  assert.ok(await body.isHidden());

  const lecture = await article(t, "/teaching/comp335/lecture-1", { viewport: { width: 1280, height: 900 } });
  const toggle = lecture.getByRole("button", { name: "Show all solutions" });
  await toggle.click();
  assert.ok(await lecture.locator("details.lecture-solution").evaluateAll(all => all.every(details => details.open)));
  assert.equal(await lecture.locator(".lecture-pending").count(), 0);
  await lecture.getByRole("button", { name: "Hide all solutions" }).click();
  assert.ok(await lecture.locator("details.lecture-solution").evaluateAll(all => all.every(details => !details.open)));
});

test("without JavaScript every step stays in the page and the step controls stay hidden", async t => {
  const page = await article(t, "/teaching/comp335/lecture-1", { javaScriptEnabled: false });
  assert.ok(await page.locator("[data-step]").count() > 5);
  assert.equal(await page.locator(".lecture-pending").count(), 0);
  assert.ok(await page.locator("[data-step-controls]").evaluateAll(all => all.every(controls => controls.hidden)));
  assert.equal(await page.getByRole("button", { name: "Show all solutions" }).count(), 0);
});
