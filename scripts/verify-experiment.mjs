import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';

const browser = await chromium.launch({channel: 'chrome', headless:true, args:['--enable-unsafe-swiftshader']});
try {
  const page = await browser.newPage();
  page.on('pageerror', err => console.error(err.message));
  page.setDefaultTimeout(45000);
  await page.goto(process.argv[2] ?? 'http://127.0.0.1:5188/experiment?backend=cpu');
  const click = name => page.getByRole('button',{name,exact:true}).click();
  await page.getByLabel('Train samples').selectOption('0.05');
  await page.getByLabel('Epochs').fill('2');
  await click('Start training');
  await click('Pause');
  await page.getByText(/· paused/).waitFor();
  await click('Resume');
  if (process.argv.includes('--stop')) {
    await click('Stop');
    await page.getByText(/· stopped/).waitFor();
  } else {
    await page.getByText(/Held-out test/).waitFor({timeout:180000});
  }
  console.log(await page.locator('.exp-chart,.exp-tag').allTextContents());
  await page.locator('.exp-draw canvas').scrollIntoViewIfNeeded();
  const pad = await page.locator('.exp-draw canvas').boundingBox();
  await page.mouse.move(pad.x + 100, pad.y + 30);
  await page.mouse.down();
  await page.mouse.move(pad.x + 110, pad.y + 170, {steps:8});
  await page.mouse.up();
  await click('Predict');
  await page.locator('.exp-draw progress').first().waitFor({timeout:3000});
  assert.equal(await page.locator('.exp-draw progress').count(),10);
  const probabilities = await page.locator('.exp-draw progress').evaluateAll(items => items.map(i => i.value));
  assert.ok(Math.abs(probabilities.reduce((a,b) => a+b) - 1) < .0001);
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await click('Send to Architect');
  await page.getByText('trained weights',{exact:true}).first().waitFor();
  await page.getByRole('link',{name:'Microscope'}).click();
  await page.getByText('trained weights',{exact:true}).first().waitFor();
  await page.getByText(/matches engine/).first().waitFor();
  console.log('Drawing, responsive layout and transfer passed');
} finally { await browser.close(); }
