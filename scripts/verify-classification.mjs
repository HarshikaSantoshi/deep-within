import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
const tmp=await mkdtemp(join(tmpdir(),'dw-browser-'));
const page=await browser.newPage();
try{
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.setDefaultTimeout(20000);
  const button=name=>page.getByRole('button',{name,exact:true});
  const click=name=>button(name).click();
  const visit=name=>page.getByRole('link',{name,exact:true}).click();
  const upload=(name,file)=>page.getByLabel(name).setInputFiles(file);
  const download=async name=>{
    const [file]=await Promise.all([page.waitForEvent('download'),click(name)]);
    return readFile(await file.path());
  };
  await page.goto((process.argv[2]??'http://127.0.0.1:5188')+'/experiment?backend=cpu');
  const source=page.getByLabel('Source');
  for(const [id,title] of [['fashion-mnist','Fashion-MNIST'],['cifar10','CIFAR-10']]){
    await source.selectOption(id);
    await click('Apply dataset');
    await page.getByRole('heading',{name:title,exact:true}).waitFor();
    assert.equal(await button('Start training').isEnabled(),true);
  }
  execFileSync(process.env.DW_PYTHON||'python',['-c',`
from pathlib import Path
import zipfile
from PIL import Image
with zipfile.ZipFile('local.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for i in range(12):
        path = Path('images') / ['Blue','Red'][i%2] / (str(i)+'.png')
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(12,17),(i*20,50,240-i*20)).save(path)
        z.write(path)
`],{cwd:tmp});
  await source.selectOption('custom');
  await upload('Class folder',join(tmp,'images'));
  await page.getByLabel('Normalize').selectOption('standard');
  await click('Apply dataset');
  await page.getByText(/8 train \/ 2 val \/ 2 test/).waitFor();
  await upload('Or ZIP',join(tmp,'local.zip'));
  await page.getByLabel('Width').fill('16');
  await click('Apply dataset');
  await page.getByText(/32 × 16 × 3 · 2 classes/).waitFor();
  await page.getByLabel('Epochs').fill('1');
  await click('Start training');
  await page.getByText(/Held-out test/).waitFor();
  const predict=async()=>{
    await click('Predict image');
    return page.locator('.exp-scroll progress').evaluateAll(items=>items.map(p=>p.value));
  };
  const probs=await predict();
  assert.equal(probs.length,2);
  assert.ok(Math.abs(probs[0]+probs[1]-1)<1e-5);
  await upload('Inference image',join(tmp,'images','Red','1.png'));
  await page.getByText('Uploaded image').waitFor();
  assert.equal((await predict()).length,2);
  const learned=JSON.parse(await download('Export trained weights'));
  assert.ok(learned.parameters.every(p=>p.origin==='trained'));
  const bundle=await download('Download complete model');
  assert.equal(bundle.readUInt32LE(),0x04034b50);
  await click('Open trained model in Implement');
  await page.getByText(/Learned weights · step/).waitFor();
  assert.deepEqual(JSON.parse(await download('Export weights')).parameters,learned.parameters);
  await click('Training script');
  assert.match((await download('Download .py')).toString(),/DATASET = "custom"/);
  await visit('Experiment');
  await page.getByText(/Held-out test/).waitFor();
  assert.deepEqual(await predict(),probs);
  await click('Send to Architect');
  await page.waitForURL(/architect/);
  await visit('Experiment');
  await click('Reset');
  await page.getByLabel('Network').selectOption('architect');
  await page.getByLabel('Start from').selectOption('saved');
  await click('Start training');
  await page.getByText(/Held-out test/).waitFor();
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log('Fashion, CIFAR, local folder and deflate ZIP, prediction, retained run, trained exports and Architect checkpoint passed');
}catch(e){
  console.error((await page.locator('main').innerText()).slice(0,1300));
  throw e;
}finally{
  await browser.close();
  await rm(tmp,{recursive:true,force:true});
}
