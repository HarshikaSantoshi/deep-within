import {chromium} from 'playwright-core';
const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']});
try {
  const page=await browser.newPage({viewport:{width:1200,height:630},reducedMotion:'reduce'});
  page.on('pageerror',console.error);
  await page.goto(process.argv[2]??'http://127.0.0.1:5188');
  await page.locator('.flight,[role=alert]').first().waitFor();
  if(await page.locator('[role=alert]').count())throw Error(await page.locator('[role=alert]').innerText());
  await page.evaluate(()=>document.fonts.ready);
  await page.addStyleTag({content:`
    .arrival nav,.arrival .overture,.arrival h1+p,.enter,.flight-controls,.flight-note,.journey small{display:none}
    .arrival header{justify-content:center;padding:3rem 0 1rem}
    .arrival header>a{font-size:1.7rem}
    .arrival h1{margin:1rem 0 2rem}
    .flight{padding-top:1.3rem}
  `});
  await page.screenshot({path:'public/social-preview.png'});
}finally{await browser.close()}
