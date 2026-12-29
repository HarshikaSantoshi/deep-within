// Regenerate the small demonstration checkpoint from the bundled training split.
import { createServer } from 'vite';
import { readFileSync,writeFileSync } from 'node:fs';
import * as tf from '@tensorflow/tfjs';
const server=await createServer({server:{middlewareMode:true,hmr:false},optimizeDeps:{noDiscovery:true}});
try {
  await tf.setBackend('cpu');
  const {Trainer}=await server.ssrLoadModule('/src/training/trainer.ts');
  const {defaults,loadDataset}=await server.ssrLoadModule('/src/training/datasets.ts');
  globalThis.fetch=async path=>new Response(readFileSync('public'+path));
  const data=await loadDataset(defaults('mnist'),[],new AbortController().signal,()=>{});
  const config={dataset:'mnist',seed:4217,batchSize:32,learningRate:.008,epochs:2,optimizer:'adam'};
  const small={...data,splits:{train:data.splits.train.slice(0,1500),val:data.splits.val.slice(0,32),test:data.splits.test.slice(0,32)}};
  let status;
  const run=new Trainer(config,p=>{status=p});
  try {
    await run.run(small);
    if(status.status!=='completed')throw Error(status.error||status.status);
    const digits=Array.from({length:10},(_,i)=>Array.from(data.splits.test.find(x=>x.label===i).pixels,v=>Math.round(v*255)));
    writeFileSync('public/data/demo.json',JSON.stringify({config,digits,model:run.runtime.architecture,weights:run.runtime.exportWeights()}));
  } finally {run.dispose()}
} finally {await server.close()}
