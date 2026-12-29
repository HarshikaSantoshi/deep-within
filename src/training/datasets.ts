import { hashSeed, mulberry32 } from '../engine/prng';
import type { DatasetBundle, DatasetSample, DatasetSplit, DatasetManifest } from '../types';
import { loadRaw } from './mnist';
import { decodeImage, resize, type Shape } from './images';
import { MiB, maxFile, openZip, safePath, type LocalImage } from './zip';

export const catalogs = {
  mnist: { title:'MNIST', side:28, channels:1, classes:Array.from({length:10},(_,i)=>String(i)) },
  'fashion-mnist': {title:'Fashion-MNIST',side:28,channels:1,classes:['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']},
  cifar10: {title:'CIFAR-10',side:32,channels:3,classes:['Airplane','Automobile','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']},
  'xor-patches':{title:'XOR patches',side:16,channels:1,classes:['Same','Different']},
  custom: {title:'Local images',side:32,channels:3,classes:[]},
} as const;

export interface Options {
  id:keyof typeof catalogs;
  shape:Shape;
  border?:0|2;
  normalization:'unit'|'signed'|'standard';
  seed:number;
  validation:number;
  test:number;
}
export function defaults(id:Options['id']):Options {
  const {side,channels}=catalogs[id];
  return {id,border:0,shape:[side,side,channels],normalization:'unit',seed:4217,validation:15,test:15};
}
export const groups = ['train','val','test'] as const;
export interface Recipe extends Options {
  classes:string[];
  mean:number[];
  std:number[];
  sourceShape:number[];
  files:DatasetManifest['files'];
  splits:Record<DatasetSplit, { index:number; label:number; path?:string }[]>;
}
export interface Prepared extends DatasetBundle {recipe:Recipe}

export function validateSize(count:number, shape:Shape) {
  const [h,w,c]=shape;
  if (![h,w].every(n=>Number.isInteger(n)&&n>=1&&n<=256) || (c!==1 && c!==3))
    throw Error('Choose integer dimensions from 1 to 256.');
  if (count*h*w*c*4>128*MiB) throw Error('Prepared tensors would exceed 128 MiB. Reduce dimensions, channels or sample count.');
}
function mix<T>(items:T[], seed:number) {
  const next=mulberry32(seed);
  for (let i=items.length-1;i>0;i--) {
    const j=Math.floor(next()*(i+1));
    [items[i],items[j]]=[items[j]!,items[i]!];
  }
  return items;
}

export function stratify(labels:number[], classes:number, options:Options, official?:DatasetManifest['counts']) {
  const {validation,test,seed}=options;
  if (!Number.isInteger(seed)||seed<0||seed>2147483647) throw Error('Use an integer split seed from 0 to 2147483647.');
  if (!official && (![validation,test].every(n=>Number.isInteger(n)&&n>0)||validation+test>=100))
    throw Error('Use positive integer split percentages leaving room for training.');
  const out:Record<DatasetSplit,number[]>={train:[],val:[],test:[]};
  const byClass=Array.from({length:classes},()=>[] as number[]);
  labels.forEach((label,i)=>{
    if (!byClass[label]) throw Error('Unknown class index.');
    if (official && i>=official.train+official.val) out.test.push(i);
    else byClass[label]!.push(i);
  });
  let seen=0, assigned=0;
  byClass.forEach((rows,label)=>{
    if (rows.length<3) throw Error('Each class needs at least three images, one for each split.');
    mix(rows,hashSeed(seed,label));
    const n=rows.length;
    const nt=official?0:Math.min(n-2,Math.max(1,Math.round(n*test/100)));
    seen+=n;
    const nv=official ? Math.round(seen*official.val/(official.train+official.val))-assigned :
      Math.min(n-nt-1,Math.max(1,Math.round(n*validation/100)));
    assigned+=nv;
    out.test.push(...rows.slice(0,nt));
    out.val.push(...rows.slice(nt,nt+nv));
    out.train.push(...rows.slice(nt+nv));
  });
  for(const part of groups) mix(out[part],hashSeed(seed,part));
  return out;
}

export function transform(pixels:Float32Array, recipe:Recipe) {
  const c=recipe.shape[2];
  for(let i=0;i<pixels.length;i++) pixels[i]=(pixels[i]!-recipe.mean[i%c]!)/recipe.std[i%c]!;
  return pixels;
}
export function preview(pixels:Float32Array,recipe:Recipe) {
  const [height,width,c]=recipe.shape;
  const data=new Uint8ClampedArray(height*width*4);
  for(let i=0;i<height*width;i++){
    for(let k=0;k<3;k++){
      const ch=k%c;
      data[4*i+k]=255*(pixels[i*c+ch]!*recipe.std[ch]!+recipe.mean[ch]!);
    }
    data[4*i+3]=255;
  }
  return {width,height,data};
}

export function prepare(samples:DatasetSample[], options:Options, names:string[], paths:string[], source?:DatasetManifest):Prepared {
  const indices=stratify(samples.map(s=>s.label),names.length,options,source?.counts);
  const splits={train:[],val:[],test:[]} as DatasetBundle['splits'];
  const channels=options.shape[2];
  const recipe:Recipe={...options,classes:names,sourceShape:source?.imageShape??[],files:source?.files??[],
    mean:Array(channels).fill(options.normalization==='signed'?.5:0),
    std:Array(channels).fill(options.normalization==='signed'?.5:1),
    splits:{train:[],val:[],test:[]}};
  for(const part of groups) for (const i of indices[part]) {
    const s=samples[i]!;
    splits[part].push(s);
    recipe.splits[part].push({index:i,label:s.label,path:paths[i]});
  }
  if (options.normalization==='standard') {
    const sum=new Float64Array(channels), square=new Float64Array(channels);
    const n=splits.train.length*options.shape[0]*options.shape[1];
    for (const {pixels} of splits.train) for(let i=0;i<pixels.length;i++){
      const c=i%channels,v=pixels[i]!;
      sum[c]=sum[c]!+v;
      square[c]=square[c]!+v*v;
    }
    for(let c=0;c<channels;c++){
      const mean=recipe.mean[c]=sum[c]!/n;
      const sd=Math.sqrt(Math.max(0,square[c]!/n-mean*mean));
      recipe.std[c]=sd<1e-6?1:sd;
    }
  }
  for (const s of samples) transform(s.pixels,recipe);
  const counts={train:splits.train.length,val:splits.val.length,test:splits.test.length};
  return {recipe,splits,manifest:{
    ...(source??{title:'Local images',version:'1',id:'custom',source:{name:'Local',citation:'Local files in this tab.'},
      description:'Class folders',license:'User supplied',files:[],createdAt:new Date().toISOString()}),
    imageShape:options.shape,numClasses:names.length,splitSeed:options.seed,counts,
  }};
}

export function discover(files:LocalImage[]) {
  if (files.length>4096) throw Error('At most 4,096 entries per import.');
  const entries=files.filter(f=>!f.path.split('/').some(p=>p.startsWith('.')||p==='__MACOSX') &&
    /\.(png|jpe?g|webp)$/i.test(f.path)).map(f=>({...f,path:safePath(f.path)}));
  if (!entries.length || entries.length>3000 || entries.some(f=>f.size>maxFile) ||
    entries.reduce((n,f)=>n+f.size,0)>128*MiB) throw Error('Select 1–3,000 PNG, JPEG or WebP files, ≤8 MiB each and ≤128 MiB total.');
  const first=()=>entries[0]!.path.split('/')[0]+'/';
  while(entries.every(e=>e.path.startsWith(first()))) {
    const n=first().length;
    entries.forEach(e=>{ e.path=e.path.slice(n); });
  }
  entries.sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0);
  if (new Set(entries.map(e=>e.path)).size!==entries.length || entries.some(e=>!e.path.includes('/')))
    throw Error('Use distinct class folders containing images. No loose images at the root.');
  const names=Array.from(new Set(entries.map(e=>e.path.split('/')[0]!))).sort();
  if (names.length<2 || names.length>100) throw Error('Use 2–100 class folders.');
  const labels=entries.map(e=>names.indexOf(e.path.split('/')[0]!));
  for(const [i,name] of names.entries()) if(labels.filter(n=>n===i).length<3) throw Error(name+' needs at least three images.');
  return {entries,names,labels};
}

export async function loadDataset(options:Options, files:File[], signal:AbortSignal, progress:(label:string)=>void) {
  const {id,shape,border}=options;
  if(border && (id!=='mnist'||shape.join()!=='32,32,1')) throw Error('Digit padding requires 32 × 32 grayscale MNIST.');
  const samples:DatasetSample[]=[];
  progress('Reading '+catalogs[id].title+'…');
  if(id==='xor-patches'){
    validateSize(800,shape);
    for(let index=0;index<800;index++){
      if(index%100===0){
        signal.throwIfAborted();
        await new Promise(r=>setTimeout(r,0));
      }
      const random=mulberry32(options.seed^index);
      const a=index&1,b=(index>>1)&1;
      const raw=Uint8Array.from({length:256},(_,i)=>{
        const row=Math.floor(i/16),col=i%16;
        const bright=row>=2&&row<7&&col>=2&&col<7?a:row>=9&&row<14&&col>=9&&col<14?b:0;
        return 192*bright+Math.floor(64*random());
      });
      samples.push({index,label:a^b,pixels:resize(raw,16,16,1,shape)});
    }
    const result=prepare(samples,options,[...catalogs[id].classes],[]);
    result.recipe.sourceShape=[16,16,1];
    Object.assign(result.manifest,{id,title:catalogs[id].title,license:'Generated',description:'Two binary patches with seeded noise',
      source:{name:'Synthetic',citation:'Generated locally from the split seed.'}});
    return result;
  }
  if (id!=='custom') {
    const {manifest,labels,pixels}=await loadRaw(signal,id);
    validateSize(labels.length,shape);
    const [h,w,c]=manifest.imageShape, size=h*w*c;
    for(const [index,label] of labels.entries()) {
      if (index%250===0) {
        signal.throwIfAborted();
        progress('Resizing '+index+' / '+labels.length);
        await new Promise(r=>setTimeout(r,0));
      }
      samples.push({index,label,pixels:resize(pixels.subarray(index*size,(index+1)*size),h,w,c,shape,border)});
    }
    return prepare(samples,options,[...catalogs[id].classes],[],manifest);
  }
  if(files.length>4096)throw Error('Select at most 4,096 files.');
  const zip=files.length===1 && files[0]!.name.toLowerCase().endsWith('.zip');
  const local=zip?await openZip(files[0]!):files.map(f=>({path:f.webkitRelativePath||f.name,size:f.size,read:async()=>f}));
  const {entries,names,labels}=discover(local);
  validateSize(entries.length,shape);
  for (const [index,file] of entries.entries()) {
    signal.throwIfAborted();
    progress('Decoding '+(index+1)+' / '+entries.length);
    try { samples.push({index,label:labels[index]!,pixels:await decodeImage(await file.read(),shape)}); }
    catch(e) { throw Error(file.path+' · '+String(e),{cause:e}); }
  }
  return prepare(samples,options,names,entries.map(e=>e.path));
}