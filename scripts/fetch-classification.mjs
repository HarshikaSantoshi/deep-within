// Dev-time only. Keep official test examples separate from the training pool.
import { execFileSync } from 'node:child_process';
import { gunzipSync, gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
function download(url, md5) {
  const bytes = execFileSync('curl', ['-fsSL','--retry','3',url], {maxBuffer:180000000});
  if (createHash('md5').update(bytes).digest('hex') !== md5) throw Error('Source mismatch ' + url);
  return gunzipSync(bytes);
}
function pack(id,title,side,channels,source,read) {
  const labels = [], images = [];
  for (const test of [false,true]) {
    const count = new Array(10).fill(0);
    const limit = (test ? 100 : 600) / (channels === 3 ? 2 : 1);
    read(test, (label, pixels) => {
      if (count[label] >= limit) return;
      count[label]++;
      labels.push(label);
      images.push(pixels);
    });
    if (!count.every(n => n === limit)) throw Error('Missing samples');
  }
  const files = [gzipSync(Buffer.concat(images)),Buffer.from(JSON.stringify(labels))].map((data,i) => {
    const path = id + (i ? '.labels.json' : '.bin');
    writeFileSync('public/data/' + path,data);
    return {path,role:i?'labels':'images',bytes:data.length,sha256:createHash('sha256').update(data).digest('hex')};
  });
  const n = labels.length / 7;
  const manifest = { id,title,version:'1',description:'Balanced subset in official source order. Official test pool kept separate.',
    source,license:'See original distribution for terms.',imageShape:[side,side,channels],numClasses:10,
    counts:{train:5*n,val:n,test:n},splitSeed:4217,createdAt:new Date().toISOString(),files };
  writeFileSync('public/data/'+id+'.json',JSON.stringify(manifest,null,2));
  console.log(title,images.length,files[0].bytes);
}
const url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/';
pack('fashion-mnist','Fashion-MNIST',28,1,{name:'Fashion-MNIST',url:'https://github.com/zalandoresearch/fashion-mnist',
  citation:'Xiao, Rasul and Vollgraf, Fashion-MNIST (2017), Zalando Research.'},(test,add)=>{
  const base = url+(test?'t10k':'train');
  const pixels = download(base+'-images-idx3-ubyte.gz',test?'bef4ecab320f06d8554ea6380940ec79':'8d4fb7e6c68d591d4c3dfef9ec88bf0d');
  const labels = download(base+'-labels-idx1-ubyte.gz',test?'bb300cfdad3c16e7a12a480ee83cd310':'25c81989df183df01b3e8a0aad5dffbe');
  for(let i=8;i<labels.length;i++) add(labels[i],pixels.subarray(16+(i-8)*784,16+(i-7)*784));
});
const archive = download('https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz','c32a1d4ab5d03f1284b67883e8d87530');
pack('cifar10','CIFAR-10',32,3,{name:'CIFAR-10',url:'https://www.cs.toronto.edu/~kriz/cifar.html',
  citation:'Krizhevsky, Nair and Hinton, CIFAR-10.'},(test,add)=>{
  for(let i=0;i+512<=archive.length;) {
    const name = archive.toString('ascii',i,i+100).split('\0')[0];
    if(!name) break;
    const size = parseInt(archive.toString('ascii',i+124,i+136),8);
    i+=512;
    if(name.endsWith(test?'test_batch.bin':'data_batch_1.bin')){
      for(let j=i;j<i+size;j+=3073){
        const image=Buffer.alloc(3072);
        for(let k=0;k<3072;k++) image[k]=archive[j+1+Math.floor(k/3)+1024*(k%3)];
        add(archive[j],image);
      }
    }
    i+=Math.ceil(size/512)*512;
  }
});