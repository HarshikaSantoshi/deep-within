// ZIP32 store/deflate only. Never extract paths onto the filesystem.
const table = Uint32Array.from({length:256}, (_, i) => {
  for (let b=0;b<8;b++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0);
  return i;
});
function crc(bytes: Uint8Array) {
  let n = 0xffffffff;
  for (const v of bytes) n = (n >>> 8) ^ table[(n ^ v) & 255]!;
  return (n ^ 0xffffffff) >>> 0;
}

export const MiB = 1024 * 1024;
export const maxFile = 8 * MiB;
export function safePath(name:string) {
  const path = name.replaceAll('\\','/').replace(/^\.\//,'');
  if (path.length > 512 || path.includes(':') ||
    path.split('/').some(s => !s || s === '..' || s === '.' || Array.from(s).some(c => c.charCodeAt(0)<32))) {
    throw Error('Unsupported or unsafe image path.');
  }
  return path;
}
export interface LocalImage { path:string; size:number; read:()=>Promise<Blob> }

export async function bounded(stream: ReadableStream<Uint8Array>, size:number) {
  const reader = stream.getReader();
  const bytes = new Uint8Array(size);
  let offset = 0;
  try {
    for (;;) {
      const {value,done} = await reader.read();
      if (done) break;
      if (offset + value.length > size) throw Error('Decompressed size exceeds declared limit.');
      bytes.set(value,offset);
      offset += value.length;
    }
    if (offset !== size) throw Error('Truncated compressed data.');
    return bytes;
  } finally { await reader.cancel(); }
}

export async function openZip(blob:Blob):Promise<LocalImage[]> {
  if (blob.size > 96*MiB || blob.size < 22) throw Error('Expected a ZIP up to 96 MiB.');
  const v = new DataView(await blob.arrayBuffer());
  const u16 = (i:number) => v.getUint16(i,true);
  const u32 = (i:number) => v.getUint32(i,true);
  let end = v.byteLength - 22;
  while (end >= Math.max(0,v.byteLength - 65557) && u32(end)!==0x06054b50) end--;
  if (end<0 || u32(end)!==0x06054b50 || u32(end+4) || u16(end+8)!==u16(end+10) || u16(end+10)>4096)
    throw Error('Expected a single ZIP32 with at most 4,096 entries.');
  let pos = u32(end+16), total=0;
  if (pos + u32(end+12)!==end) throw Error('Invalid ZIP directory.');
  const entries:LocalImage[]=[];
  for (let j=0;j<u16(end+10);j++) {
    if (pos+46>end || u32(pos)!==0x02014b50) throw Error('Invalid ZIP record.');
    const length=u16(pos+28), method=u16(pos+10), local=u32(pos+42);
    const compressed=u32(pos+20), size=u32(pos+24), checksum=u32(pos+16);
    if (length>512 || (u16(pos+8)&1) || ![0,8].includes(method) || local+30>u32(end+16) ||
      u32(local)!==0x04034b50 || u16(local+8)!==method || u16(local+6)&1 ||
      (u32(pos+38)>>>28)===10) throw Error('Unsupported ZIP entry, link, encryption or compression.');
    const path=new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(v.buffer,pos+46,length));
    const start=local+30+u16(local+26)+u16(local+28);
    total+=size;
    if (start+compressed>u32(end+16) || size>maxFile || compressed>maxFile+65536 || total>128*MiB ||
        (!method && size!==compressed)) throw Error('Invalid ZIP size or image limit exceeded.');
    pos+=46+length+u16(pos+30)+u16(pos+32);
    if (path.endsWith('/')) continue;
    entries.push({path:safePath(path),size,async read(){
      const chunk=blob.slice(start,start+compressed);
      const bytes=method ? await bounded(chunk.stream().pipeThrough(new DecompressionStream('deflate-raw')),size)
        : new Uint8Array(await chunk.arrayBuffer());
      if (crc(bytes)!==checksum) throw Error('ZIP checksum failed for '+path);
      return new Blob([bytes]);
    }});
  }
  if (pos!==end) throw Error('Invalid ZIP entry count.');
  return entries;
}

export function zipText(files:Record<string,string>) {
  const data:BlobPart[]=[], directory:BlobPart[]=[];
  let offset=0, length=0;
  const encoder=new TextEncoder();
  for(const [path,text] of Object.entries(files)){
    const name=encoder.encode(safePath(path)), body=encoder.encode(text);
    const header=new DataView(new ArrayBuffer(30));
    header.setUint32(0,0x04034b50,true);
    header.setUint16(4,20,true);
    header.setUint16(6,2048,true);
    header.setUint16(12,33,true);
    header.setUint32(14,crc(body),true);
    header.setUint32(18,body.length,true);
    header.setUint32(22,body.length,true);
    header.setUint16(26,name.length,true);
    const record=new DataView(new ArrayBuffer(46));
    record.setUint32(0,0x02014b50,true);
    record.setUint16(4,20,true);
    new Uint8Array(record.buffer,6,26).set(new Uint8Array(header.buffer,4));
    record.setUint32(42,offset,true);
    data.push(header.buffer,name,body);
    directory.push(record.buffer,name);
    offset+=30+name.length+body.length;
    length+=46+name.length;
  }
  const end=new DataView(new ArrayBuffer(22));
  end.setUint32(0,0x06054b50,true);
  end.setUint16(8,directory.length/2,true);
  end.setUint16(10,directory.length/2,true);
  end.setUint32(12,length,true);
  end.setUint32(16,offset,true);
  return new Blob([...data,...directory,end.buffer],{type:'application/zip'});
}