import { maxFile } from './zip';

function dimensions(bytes:Uint8Array) {
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  // Reject huge rasters before the browser allocates a decoded bitmap.
  if (v.getUint32(0)===0x89504e47 && v.getUint32(4)===0x0d0a1a0a && v.getUint32(12)===0x49484452) {
    return [v.getUint32(16),v.getUint32(20)] as const;
  }
  if (v.getUint16(0)===0xffd8) {
    let p=2;
    while (p+9<bytes.length && bytes[p]===255) {
      while(bytes[p]===255) p++;
      const kind=bytes[p++]!;
      if ([0xc0,0xc1,0xc2].includes(kind)) return [v.getUint16(p+5),v.getUint16(p+3)] as const;
      const size=v.getUint16(p);
      if (size<2 || kind===0xda) break;
      p+=size;
    }
  }
  if (v.getUint32(0)===0x52494646 && v.getUint32(8)===0x57454250) {
    const type=v.getUint32(12);
    if (type===0x56503820) return [v.getUint16(26,true)&16383,v.getUint16(28,true)&16383] as const;
    if (type===0x5650384c) {
      const bits=v.getUint32(21,true);
      return [(bits&16383)+1,((bits>>>14)&16383)+1] as const;
    }
    if (type===0x56503858 && !(bytes[20]!&2))
      return [(v.getUint32(24,true)&0xffffff)+1,(v.getUint32(26,true)>>>8)+1] as const;
  }
  throw Error('Expected a still JPEG, PNG or WebP image.');
}

export type Shape = [number,number,1|3];

// Pixel-center nearest sampling shared with generated Python. Alpha composites onto black.
export function resize(data:ArrayLike<number>, h:number,w:number,source:number, shape:Shape, border=0) {
  const [height,width,channels]=shape;
  const pixels=new Float32Array(height*width*channels);
  const innerH=height-2*border,innerW=width-2*border;
  if(innerH<1||innerW<1) throw Error("The image must be larger than its border.");
  for (let y=0;y<innerH;y++) for (let x=0;x<innerW;x++) {
    const src=(Math.floor((y+.5)*h/innerH)*w+Math.floor((x+.5)*w/innerW))*source;
    const dst=((y+border)*width+x+border)*channels;
    const scale=(source===4 ? data[src+3]!/255 : 1)/255;
    const r=data[src]!*scale, g=source===1?r:data[src+1]!*scale, b=source===1?r:data[src+2]!*scale;
    if (channels===1) pixels[dst]=source===1?r:.2126*r+.7152*g+.0722*b;
    else {pixels[dst]=r;pixels[dst+1]=g;pixels[dst+2]=b;}
  }
  return pixels;
}

export async function decodeImage(blob:Blob, shape:Shape, border=0) {
  if (blob.size>maxFile || blob.size<24) throw Error('Images must be 8 MiB or smaller and decodable.');
  const bytes=new Uint8Array(await blob.arrayBuffer());
  const [w,h]=dimensions(bytes);
  if (!w || !h || w>8192 || h>8192 || w*h>12000000) throw Error('Image exceeds 12 MP or 8192 pixels per side.');
  const image=await createImageBitmap(new Blob([bytes]),{imageOrientation:'from-image'});
  const canvas=document.createElement('canvas');
  try {
    if (image.width*image.height!==w*h) throw Error('Image header and bitmap disagree.');
    canvas.width=image.width;
    canvas.height=image.height;
    const ctx=canvas.getContext('2d');
    if (!ctx) throw Error('Image decoder unavailable.');
    ctx.drawImage(image,0,0);
    const source=ctx.getImageData(0,0,image.width,image.height).data;
    return resize(source,image.height,image.width,4,shape,border);
  } finally {
    image.close();
    canvas.width=canvas.height=0;
  }
}