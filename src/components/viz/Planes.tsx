import {memo} from 'react';
import type { TensorSnapshot } from '../../types';
import { FEATURE_COLORMAP } from '../../design/tokens';
import { FeatureMapCanvas } from './FeatureMapCanvas';
import './planes.css';

// Display a bounded leading slice of the real NHWC channels, or a vertical vector.
export const Planes=memo(function Planes({map,limit=5,size=130}:{map:TensorSnapshot;limit?:number;size?:number}){
  const flat=map.shape.length===1;
  const [h=1,w=1,c=1]=map.shape;
  const n=Math.min(limit,c);
  const height=flat?Math.min(96,h):h;
  const side=flat?size:Math.min(size,size*Math.max(w,h)/Math.max(10,w,h));
  return <span className="planes" aria-hidden="true" style={{width:flat?20:side*w/Math.max(w,h),height:flat?size:side*h/Math.max(w,h)}}>
    {Array.from({length:n},(_,i)=>{
      const channel=n-i-1;
      const values=Float32Array.from({length:height*w},(_,j)=>map.data[j*c+channel]!);
      return <span key={channel} style={{transform:'translateX('+((n-1)/2-i)*Math.min(17,size*.14)+'px) skewY(-15deg) scaleX(.79)'}}>
        <FeatureMapCanvas width={w} height={height} values={values} colormap={FEATURE_COLORMAP.dark}/>
      </span>;
    })}
  </span>;
});
