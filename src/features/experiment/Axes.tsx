import {plotX,plotY} from './coordinates';
const num=(v:number)=>v===0?'0':Math.abs(v)<.001||Math.abs(v)>=10000?v.toExponential(1):String(+v.toPrecision(3));

export function Axes({end,top,min=0,label,percent=false}:{end:number;top:number;min?:number;label:string;percent?:boolean}){
  const ticks=Math.min(4,Math.max(1,end));
  return <g fill="currentColor" fontSize={12} fontFamily="var(--font-mono)">
    {[0,.25,.5,.75,1].map(q=>{
      const v=min+q*(top-min),y=plotY(v,top,min);
      return <g key={q}><path d={'M68 '+y+'H354'} stroke="currentColor" opacity={v===0 ? .65 : .18}/>
        <text x={62} y={y+4} textAnchor="end">{percent?Math.round(v*100)+'%':num(v)}</text></g>;
    })}
    <path d="M68 14V130H354" stroke="currentColor" opacity=".55" fill="none"/>
    {Array.from({length:ticks+1},(_,i)=>{
      const v=Math.round(i*end/ticks),x=plotX(v,end);
      return <g key={i}><path d={'M'+x+' 130v5'} stroke="currentColor"/>
        <text x={x} y={150} textAnchor="middle">{v}</text></g>;
    })}
    <text x={210} y={169} textAnchor="middle">{label}</text>
  </g>;
}
