import type {BatchNormTrace} from './layerTraceMath';

export type Steps=[string,number][];
const fmt=(n:number)=>String(Number(n.toPrecision(5)));

export function Arithmetic({steps}:{steps:Steps}){
  const peak=Math.max(...steps.map(([,v])=>Math.abs(v)))||1;
  return <div className="arithmetic" aria-label="Calculation in order" role="group">
    {steps.map(([name,value],i)=><div key={i} style={{animationDelay:i*85+'ms'}}>
      <span>{name}</span><strong title={String(value)}>{fmt(value)}</strong>
      <i aria-hidden="true"><b style={{left:Math.min(50,50+50*value/peak)+'%',width:50*Math.abs(value)/peak+'%'}}/></i>
    </div>)}
    <small>← −{fmt(peak)} · center 0 · +{fmt(peak)} →</small>
  </div>;
}

export function Distributions({trace:t,output}:{trace:BatchNormTrace;output:Float32Array}){
  const raw=t.distribution.values;
  const sets=[raw,raw.map(x=>(x-t.statMean)*t.invStd),output];
  let min=Infinity,max=-Infinity;
  for(const values of sets)for(const x of values){min=Math.min(min,x);max=Math.max(max,x)}
  if(max===min){min-=.5;max+=.5}
  const bins=24;
  const rows=sets.map(values=>{
    const counts=Array<number>(bins).fill(0);
    for(const x of values){
      const i=Math.min(bins-1,Math.floor((x-min)*bins/(max-min)));
      counts[i]=counts[i]!+1;
    }
    return counts;
  });
  const peak=Math.max(1,...rows.flat());
  return <div className="distributions">
    <small>Same channel · {raw.length} values · shared bins and counts</small>
    {rows.map((row,i)=>{
      const label=['Input','Normalized z','Affine output'][i]!;
      return <div key={label}><strong>{label}</strong>
        <svg viewBox="0 0 320 92" role="img" aria-label={label+' histogram, peak '+Math.max(...row)+' values'}>
          <path d="M54 10V68H310" fill="none" stroke="currentColor"/>
          <g fontSize={11} fill="currentColor">
            <text x="49" y="14" textAnchor="end">{peak}</text><text x="49" y="68" textAnchor="end">0</text>
            <text x="54" y="84">{fmt(min)}</text><text x="180" y="84" textAnchor="middle">value</text>
            <text x="310" y="84" textAnchor="end">{fmt(max)}</text>
          </g>
          {row.map((n,j)=><rect key={j} x={55+j*255/bins} y={68-58*n/peak}
            width={255/bins-1} height={58*n/peak} fill={i===1?'var(--color-signal)':'var(--color-accent)'}>
            <title>{fmt(min+j*(max-min)/bins)} to {fmt(min+(j+1)*(max-min)/bins)} · {n} values</title></rect>)}
        </svg>
      </div>;
    })}
    <small>{t.source==='batch'?'Batch statistics use the current image. A single flat feature has zero variance.':'Moving statistics come from saved values or initialization. These outputs may have a nonzero mean.'} Toggle train-mode preview to compare. No moving statistics are updated.</small>
  </div>;
}
