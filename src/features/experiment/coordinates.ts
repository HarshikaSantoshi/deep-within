export const plotX=(value:number,end:number)=>68+286*value/Math.max(1,end);
export const plotY=(value:number,top:number,min=0)=>130-116*(value-min)/(top-min);
