import * as tf from '@tensorflow/tfjs';
import {ModelRuntime,initializeTensorBackend} from '../../engine';
import {architectureSchema,weightsFileSchema} from '../../types';

export async function loadDemo(signal:AbortSignal){
  const response=await fetch('/data/demo.json',{signal});
  if(!response.ok)throw Error('Cannot load the MNIST checkpoint ('+response.status+').');
  const {model,weights,digits}=await response.json();
  const architecture=architectureSchema.parse(model);
  const parameters=weightsFileSchema.parse(weights).parameters;
  if(!tf.getBackend())await initializeTensorBackend();
  await tf.ready();
  signal.throwIfAborted();
  return (digit:number)=>{
    const runtime=new ModelRuntime(architecture);
    try{
      runtime.weights.applySnapshot(parameters);
      const image=tf.tensor4d(Float32Array.from(digits[digit],(v:number)=>v/255),[1,28,28,1]);
      try{
        const pass=runtime.forward(image,{capture:'all',mode:'eval'});
        try{
          const probabilities=tf.tidy(()=>Array.from(tf.softmax(pass.output).dataSync()));
          const maps=architecture.layers.map(l=>pass.snapshots.get(l.id)!);
          return {maps,probabilities};
        }finally{pass.dispose()}
      }finally{image.dispose()}
    }finally{runtime.dispose()}
  };
}
