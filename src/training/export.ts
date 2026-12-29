import { generateCode } from '../codegen/generate';
import { inferArchitecture } from '../engine';
import type { Prepared, Recipe } from './datasets';
import type { Trainer, Progress } from './trainer';
import { zipText } from './zip';

export function learned(run:Trainer,p:Progress){
  if(!['completed','stopped'].includes(p.status)||p.error||!p.step) throw Error('Finish or stop after a successful step before exporting.');
  const weights=run.runtime.exportWeights();
  if(!weights.parameters.some(w=>w.origin==='trained')||weights.parameters.some(w=>!w.values.every(Number.isFinite)))
    throw Error('Missing or non-finite learned weights.');
  return weights;
}

export function splitFile({id,classes,seed,splits}:Recipe){
  return JSON.stringify({id,classes,seed,splits});
}

export function modelFiles(run:Trainer,data:Prepared,p:Progress){
  const weights=learned(run,p);
  const architecture=run.runtime.architecture;
  const report=inferArchitecture(architecture);
  const {recipe}=data;
  const {classes,shape,normalization,mean,std,sourceShape,id,files}=recipe;
  const output:Record<string,string>={
    'architecture.json':JSON.stringify({kind:'deep-within.architecture',schemaVersion:1,exportedAt:weights.exportedAt,architecture}),
    'model.weights.json':JSON.stringify(weights),
    'classes.json':JSON.stringify(classes),
    'preprocessing.json':JSON.stringify({id,shape,sourceShape,files,normalization,mean,std,border:recipe.border??0,scale:1/255,resize:'nearest pixel center',alpha:'black',gray:[.2126,.7152,.0722]}),
    'splits.json':splitFile(recipe),
    'settings.json':JSON.stringify({...run.config,startSource:run.startSource,initializationSeed:architecture.seed,splitSeed:recipe.seed,
      validationPercent:id==='custom'?recipe.validation:undefined,testPercent:id==='custom'?recipe.test:undefined}),
    'metrics.json':JSON.stringify(p),
    'README.md':`# Deep Within · ${id}

## Dataset information & credits

${data.manifest.source.citation}
${data.manifest.source.url??''}
${data.manifest.license}

## Training and inference

Step ${p.step} · ${p.status}. Metrics include the browser history and test results only if evaluated.
Class IDs are zero-based positions in classes.json. Use architecture.json then model.weights.json in Implement.
Python requires NumPy, Pillow for image files and either PyTorch 2 or TensorFlow 2.16+ with Keras 3.
Keep the scripts, model.weights.json and splits.json together. Images are excluded.
${id==='xor-patches'?'XOR pixels regenerate from the recorded seed. Omit --data DATA.':id==='custom'?'Extract the original images first. DATA is the directory containing the class folders named in splits.json.':'DATA is the public/data directory of the app, containing the original compressed images and labels.'}

    python deep_within_pytorch_training.py --data DATA
    python deep_within_keras_training.py --data DATA

These start a new optimizer at the trained checkpoint and use the recorded split, training prefix and epoch seeds.
They do not restore optimizer state. Decoders, dropout, devices and optimizer implementations may differ.
For inference use either model module, for example

    from deep_within_keras_model import build_model, predict_image
    print(predict_image(build_model(), "image.png"))

Inputs use EXIF orientation, black alpha compositing, nearest resize${recipe.border?" to 28 × 28 with a two-pixel black border":""} and (pixel/255 − mean)/std per channel.
`,
  };
  for(const target of ['keras','pytorch'] as const)for(const mode of ['training','model'] as const){
    const file=generateCode(architecture,report,{target,mode},run.config,{recipe,checkpoint:true}).files[0]!;
    output[file.path]=file.content;
  }
  return output;
}
export function bundle(run:Trainer,data:Prepared,p:Progress){return zipText(modelFiles(run,data,p));}
